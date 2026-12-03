import argparse
import json
from pathlib import Path
import time

from contracts import SearchBudget, SystemConfig
from graph.native_recomputation import resolve_recomputation
from graph.process_groups import process_groups
from predictor.profile_database import plan_signature
from scheduling.native_microbatches import native_schedule_settings
from search.investigation_control import PlanningInvestigation
from search.conditional_partition import ConditionalPartitionSolver
from search.family_state import global_values
from search.system_search import EvidenceGuidedSearch
from search.training_semantics import require_fixed_training_semantics


def verify_chunk_search(search, parent, evidence_id):
    target = dict(parent, tp=1, pp=2, dp=4, cp=1, ep=1, etp=1, expert_dp=4)
    fixed = dict(vpp=1, micro_batch=1, group=1, decoder_chunks=[16, 16],
                 recompute='full', recompute_method='block')
    allowed = dict(recompute_num_layers_per_chunk=[[6, 0], [3, 3], [0, 6]])
    solver = ConditionalPartitionSolver(search.rewriter)
    request = dict(target, **fixed, recompute_num_layers_per_chunk=[6, 0])
    request.pop('recompute_num_layers', None)
    actions = resolve_recomputation(request)
    assert actions[0].checkpoint_groups == tuple((layer,) for layer in range(6))
    assert actions[1].granularity is None
    scalar = dict(request, recompute_num_layers=3, recompute_num_layers_per_chunk=[3, 3])
    vector = dict(request, recompute_num_layers_per_chunk=[3, 3])
    scalar.pop('recompute_num_layers_per_chunk')
    assert plan_signature(scalar) == plan_signature(vector) != plan_signature(request)
    uniform = resolve_recomputation(dict(request, recompute_method='uniform',
        recompute_num_layers_per_chunk=[6, 16]))
    assert tuple(map(len, uniform[0].checkpoint_groups)) == (6, 6, 4)
    assert tuple(map(len, uniform[1].checkpoint_groups)) == (16,)
    for invalid in ([17, 0], [1], [-1, 3]):
        try:
            resolve_recomputation(dict(request, recompute_num_layers_per_chunk=invalid))
        except ValueError:
            pass
        else:
            raise AssertionError(f'无效逐 Chunk 重计算通过验证：{invalid}')
    signatures = set()
    candidates = []
    observed = []

    def evaluate(strategy):
        identity = plan_signature(strategy)
        assert identity not in signatures
        signatures.add(identity)
        return search.evaluate_planning_request(strategy, parent)

    progress = {}
    domain = 'archived-gpt67-fixed-pp2-block'
    for _ in range(16):
        result = solver.solve(parent, global_values(target), evidence_id,
            fixed_values=fixed, allowed_ranges=allowed, max_expansions=6, max_layouts=1,
            limit=1, max_continuation_evaluations=1, continuation_evaluator=evaluate,
            search_progress=progress)
        result['search_domain_signature'] = domain
        search.family_ledger.record_solver(target, result, search.cost_revision)
        progress = search.family_ledger.search_progress(target, domain, search.cost_revision)
        observed.extend(result['termination'])
        for row in result['candidates']:
            candidate = row['request']
            rewrite = search.rewriter.complete_and_rewrite(parent, row['intent'], limit=1)[0]
            assert plan_signature(rewrite['request']) == plan_signature(candidate)
            admission = search.predictor.evaluate_memory_bound(candidate)['memory']
            candidates.append(dict(recompute_num_layers_per_chunk=candidate['recompute_num_layers_per_chunk'],
                memory_admission=admission['admission'], peak_bytes=admission['peak_per_rank_bytes'],
                status=row['partition_evidence']['full_prediction_status']))
        if {tuple(row['recompute_num_layers_per_chunk']) for row in candidates} == {
                tuple(counts) for counts in allowed['recompute_num_layers_per_chunk']}:
            break
    assert {tuple(row['recompute_num_layers_per_chunk']) for row in candidates} == {
        tuple(counts) for counts in allowed['recompute_num_layers_per_chunk']}, candidates
    assert 'PARTITION_BUDGET' in observed or 'PREDICTION_BUDGET' in observed
    return candidates


def replay(snapshot, output):
    config = json.loads((snapshot / 'system-config.json').read_text())
    config = {key: value for key, value in config.items() if key in SystemConfig.model_fields}
    budget = {key: value for key, value in config['budget'].items() if key in SearchBudget.model_fields}
    budget.update(max_cpu_predictions=16, max_candidates_per_round=4)
    parent_request = json.loads((snapshot / 'baseline.json').read_text())
    config.update(request=parent_request, budget=budget, model_config_path=str(snapshot / 'model.json'),
        hardware_topology_paths=[str(snapshot / 'hardware.json')],
        output_directory=str(output), profile_database=str(output / 'costs.sqlite'),
        predictor_cost_mode='analytical_only', planning_graph_guided=False,
        planning_selector='deterministic_scope', planning_portfolio_enabled=False,
        planning_partition_engine='path', planning_full_strategy_enabled=True,
        planning_execution_context_enabled=True, agent_execution_enabled=False,
        agent_token_budget_enabled=False, gpu_execution_enabled=False, tokenizer_cache_directory=None,
        model_parameter_metadata_path=None, reference_backend_source_hashes=None)
    search = EvidenceGuidedSearch(config)
    assert all('5090' in device['name'] for device in search.topology.devices)
    parent, _ = search.store.put_trial(search.plan(parent_request),
        hypothesis=dict(source='八张RTX 5090上正式实测的Megatron基线请求'))
    evidence_id = 'snapshot:' + plan_signature(parent_request)
    search.store.add_evidence(evidence_id, 'MEASURED', dict(kind='archived_native_benchmark_request',
        run_id=parent_request['run_id']))
    target = parent_request['tp'] // 2
    regular = PlanningInvestigation(parent_trial_id=parent['trial_id'], module_scope='all',
        movable_module_ids=[], parallel_ranges=dict(tp=[target]),
        budget=dict(expansions=128, states_per_boundary=4, full_evaluations=8, candidates=4, seconds=None),
        hypothesis='降低TP集合通信参与数，在同一训练负载下评价补偿代价',
        expected_execution_change='重建原生集合通信组及流水线依赖',
        possible_side_effects=['单卡权重增加', '流水线空闲或CP通信增加'], evidence_refs=[evidence_id])
    action = regular.model_copy(update=dict(compensate_axis='tp'))
    original_shapes, _ = search.investigation_shapes(regular, parent)
    started = time.perf_counter()
    shapes, _ = search.investigation_shapes(action, parent)
    completion_seconds = time.perf_counter() - started
    assert len(original_shapes) == 1
    assert all(request['tp'] == target for request in shapes)
    signatures = {plan_signature(request) for request in shapes}
    assert len(signatures) == len(shapes)
    assert any(request['pp'] == 4 and request['dp'] == 1 for request in shapes)
    assert any(request['cp'] == 2 and request['dp'] == 1 for request in shapes)
    assert any(request['pp'] == 2 and request['cp'] == 1 and request['dp'] == 2 for request in shapes)
    schedules = set()
    for request in shapes:
        require_fixed_training_semantics(parent_request, request)
        assert len(request['decoder_chunks']) == request['pp'] * request['vpp']
        assert sum(request['decoder_chunks']) == search.model.num_layers
        assert len(process_groups(request)['rank_mapping']) == 8
        schedule = native_schedule_settings(request)
        schedules.add(tuple(map(tuple, schedule['schedule_table'])))
    assert len(schedules) > 1
    constrained = action.model_dump(mode='json')
    constrained['parallel_ranges'].update(cp=[1], pp=[4], vpp=[1])
    constrained['runtime_ranges'].update(micro_batch=[1], recompute=['full'])
    restricted, _ = search.investigation_shapes(PlanningInvestigation.model_validate(constrained), parent)
    assert restricted and all((row['cp'], row['pp'], row['vpp'], row['micro_batch'], row['recompute'])
        == (1, 4, 1, 1, 'full') for row in restricted)
    receipt = search.execute_investigation(action)
    assert 0 < receipt['actual_predictions'] <= 8
    assert 0 < len(receipt['candidate_ids']) <= 4
    assert not search.store.usage().get('gpu_hours', 0)
    assert not search.store.usage().get('agent_calls', 0)
    assert all(row['compensation']['target'] == target for row in receipt['completed_evaluations'])
    if all(row['status'] == 'NEEDS_PROFILE' for row in receipt['completed_evaluations']):
        assert receipt['actual_predictions'] <= receipt['compensation']['offered_shapes']
        assert any(row.get('status') == 'DEFERRED_MISSING_MODULE_COST' for row in receipt['completed_shapes'])
    chunk_candidates = verify_chunk_search(search, parent_request, evidence_id)
    chunk_action = regular.model_dump(mode='json')
    chunk_action['parallel_ranges'].update(tp=[1], pp=[2], cp=[1], vpp=[1])
    chunk_action['runtime_ranges'].update(recompute=['full'], recompute_method=['block'],
        recompute_num_layers_per_chunk=[[6, 0], [0, 6]])
    chunk_action['budget'].update(full_evaluations=2, candidates=2)
    agent_route = search.execute_investigation(PlanningInvestigation.model_validate(chunk_action))
    assert 0 < agent_route['actual_predictions'] <= 2
    assert {tuple(row['values']['recompute_num_layers_per_chunk']) for row in
            agent_route['completed_evaluations']} == {(6, 0), (0, 6)}
    summary = dict(legal_anchor_only_shapes=len(original_shapes), legal_compensation_shapes=len(shapes),
        distinct_native_schedules=len(schedules), completion_seconds=completion_seconds,
        compensation=receipt['compensation'], complete_dag_evaluations=receipt['actual_predictions'],
        candidates=receipt['completed_evaluations'], chunk_candidates=chunk_candidates,
        agent_route=agent_route['completed_evaluations'])
    (output / 'verification.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({key: value for key, value in summary.items() if key != 'candidates'}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    replay(args.snapshot.resolve(), args.output.resolve())
