import argparse
import json
from pathlib import Path
import time

from contracts import SearchBudget, SystemConfig
from graph.process_groups import process_groups
from predictor.profile_database import plan_signature
from scheduling.native_microbatches import native_schedule_settings
from search.investigation_control import PlanningInvestigation
from search.system_search import EvidenceGuidedSearch
from search.training_semantics import require_fixed_training_semantics


def replay(snapshot, output):
    config = json.loads((snapshot / 'system-config.json').read_text())
    config = {key: value for key, value in config.items() if key in SystemConfig.model_fields}
    budget = {key: value for key, value in config['budget'].items() if key in SearchBudget.model_fields}
    budget.update(max_cpu_predictions=8, max_candidates_per_round=4)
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
    summary = dict(legal_anchor_only_shapes=len(original_shapes), legal_compensation_shapes=len(shapes),
        distinct_native_schedules=len(schedules), completion_seconds=completion_seconds,
        compensation=receipt['compensation'], complete_dag_evaluations=receipt['actual_predictions'],
        candidates=receipt['completed_evaluations'])
    (output / 'verification.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({key: value for key, value in summary.items() if key != 'candidates'}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    replay(args.snapshot.resolve(), args.output.resolve())
