from dataclasses import asdict

from cost.runtime_calibration import configuration
from predictor.profile_database import effective_execution_config
from graph.native_recomputation import RECOMPUTE_FIELDS
from scheduling.native_microbatches import native_schedule_settings, native_schedule_table, valid_microbatch_group


def measured_schedule_parent(trial):
    measured = trial.get('measurement') or {}
    request = trial['plan']['backend_config']
    return (measured.get('status') == 'PASS' and measured.get('performance_eligible') is True
        and request.get('execution_backend', 'megatron_ddp') == 'megatron_ddp' and request['vpp'] > 1)


def effective_schedule_execution(request):
    result = effective_execution_config(request)
    policy = asdict(configuration(request).memory_policy)
    for field in ('activation_offload_modules', 'recompute_modules'):
        policy[field] = tuple(policy[field])
    for field in RECOMPUTE_FIELDS:
        policy.pop(field)
    result['memory_policy'] = policy
    for field in ('backend_fingerprint', 'hardware_fingerprint'):
        result.pop(field, None)
    schedule = native_schedule_settings(request)
    for field in ('group', 'overlap_p2p', 'batch_p2p_comm', 'overlap_p2p_comm_warmup_flush'):
        result[field] = schedule[field]
    result['decoder_chunks'] = request['decoder_chunks']
    return result


def schedule_change(parent, candidate):
    left, right = effective_schedule_execution(parent), effective_schedule_execution(candidate)
    changed = {field for field in left.keys() | right.keys() if left.get(field) != right.get(field)}
    if changed == {'group'}:
        return 'group', right['group']
    if changed == {'batch_p2p_comm'}:
        return 'batch_p2p_comm', right['batch_p2p_comm']
    if 'overlap_p2p' in changed and changed <= {'overlap_p2p', 'batch_p2p_comm'}:
        return 'overlap_p2p', right['overlap_p2p']
    return None


def coordinate_axes(parent, candidate):
    left, right = effective_schedule_execution(parent), effective_schedule_execution(candidate)
    fields = ('tp', 'pp', 'cp', 'ep', 'etp', 'dp', 'vpp', 'micro_batch', 'group',
        'decoder_chunks', 'recompute', 'overlap_p2p', 'batch_p2p_comm', 'overlap_grad_reduce', 'overlap_param_gather',
        'bucket_elements', 'rank_mapping',
        'execution_backend', 'optimizer_sharding', 'optimizer_offload_fraction',
        'precision_aware_optimizer', 'memory_policy')
    changed = {key for key in fields if left.get(key) != right.get(key)}
    if 'overlap_p2p' in changed and right['batch_p2p_comm'] == (not right['overlap_p2p']):
        changed.discard('batch_p2p_comm')
    if changed.intersection({'tp', 'pp', 'cp'}):
        changed.discard('dp')
    if 'tp' in changed and right['execution_backend'] == 'megatron_ddp' and right['etp'] == right['tp']:
        changed.discard('etp')
    if changed.intersection({'pp', 'vpp'}):
        slots = right['pp'] * right['vpp']
        count = sum(left['decoder_chunks'])
        if right['decoder_chunks'] == [count // slots + (index < count % slots) for index in range(slots)]:
            changed.discard('decoder_chunks')
        if right['group'] is None or right['group'] == right['pp']:
            changed.discard('group')
        if right['vpp'] == 1 and not right['overlap_p2p']:
            changed.discard('overlap_p2p')
    if 'recompute' in changed and all(left['memory_policy'].get(key) == right['memory_policy'].get(key)
            for key in left['memory_policy'] if key not in ('recompute_granularity', 'recompute_modules')):
        changed.discard('memory_policy')
    return sorted(changed)


def schedule_control_options(parent, history, groups):
    if not measured_schedule_parent(parent):
        return []
    request = parent['plan']['backend_config']
    total = request['global_batch'] // (request['dp'] * request['micro_batch'])
    pp, vpp, current = request['pp'], request['vpp'], request['group']
    previous = {schedule_change(request, row['plan']['backend_config']) for row in history
        if (row.get('measurement') or {}).get('status') in ('PASS', 'CUDA_OOM', 'FAILED',
            'HOST_MEMORY_BUDGET_EXCEEDED')}
    original = native_schedule_table(total, pp, vpp, current)
    options = []
    overlap = not request.get('overlap_p2p', False)
    if ('overlap_p2p', overlap) not in previous:
        options.append(dict(field='overlap_p2p', from_value=not overlap, to_value=overlap,
            effect='keeps_compute_order_changes_p2p_overlap_permission'))
    if overlap:
        batch = native_schedule_settings(request)['batch_p2p_comm']
        if ('batch_p2p_comm', not batch) not in previous:
            options.append(dict(field='batch_p2p_comm', from_value=batch, to_value=not batch,
                effect='keeps_compute_order_changes_native_p2p_dispatch'))
    legal = [value for value in groups if value != current and total % value == 0
        and valid_microbatch_group(total, pp, vpp, value) and ('group', value) not in previous]
    for value in sorted(legal, key=lambda item: (abs(item - current), item))[:2]:
        revised = native_schedule_table(total, pp, vpp, value)
        if revised != original:
            options.append(dict(field='group', from_value=current, to_value=value,
                effect='changes_native_virtual_stage_order',
                changed_positions=sum(first != second for first, second in zip(original, revised, strict=True)),
                schedule_entries=len(original)))
    return options
