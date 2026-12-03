from fractions import Fraction
from itertools import accumulate, combinations

from graph.process_groups import process_groups
from predictor.profile_database import plan_signature


PARALLEL_FIELDS = ('tp', 'pp', 'cp', 'dp', 'vpp')
RUNTIME_FIELDS = ('micro_batch', 'group', 'recompute', 'optimizer_sharding', 'execution_backend',
    'overlap_p2p', 'rank_mapping')
RECOMPUTATION_LEVEL = {'none': 0, 'selective-mlp': 1, 'selective': 1, 'full': 2}


def compensation_ranges(axis, parent, parallel, runtime, domains, optimizer_modes):
    anchor = parallel.get(axis, [])
    if len(anchor) != 1 or anchor[0] == parent[axis]:
        raise ValueError('并行补偿需要指定一个与父策略不同的目标值')
    parallel = {name: list(domains.get(name, [parent[name]])) for name in ('tp', 'pp', 'cp', 'vpp')} | parallel
    microbatches = domains.get('micro_batch', domains.get('micro_batch_size', [parent['micro_batch']]))
    recompute = [parent['recompute']] if 'memory_policy' in runtime else list(dict.fromkeys(
        (parent['recompute'], 'none', 'selective-mlp', 'full')))
    state_choices = dict.fromkeys((parent.get('optimizer_sharding', 'distributed'), 'distributed'))
    default_modes = [mode for mode in state_choices if mode in optimizer_modes] or list(optimizer_modes)
    runtime = dict(micro_batch=microbatches,
        recompute=recompute,
        optimizer_sharding=default_modes) | runtime
    return parallel, runtime


def compensation_delta(parent, candidate, axis):
    changed = {name: candidate.get(name) for name in PARALLEL_FIELDS + RUNTIME_FIELDS
        if name != axis and candidate.get(name) != parent.get(name)
        and (name != 'group' or candidate['vpp'] > 1)}
    return dict(axis=axis, target=candidate[axis], changed=changed,
        microbatches_before=parent['global_batch'] // (parent['dp'] * parent['micro_batch']),
        microbatches_after=candidate['global_batch'] // (candidate['dp'] * candidate['micro_batch']),
        boundaries=list(accumulate(candidate['decoder_chunks']))[:-1])


def communication_locality(request, numa_by_rank):
    groups = process_groups(request)['physical']
    return {axis: sum(numa_by_rank[left] != numa_by_rank[right]
        for group in groups[axis] for left, right in combinations(group, 2))
        for axis in ('tp', 'cp', 'pp', 'dp')}


def locality_alternative(reference, placements, devices):
    numa_by_rank = {device['physical_rank']: device.get('numa_node') for device in devices}
    if (set(numa_by_rank) != set(reference['request']['rank_mapping'])
            or any(type(value) is not int or value < 0 for value in numa_by_rank.values())):
        return None

    def key(placement):
        locality = communication_locality(placement['request'], numa_by_rank)
        return locality['tp'] + locality['cp'], locality['pp'] + locality['dp']

    reference_key = key(reference)
    best = min(placements, key=key)
    return best if key(best) < reference_key else None


def order_compensations(parent, candidates, axis):
    # 结构指标只用于分配完整预测次数。吞吐仍由实际成本和完整DAG决定。
    remaining = []
    for candidate in candidates:
        delta = compensation_delta(parent, candidate, axis)
        changed = delta['changed']
        features = {(name, tuple(value) if isinstance(value, list) else value) for name, value in changed.items()}
        bubble = Fraction(candidate['pp'] - 1, delta['microbatches_after'] * candidate['vpp'])
        sends = (candidate['pp'] * candidate['vpp'] - 1) * delta['microbatches_after']
        distance = sum(Fraction(abs(value - parent[name]), min(value, parent[name]))
            for name, value in changed.items() if type(value) is int)
        distance += abs(RECOMPUTATION_LEVEL[candidate['recompute']] - RECOMPUTATION_LEVEL[parent['recompute']])
        stage_layers = [sum(candidate['decoder_chunks'][stage::candidate['pp']])
            for stage in range(candidate['pp'])]
        activation = Fraction(max(stage_layers) * candidate['micro_batch']
            * min(candidate['pp'], delta['microbatches_after']), candidate['cp'])
        remaining.append((candidate, features, (len(changed), distance, sends, bubble, activation, plan_signature(candidate))))
    seen_fields, seen_values = set(), set()
    while remaining:
        def priority(index):
            _, features, tie_break = remaining[index]
            fields = {name for name, _ in features}
            introduces_mechanism = bool(seen_fields and fields - seen_fields)
            return (not introduces_mechanism, tie_break[0], not bool(features - seen_values), tie_break[1:])

        index = min(range(len(remaining)), key=priority)
        candidate, features, _ = remaining.pop(index)
        seen_fields.update(name for name, _ in features)
        seen_values.update(features)
        yield candidate
