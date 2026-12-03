from collections import defaultdict
from dataclasses import asdict, dataclass
from itertools import accumulate


RECOMPUTE_FIELDS = ('recompute_method', 'recompute_num_layers', 'recompute_num_layers_per_chunk')
RECOMPUTE_REVISION = 'megatron_chunk_recomputation_v1'


@dataclass(frozen=True)
class ChunkRecomputation:
    pp_rank: int
    vp_stage: int
    layers: tuple[int, ...]
    granularity: str | None
    method: str | None
    num_layers: int | None
    modules: tuple[str, ...]
    checkpoint_groups: tuple[tuple[int, ...], ...]


def recomputation_controls(request):
    memory = request.get('memory_policy') or {}
    controls = {}
    for name in RECOMPUTE_FIELDS:
        outer, inner = request.get(name), memory.get(name)
        if name.endswith('_per_chunk'):
            outer = None if outer is None else tuple(outer)
            inner = None if inner is None else tuple(inner)
        if outer is not None and inner is not None and outer != inner:
            raise ValueError(f'{name} 与 memory_policy 中的取值冲突')
        if outer is not None or inner is not None:
            controls[name] = inner if outer is None else outer
    return controls


def recomputation_policy(request):
    mode = request['recompute']
    granularity = {'none': None, 'full': 'full', 'selective': 'selective',
                   'selective-mlp': 'selective'}[mode]
    memory = request.get('memory_policy') or {}
    if memory.get('recompute_granularity', granularity) != granularity:
        raise ValueError('recompute 与 memory_policy 中的重计算粒度冲突')
    modules = tuple(memory.get('recompute_modules', ('mlp',) if mode == 'selective-mlp' else ()))
    if (granularity == 'selective') != bool(modules) or (mode == 'selective-mlp' and modules != ('mlp',)):
        raise ValueError('选择性重计算必须提供与训练请求一致的模块集合')
    controls = recomputation_controls(request)
    if granularity != 'full' and controls:
        raise ValueError('重计算方法和层数只适用于 Full 重计算')
    return granularity, modules, controls


def resolve_recomputation(request, counts=None):
    granularity, modules, controls = recomputation_policy(request)
    pp = request['pp']
    counts = tuple(request['decoder_chunks'] if counts is None else counts)
    if len(counts) != pp * request['vpp'] or any(type(count) is not int or count < 1 for count in counts):
        raise ValueError('重计算要求有效的 PP/VPP Chunk 分区')
    method = controls.get('recompute_method', 'uniform')
    if method not in ('block', 'uniform'):
        raise ValueError('Megatron Full 重计算方法必须是 block 或 uniform')
    scalar = controls.get('recompute_num_layers')
    per_chunk = controls.get('recompute_num_layers_per_chunk')
    if scalar is not None and (type(scalar) is not int or scalar < 0):
        raise ValueError('重计算层数必须为非负整数')
    if per_chunk is not None and (len(per_chunk) != len(counts)
            or scalar is not None and any(value != scalar for value in per_chunk)):
        raise ValueError('逐 Chunk 重计算层数与分区或者标量层数冲突')
    if per_chunk is None:
        default = 1 if request.get('mtp_num_layers') else sum(counts) // len(counts)
        per_chunk = (scalar if scalar is not None else default,) * len(counts)
    actions = []
    for index, (start, size, value) in enumerate(zip(accumulate((0,) + counts), counts, per_chunk)):
        layers = tuple(range(start, start + size))
        action = ChunkRecomputation(index % pp, index // pp, layers, granularity, None, None, modules, ())
        if granularity == 'full':
            if type(value) is not int or value < 0 or (method == 'block' and value > size):
                raise ValueError(f'Chunk {index} 的 Full 重计算层数超出合法范围')
            if method == 'uniform':
                if value < 1:
                    raise ValueError('Uniform 分组长度必须为正整数')
                groups = tuple(layers[offset:offset + value] for offset in range(0, size, value))
            else:
                groups = tuple((layer,) for layer in layers[:value])
            action = ChunkRecomputation(index % pp, index // pp, layers,
                'full' if groups else None, method if groups else None,
                value if groups else None, (), groups)
        actions.append(action)
    return tuple(actions)


def recomputation_identity(request, counts=None):
    return {'revision': RECOMPUTE_REVISION,
            'chunks': [asdict(action) for action in resolve_recomputation(request, counts)]}


def verify_recomputed_layers(actions, pp_rank, steps, microbatches, events):
    steps = set(steps)
    observed = defaultdict(list)
    for event in events:
        if event['step'] in steps and event.get('operation') == 'layer_recompute_forward':
            scope = event['identity']
            observed[event['step'], scope['vp_stage'], scope['microbatch']].append(scope['layer_id'])
    for action in actions:
        if action.pp_rank != pp_rank:
            continue
        selected = sorted(layer for group in action.checkpoint_groups for layer in group)
        for step in steps:
            for microbatch in range(microbatches):
                actual = sorted(observed.pop((step, action.vp_stage, microbatch), []))
                if selected != actual:
                    raise ValueError(f'PP {pp_rank} VPP {action.vp_stage} 步骤 {step} 微批 {microbatch} '
                                     '的实际重复前向与重计算计划不一致')
    if observed:
        raise ValueError('采集记录包含计划之外的重复前向事件')


def inherit_recomputation(request, parent, explicit_fields):
    memory = request.get('memory_policy')
    result = dict(request)
    topology_changed = any(request.get(name) != parent.get(name)
                           for name in ('pp', 'vpp', 'decoder_chunks'))
    cleared = set()
    if request['recompute'] != 'full':
        cleared.update(RECOMPUTE_FIELDS)
    elif topology_changed or set(explicit_fields).intersection(RECOMPUTE_FIELDS):
        cleared.update(RECOMPUTE_FIELDS[1:])
    for name in cleared - set(explicit_fields):
        result.pop(name, None)
    if memory is not None and 'memory_policy' not in explicit_fields:
        policy = dict(memory)
        for name in cleared | set(explicit_fields).intersection(RECOMPUTE_FIELDS):
            policy.pop(name, None)
        result['memory_policy'] = policy
    return result


def selective_modules(model):
    kinds = {kind.value for kind in model.layer_types}
    supported = {}
    if kinds.intersection({'attention', 'mlp', 'moe'}):
        supported['core_attn'] = '重计算Attention核心；Fused Attention下需要比较实际保存收益与重复计算'
    if kinds.intersection({'attention', 'mlp'}):
        supported['mlp'] = '重计算稠密MLP'
    if 'moe' in kinds:
        supported['moe_act'] = '重计算专家MLP激活函数；不重新执行整个专家路由和Token交换'
        supported['moe'] = '重计算完整MoE前向；需要检查重新执行路由和Token交换的代价'
        if model.shared_expert_size:
            supported['shared_experts'] = '重计算共享专家；受共享专家通信重叠设置约束'
    return supported
