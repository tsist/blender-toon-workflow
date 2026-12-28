"""Saved scene controls and deterministic time sampling for hand-redrawn ink."""

import math
import re
from collections import Counter

import bpy
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty,
                       IntProperty, PointerProperty, StringProperty)
from bpy_extras.anim_utils import action_get_channelbag_for_slot


PROP = 'toon_line_boil'
AMOUNT_PATH = f'{PROP}.amount'
FRAME_LIMIT = 1_048_574
_registered = False
_classes_registered = []
_descriptor = None

_DEFAULTS = dict(enabled=False, amount=1.0, amplitude=0.8, pressure=0.10,
                 wavelength=52.0, seed=0, cadence=3, cycle=0, start_frame=1,
                 auto_preset=False, protect_unknown=True, mask='', mask_channel='R',
                 reduced_intersection=0.35, smear_scale=0.35, basic_scale=0.45)
_MAPS = ('groups', 'objects', 'materials')
_LIMITS = dict(amount=(0, 2), amplitude=(0, 16), pressure=(0, 0.5),
               wavelength=(4, 1024), reduced_intersection=(0, 1),
               smear_scale=(0, 1), basic_scale=(0, 1))
_REGIONS = (
    ('五官与透发', 0.0, r'透发|透過|through|五官|feature|眉|brow|睫|lash|眼|eye|iris|虹膜|瞳|鼻|nose|嘴|口腔|口型|口线|mouth|lip|唇|牙|teeth|舌|tongue'),
    ('衣物与发束', 1.0, r'衣|领口|裙|褶|裤|服|袖|cloth|uniform|dress|jacket|pleat|shirt|hair|头发|发束|刘海|前发|后发|髪|bang|ponytail'),
    ('脸部外沿与手', 0.35, r'面部|脸|顔|颜|皮肤|skin|face|手|hand|finger|头部|head'),
    ('身体与配饰', 0.55, r'躯干|身体|body|腿|脚|foot|配饰|饰品|accessor|鞋|袜|shoe|sock'),
)


def _redraw(settings, _context):
    if bpy.app.background or settings.id_data.is_evaluated:
        return
    scene = settings.id_data
    from .backend import pencil as pencil_backend
    fixed = pencil_backend('fixed_camera_playback')
    # Fixed-view line options omit the independent redraw controls.
    fixed.line_changed(scene, force=True)
    playback = pencil_backend('playback_cache')
    session = playback.owner(scene)
    if session is not None:
        playback.invalidate('手绘重描设置已变更')
    wm = bpy.context.window_manager
    if wm is not None:
        for window in wm.windows:
            if window.scene == scene:
                for area in window.screen.areas:
                    if area.type == 'VIEW_3D':
                        area.tag_redraw()


class TOONBOIL_PG_Weight(bpy.types.PropertyGroup):
    target: StringProperty(name='控制目标', maxlen=256)
    scale: FloatProperty(name='倍率', min=0.0, max=2.0, default=1.0, update=_redraw)


class TOONBOIL_PG_Hold(bpy.types.PropertyGroup):
    start: IntProperty(min=-FRAME_LIMIT, max=FRAME_LIMIT)
    end: IntProperty(min=-FRAME_LIMIT, max=FRAME_LIMIT)


class TOONBOIL_PG_Restart(bpy.types.PropertyGroup):
    frame: IntProperty(min=-FRAME_LIMIT, max=FRAME_LIMIT)


class TOONBOIL_PG_Settings(bpy.types.PropertyGroup):
    enabled: BoolProperty(name='启用手绘重描', default=False, update=_redraw)
    amount: FloatProperty(name='强度', description='总体效果倍率，可在时间线上打关键帧',
                          default=1.0, min=0.0, max=2.0, update=_redraw)
    amplitude: FloatProperty(name='弧度（1080p 像素）', description='中心线横向偏移的像素上限',
                             default=0.8, min=0.0, max=16.0, precision=2, update=_redraw)
    pressure: FloatProperty(name='笔压变化', description='线宽随笔形变化的最大比例', subtype='FACTOR',
                            default=0.10, min=0.0, max=0.5, update=_redraw)
    wavelength: FloatProperty(name='波长（1080p 像素）', description='相邻弧形变化的典型间距',
                              default=52.0, min=4.0, max=1024.0, update=_redraw)
    seed: IntProperty(name='随机种子', default=0, min=0, update=_redraw)
    cadence: IntProperty(name='帧间隔', description='每隔多少帧换一张笔形', default=3,
                         min=1, max=250, update=_redraw)
    cycle: EnumProperty(name='笔形循环', items=(('0', '不断更新', ''), ('3', '三张循环', ''),
                        ('4', '四张循环', ''), ('5', '五张循环', '')), default='0', update=_redraw)
    start_frame: IntProperty(name='起拍帧', description='这一帧使用第一张笔形', default=1,
                             min=-FRAME_LIMIT, max=FRAME_LIMIT, update=_redraw)
    auto_preset: BoolProperty(name='使用预设分区', default=False, update=_redraw)
    protect_unknown: BoolProperty(name='保护未识别部位', default=True, update=_redraw)
    mask: StringProperty(name='顶点颜色遮罩', description='颜色属性名称，零值保护、满值使用完整倍率',
                         maxlen=63, update=_redraw)
    mask_channel: EnumProperty(name='遮罩通道', items=tuple((char, char, '') for char in 'RGBA'),
                               default='R', update=_redraw)
    reduced_intersection: FloatProperty(name='交线倍率', default=0.35, min=0.0, max=1.0, update=_redraw)
    smear_scale: FloatProperty(name='拖影倍率', default=0.35, min=0.0, max=1.0, update=_redraw)
    basic_scale: FloatProperty(name='基础模式倍率', default=0.45, min=0.0, max=1.0, update=_redraw)
    groups: CollectionProperty(type=TOONBOIL_PG_Weight)
    objects: CollectionProperty(type=TOONBOIL_PG_Weight)
    materials: CollectionProperty(type=TOONBOIL_PG_Weight)
    holds: CollectionProperty(type=TOONBOIL_PG_Hold)
    restarts: CollectionProperty(type=TOONBOIL_PG_Restart)


def _settings(scene):
    row = getattr(scene, PROP, None)
    if row is None:
        raise ValueError('手绘重描设置尚未注册')
    return row


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _number(value, name, limits):
    lo, hi = limits
    _require(type(value) in (int, float) and lo <= value <= hi, f'{name} 必须在 {lo} 到 {hi} 之间')
    return float(value)


def _integer(value, name, lo, hi):
    _require(type(value) is int and lo <= value <= hi, f'{name} 必须是 {lo} 到 {hi} 之间的整数')
    return value


def _frame_integer(value, name='帧号'):
    return _integer(value, name, -FRAME_LIMIT, FRAME_LIMIT)


def _time(value):
    if isinstance(value, (tuple, list)) and len(value) == 2:
        base, sub = value
        return _frame_integer(base) + _number(sub, '子帧', (-1.0, 1.0))
    if type(value) is dict and set(value) == {'frame', 'subframe'}:
        return _time((value['frame'], value['subframe']))
    return _number(value, '时间', (-FRAME_LIMIT, FRAME_LIMIT))


def _name(value, limit=63):
    _require(type(value) is str and bool(value.strip()) and len(value.encode('utf8')) <= limit,
             f'控制目标必须是非空名称，且最多 {limit} 字节')
    return value


def _holds(entries):
    _require(type(entries) is list and len(entries) <= 256, '停笔区间必须是最多 256 项的列表')
    pairs = []
    for interval in entries:
        if isinstance(interval, (tuple, list)) and len(interval) == 2:
            start, end = interval
        else:
            _require(type(interval) is dict and set(interval) == {'start', 'end'}, '停笔区间需要首帧和末帧')
            start, end = interval['start'], interval['end']
        start, end = _frame_integer(start), _frame_integer(end)
        _require(start <= end, '停笔末帧必须大于或等于首帧')
        pairs.append((start, end))
    result = []
    for start, end in sorted(pairs):
        if result and start <= result[-1][1] + 1:
            result[-1][1] = max(result[-1][1], end)
        else:
            result.append([start, end])
    return result


def _normalize_patch(patch):
    _require(type(patch) is dict, 'patch 必须是 JSON 对象')
    normalized = {}
    for key, value in patch.items():
        if key in _LIMITS:
            value = _number(value, key, _LIMITS[key])
        elif key in {'enabled', 'auto_preset', 'protect_unknown'}:
            _require(type(value) is bool, f'{key} 必须是布尔值')
        elif key == 'cadence':
            value = _integer(value, key, 1, 250)
        elif key == 'seed':
            value = _integer(value, key, 0, 2_147_483_647)
        elif key == 'start_frame':
            value = _frame_integer(value)
        elif key == 'cycle':
            _require(type(value) is int and value in (0, 3, 4, 5), 'cycle 必须为 0、3、4 或 5')
        elif key == 'mask':
            value = _name(value) if value != '' else ''
        elif key == 'mask_channel':
            _require(value in tuple('RGBA'), 'mask_channel 必须为 R、G、B 或 A')
        elif key in _MAPS:
            _require(type(value) is dict and len(value) <= 256, f'{key} 必须是最多 256 项的名称和倍率')
            limit = 256 if key == 'groups' else 63
            value = {_name(target, limit): _number(scale, target, (0, 2)) for target, scale in value.items()}
        elif key == 'holds':
            value = _holds(value)
        elif key == 'restarts':
            _require(type(value) is list and len(value) <= 256, '重新起拍帧必须是最多 256 项的列表')
            value = sorted({_frame_integer(item) for item in value})
        else:
            raise ValueError(f'未知手绘重描设置 {key}')
        normalized[key] = value
    return normalized


def _override_map(collection):
    return {row.target: float(row.scale) for row in collection}


def _set(settings, patch):
    def replace(collection, items):
        collection.clear()
        for fields in items:
            row = collection.add()
            for key, value in fields.items():
                setattr(row, key, value)

    for key, value in patch.items():
        if key in _MAPS:
            replace(getattr(settings, key), [dict(target=name, scale=scale) for name, scale in value.items()])
        elif key == 'holds':
            replace(settings.holds, [dict(start=start, end=end) for start, end in value])
        elif key == 'restarts':
            replace(settings.restarts, [dict(frame=frame) for frame in value])
        else:
            setattr(settings, key, str(value) if key == 'cycle' else value)
    _redraw(settings, None)


def group_regions(scene):
    """Read production line-group IDs and display labels without compiling a style."""
    pencil = getattr(scene, 'toon_viewport_preview', None)
    found = []
    for row in getattr(pencil, 'groups', ()):
        label = row.label or row.name
        text = label + ' ' + row.name
        matches = [(role, scale) for role, scale, pattern in _REGIONS
                   if re.search(pattern, text, re.IGNORECASE)]
        # The shipped roles explicitly combine skin/body and cloth/accessories.
        # A free-form mixed group has no such contract. Keep it protected.
        if matches and matches[0][1] == 0.:
            classification = matches[0]
        elif re.search(r'02_Skin_FaceBody(?![a-z])', text, re.I):
            classification = _REGIONS[2][:2]
        elif re.search(r'07_Cloth_Acc(?![a-z])', text, re.I):
            classification = _REGIONS[1][:2]
        else:
            classification = matches[0] if len(matches) == 1 else None
        found.append(dict(id=row.name, label=label, role=classification[0] if classification else '未识别',
                          scale=classification[1] if classification else None))
    return found


def _group_strengths(scene, settings, profile):
    overrides = _override_map(settings.groups)
    if profile != 'PRESET':
        return overrides
    regions = group_regions(scene)
    labels = Counter(row['label'] for row in regions)
    strengths = {row['id']: row['scale'] for row in regions
                 if settings.auto_preset and row['scale'] is not None}
    for row in regions:
        label, identity = row['label'], row['id']
        if label in overrides and labels[label] == 1:
            strengths[identity] = overrides[label]
    strengths.update(overrides)
    return strengths


def drawing_at(frame, cadence, cycle, start_frame, holds, restarts=()):
    """Compute the drawing for a requested frame independently of playback order."""
    frame = math.floor(frame)
    anchors = sorted({start_frame, *restarts})
    prior = [anchor for anchor in anchors if anchor <= frame]
    if prior:
        anchor = prior[-1]
        drawing = 0
    else:
        first_hold = next((start for start, _ in holds if start <= frame), frame)
        drawing = (first_hold - anchors[0]) // cadence
        anchor = anchors[0] + drawing * cadence
    for start, end in holds:
        if end < anchor:
            continue
        if start > frame:
            break
        start = max(start, anchor)
        drawing += (start - anchor) // cadence
        if frame <= end:
            return drawing % cycle if cycle else drawing
        drawing += 1
        anchor = end + 1
    drawing += (frame - anchor) // cadence
    return drawing % cycle if cycle else drawing


def _curve(scene):
    animation = scene.animation_data
    if animation is None or animation.action is None or animation.action_slot is None:
        return None, None
    bag = action_get_channelbag_for_slot(animation.action, animation.action_slot)
    return (bag, bag.fcurves.find(AMOUNT_PATH, index=0)) if bag else (None, None)


def snapshot(scene, evaluated_scene=None, *, frame=None):
    """Detached render inputs. Pass the actual evaluated Scene for animated strength."""
    settings = getattr(scene, PROP, None)
    if settings is None or not settings.enabled or (settings.amplitude == 0 and settings.pressure == 0):
        return None
    sampled = evaluated_scene if evaluated_scene is not None else scene
    time = sampled.frame_current + sampled.frame_subframe if frame is None else _time(frame)
    if evaluated_scene is not None and time == sampled.frame_current + sampled.frame_subframe:
        amount = float(_settings(sampled).amount)
    else:
        _, curve = _curve(scene)
        amount = float(curve.evaluate(time) if curve is not None and not curve.mute else settings.amount)
    amount = min(2.0, max(0.0, amount)) if math.isfinite(amount) else 0.0
    if amount == 0.0:
        return None
    pencil = getattr(scene, 'toon_viewport_preview', None)
    profile = getattr(pencil, 'style_mode', 'BASIC')
    manual = _override_map(settings.groups)
    regions = group_regions(scene) if profile == 'PRESET' else []
    manual_ids = [r['id'] for r in regions if r['id'] in manual or r['label'] in manual]
    automatic = [r['id'] for r in regions if settings.auto_preset and r['id'] not in manual_ids]
    return dict(manual_groups=manual_ids, automatic_groups=automatic, amount=amount, amplitude=float(settings.amplitude), pressure=float(settings.pressure),
                wavelength=float(settings.wavelength), seed=int(settings.seed),
                drawing=drawing_at(time, settings.cadence, int(settings.cycle), settings.start_frame,
                                   [(row.start, row.end) for row in settings.holds],
                                   [row.frame for row in settings.restarts]),
                groups=_group_strengths(scene, settings, profile),
                objects=_override_map(settings.objects), materials=_override_map(settings.materials),
                mask=settings.mask, mask_channel=settings.mask_channel, protect_unknown=settings.protect_unknown,
                cadence=settings.cadence, cycle=int(settings.cycle), profile=profile,
                reduced_intersection=float(settings.reduced_intersection), smear_scale=float(settings.smear_scale),
                basic_scale=float(settings.basic_scale))


def _report(scene, frame):
    settings = _settings(scene)
    data = {name: getattr(settings, name) for name in _DEFAULTS}
    data['cycle'] = int(data['cycle'])
    data.update({name: _override_map(getattr(settings, name)) for name in _MAPS})
    data['holds'] = [dict(start=row.start, end=row.end) for row in settings.holds]
    data['restarts'] = [row.frame for row in settings.restarts]
    _, curve = _curve(scene)
    keys = [] if curve is None else [dict(frame=float(row.co.x), value=float(row.co.y),
                                         interpolation=row.interpolation) for row in curve.keyframe_points]
    time = scene.frame_current + scene.frame_subframe if frame is None else _time(frame)
    return dict(schema='toon-line-boil-state.v1', frame=time, settings=data, keys=keys,
                regions=group_regions(scene), snapshot=snapshot(scene, frame=time))


def _replace_key(scene, frame, value):
    settings = _settings(scene)
    previous = settings.amount
    try:
        settings.amount = value
        _require(scene.keyframe_insert(data_path=AMOUNT_PATH, frame=frame, group='手绘重描'),
                 '未能写入手绘重描强度关键帧')
    finally:
        settings.amount = value if frame == scene.frame_current + scene.frame_subframe else previous


def execute(scene, request):
    """Inspect or change one Scene's line-boil author state with JSON-compatible data."""
    _require(type(request) is dict, '手绘重描请求必须是 JSON 对象')
    operation = request.get('operation')
    fields = {'inspect': {'frame'}, 'update': {'patch'}, 'reset': set(), 'apply_preset': set(),
              'hold': {'start', 'end'}, 'unhold': {'start', 'end'}, 'restart': {'frame'},
              'unrestart': {'frame'}, 'key': {'frame', 'value'}, 'remove_key': {'frame'}}
    _require(isinstance(operation, str) and operation in fields, '未知手绘重描操作')
    _require(not (set(request) - {'operation'} - fields[operation]), '手绘重描请求包含未知字段')
    settings = _settings(scene)
    frame = request.get('frame')
    if operation == 'inspect':
        return _report(scene, frame)
    _require(scene.library is None or scene.override_library is not None, '手绘重描需要可编辑的场景')
    if operation == 'update':
        _set(settings, _normalize_patch(request.get('patch')))
    elif operation == 'reset':
        bag, curve = _curve(scene)
        if curve is not None:
            bag.fcurves.remove(curve)
        _set(settings, dict(_DEFAULTS, groups={}, objects={}, materials={}, holds=[], restarts=[]))
    elif operation == 'apply_preset':
        pencil = getattr(scene, 'toon_viewport_preview', None)
        _require(getattr(pencil, 'style_mode', 'BASIC') == 'PRESET', '请先进入预设描边模式')
        _set(settings, dict(enabled=True, auto_preset=True))
    elif operation in {'hold', 'unhold'}:
        start, end = _holds([[request.get('start'), request.get('end')]])[0]
        current = [(row.start, row.end) for row in settings.holds]
        if operation == 'hold':
            proposed = [*current, (start, end)]
        else:
            proposed = [(a, b) for a, b in current if b < start or a > end]
            proposed.extend((a, start - 1) for a, b in current if a < start <= b)
            proposed.extend((end + 1, b) for a, b in current if a <= end < b)
        _set(settings, {'holds': _holds(proposed)})
    elif operation in {'restart', 'unrestart'}:
        frame = _frame_integer(frame)
        current = {row.frame for row in settings.restarts}
        if operation == 'restart':
            current.add(frame)
        else:
            current.discard(frame)
        _set(settings, _normalize_patch({'restarts': sorted(current)}))
    elif operation == 'key':
        frame = _time(scene.frame_current + scene.frame_subframe if frame is None else frame)
        value = _number(request.get('value', settings.amount), '强度', _LIMITS['amount'])
        _replace_key(scene, frame, value)
    elif operation == 'remove_key':
        frame = _time(scene.frame_current + scene.frame_subframe if frame is None else frame)
        bag, curve = _curve(scene)
        if curve is not None:
            point = next((row for row in curve.keyframe_points if abs(row.co.x - frame) < 1.0e-5), None)
            if point is not None:
                curve.keyframe_points.remove(point)
                if curve.keyframe_points:
                    curve.update()
                else:
                    bag.fcurves.remove(curve)
        _redraw(settings, None)
    return _report(scene, frame)


_CLASSES = (TOONBOIL_PG_Weight, TOONBOIL_PG_Hold, TOONBOIL_PG_Restart, TOONBOIL_PG_Settings)


def register():
    global _registered, _descriptor
    if _registered:
        return
    if hasattr(bpy.types.Scene, PROP):
        raise RuntimeError('此 Blender 已注册另一份手绘重描设置')
    try:
        for cls in _CLASSES:
            bpy.utils.register_class(cls)
            _classes_registered.append(cls)
        setattr(bpy.types.Scene, PROP, PointerProperty(type=TOONBOIL_PG_Settings))
        _descriptor = bpy.types.Scene.bl_rna.properties[PROP].as_pointer()
    except Exception:
        unregister()
        raise
    _registered = True


def unregister():
    global _registered, _descriptor
    current = bpy.types.Scene.bl_rna.properties.get(PROP)
    if _descriptor is not None:
        if current is None or current.as_pointer() != _descriptor:
            raise RuntimeError('手绘重描设置已由其他插件接管')
        delattr(bpy.types.Scene, PROP)
        _descriptor = None
    while _classes_registered:
        bpy.utils.unregister_class(_classes_registered[-1])
        _classes_registered.pop()
    _registered = False
