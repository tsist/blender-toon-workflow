# SPDX-License-Identifier: GPL-3.0-or-later
"""Shot-local smear configuration and camera-aware motion analysis."""

from collections import deque
from itertools import combinations
import json
import math


SCENE_KEY = '_toon_smear_shots'
PROFILE = 'toon-smear-shots.v1'
DEFAULT_SETTINGS = {'poses': 3, 'spacing': 1, 'strength': 0.55}
DEFAULT_THRESHOLDS = {'speed': 0.30, 'screen': 0.015}

_REQUIRED = {'id', 'armature', 'bone', 'meshes', 'camera', 'start', 'end'}
_OPTIONAL = {'proximal', 'root', 'settings', 'thresholds', 'enabled', 'auto_frames', 'overrides', 'preset'}
_FRAME_LIMIT = 1_048_574
_SPEED_REFERENCE_FPS = 24
_MINIMUM_POSE_CHANGE = 0.45
_MINIMUM_SCREEN_FOOTPRINT = 0.22


def _name(value, label, *, optional=False):
    if optional and value in ('', None):
        return ''
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'请填写{label}的名称')
    return value


def _frame(value):
    if type(value) is not int or not -_FRAME_LIMIT <= value <= _FRAME_LIMIT:
        raise ValueError('请填写 Blender 支持范围内的整数帧号')
    return value


def _fields(value, allowed, label):
    if not isinstance(value, dict) or value.keys() - allowed:
        raise ValueError(f'{label}包含无效字段。可用字段为 {", ".join(sorted(allowed))}')
    return value


def _number(value, label):
    if type(value) not in (float, int):
        raise ValueError(f'{label}必须是有限数值')
    try:
        if math.isfinite(value):
            return float(value)
    except OverflowError:
        pass
    raise ValueError(f'{label}必须是有限数值')


def validate_settings(settings, *, partial=False):
    """Return a detached set of settings, with defaults unless editing a frame."""
    settings = _fields(settings, DEFAULT_SETTINGS.keys(), '姿势设置')
    result = {} if partial else dict(DEFAULT_SETTINGS)
    result.update(settings)
    if 'poses' in result and (type(result['poses']) is not int or result['poses'] not in (2, 3)):
        raise ValueError('姿势数只能是 2 或 3，其中包括当前姿势')
    if 'spacing' in result and (type(result['spacing']) is not int or result['spacing'] < 1):
        raise ValueError('取样间隔必须是大于零的整数帧数')
    if 'strength' in result:
        result['strength'] = _number(result['strength'], '历史姿势强度')
        if not 0 <= result['strength'] <= 1:
            raise ValueError('历史姿势强度必须在 0 到 1 之间')
    return result


def _thresholds(value):
    thresholds = dict(DEFAULT_THRESHOLDS)
    thresholds.update(_fields(value, DEFAULT_THRESHOLDS.keys(), '分析阈值'))
    labels = {'speed': '相对位移', 'screen': '画面间距比例'}
    result = {key: _number(number, labels[key]) for key, number in thresholds.items()}
    if result['speed'] <= 0 or not 0 < result['screen'] <= 1:
        raise ValueError('相对位移必须大于零，画面间距比例必须大于零且不超过一')
    return result


def _overrides(value):
    if not isinstance(value, dict):
        raise ValueError('手动设置必须按帧号记录')
    result = {}
    for frame, row in value.items():
        try:
            number = _frame(int(frame))
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError('手动设置的帧号无效') from error
        if type(frame) is not int and frame != str(number):
            raise ValueError('手动设置的帧号请用十进制整数填写')
        key = str(number)
        if key in result:
            raise ValueError(f'第 {key} 帧有重复的手动设置')
        row = _fields(row, {'mode', 'settings'}, '手动设置')
        mode = row.get('mode')
        if mode not in ('ADD', 'REMOVE', 'EDIT'):
            raise ValueError(f'第 {key} 帧的手动设置类型无效')
        settings = validate_settings(row.get('settings', {}), partial=True)
        result[key] = {'mode': mode, 'settings': {} if mode == 'REMOVE' else settings}
    return result


def validate_shot(shot):
    """Normalize a shot to saveable JSON values without resolving Scene data."""
    shot = _fields(shot, _REQUIRED | _OPTIONAL, '镜头配置')
    missing = _REQUIRED - shot.keys()
    if missing:
        raise ValueError(f'镜头配置缺少 {", ".join(sorted(missing))}')
    labels = {'id': '镜头', 'armature': '角色骨架', 'bone': '手或脚骨骼', 'camera': '镜头相机',
              'proximal': '前臂或小腿骨骼', 'root': '角色根骨'}
    result = {key: _name(shot[key], labels[key]) for key in ('id', 'armature', 'bone', 'camera')}
    result.update({key: _name(shot.get(key), labels[key], optional=True) for key in ('proximal', 'root')})
    if result['bone'] in (result['proximal'], result['root']):
        raise ValueError('手或脚需要选择独立于前臂、小腿和角色根骨的骨骼')
    meshes = shot['meshes']
    if not isinstance(meshes, (list, tuple)) or not meshes:
        raise ValueError('请至少选择一件参与拖影的网格')
    result['meshes'] = [_name(mesh, '网格') for mesh in meshes]
    if len(set(result['meshes'])) != len(meshes):
        raise ValueError('同一件网格只需添加一次')
    result['start'], result['end'] = _frame(shot['start']), _frame(shot['end'])
    if result['start'] > result['end']:
        raise ValueError('镜头结束帧必须大于或等于开始帧')
    result['settings'] = validate_settings(shot.get('settings', {}))
    result['thresholds'] = _thresholds(shot.get('thresholds', {}))
    preset = shot.get('preset', 'CUSTOM')
    if not isinstance(preset, str):
        raise ValueError('请选择有效的动作拖影预设')
    if preset != 'CUSTOM':
        from .smear_presets import PRESETS
        if preset not in PRESETS:
            raise ValueError('请选择有效的动作拖影预设')
    result['preset'] = preset
    result['enabled'] = shot.get('enabled', True)
    if type(result['enabled']) is not bool:
        raise ValueError('拖影开关必须为布尔值')
    auto_frames = shot.get('auto_frames', [])
    if not isinstance(auto_frames, (list, tuple)):
        raise ValueError('自动候选必须是帧号列表')
    result['auto_frames'] = sorted({_frame(frame) for frame in auto_frames})
    result['overrides'] = _overrides(shot.get('overrides', {}))
    return result


def _read(scene):
    raw = scene.get(SCENE_KEY)
    if raw is None:
        return {}
    try:
        state = json.loads(raw)
    except (TypeError, ValueError) as error:
        raise ValueError('无法读取已保存的拖影镜头') from error
    if (not isinstance(state, dict) or state.get('profile') != PROFILE
            or not isinstance(state.get('shots'), dict)):
        raise ValueError('工程中的拖影镜头使用了未知的保存格式')
    shots = state['shots']
    for key, shot in shots.items():
        shots[key] = validate_shot(shot)
        if key != shots[key]['id']:
            raise ValueError(f'已保存的拖影镜头标识与 {key!r} 不一致')
    return shots


def _write(scene, shots):
    if not shots:
        del scene[SCENE_KEY]
        return
    scene[SCENE_KEY] = json.dumps({'profile': PROFILE, 'shots': shots}, ensure_ascii=False,
                                 allow_nan=False, sort_keys=True, separators=(',', ':'))


def list_shots(scene):
    return sorted(_read(scene).values(), key=lambda shot: (shot['start'], shot['id']))


def load_shot(scene, shot_id):
    return _read(scene).get(_name(shot_id, '镜头'))


def save_shot(scene, shot):
    shot = validate_shot(shot)
    shots = _read(scene)
    shots[shot['id']] = shot
    _write(scene, shots)
    return shot


def delete_shot(scene, shot_id):
    shots = _read(scene)
    if _name(shot_id, '镜头') in shots:
        del shots[shot_id]
        _write(scene, shots)


def _settings_at(shot, override):
    return {**shot['settings'], **override.get('settings', {})}


def _history_fits(shot, frame, settings):
    oldest = frame - (settings['poses'] - 1) * settings['spacing']
    return shot['start'] <= oldest <= frame <= shot['end']


def effective_frames(shot):
    """Merge automatic candidates and edits. The shot master switch is separate."""
    shot = validate_shot(shot)
    overrides = shot['overrides']
    frames = set(shot['auto_frames'])
    frames.update(int(frame) for frame, row in overrides.items() if row['mode'] == 'ADD')
    result = {}
    for frame in sorted(frames):
        override = overrides.get(str(frame), {})
        settings = _settings_at(shot, override)
        if override.get('mode') != 'REMOVE' and _history_fits(shot, frame, settings):
            result[frame] = settings
    return result


def apply_override(shot, frame, mode, settings=None):
    """Return a detached shot with a manual choice applied at one frame."""
    shot = validate_shot(shot)
    frame = _frame(frame)
    if not shot['start'] <= frame <= shot['end']:
        raise ValueError('要修改的帧位于镜头区间以外')
    rows = shot['overrides']
    key = str(frame)
    if mode == 'RESET':
        rows.pop(key, None)
        return shot
    if mode == 'REMOVE':
        rows[key] = {'mode': 'REMOVE', 'settings': {}}
        return shot
    if mode not in ('ADD', 'EDIT'):
        raise ValueError('手动设置支持 ADD、REMOVE、EDIT 和 RESET')
    previous = rows.get(key, {})
    previous_mode = previous.get('mode')
    if mode == 'EDIT' and (previous_mode == 'REMOVE' or (
            previous_mode is None and frame not in shot['auto_frames'])):
        raise ValueError('请先补入这一帧，再修改该帧的姿势设置')
    changed = validate_settings({} if settings is None else settings, partial=True)
    override = {'mode': 'ADD' if previous_mode == 'ADD' else mode,
                'settings': {**previous.get('settings', {}), **changed}}
    if not _history_fits(shot, frame, _settings_at(shot, override)):
        raise ValueError('历史姿势会早于镜头开始帧。请减少姿势数或缩短取样间隔')
    rows[key] = override
    return shot


def _scene_object(scene, name, kind, label):
    obj = scene.objects.get(name)
    if obj is None or obj.type != kind:
        raise ValueError(f'当前场景中找不到名为 {name!r} 的{label}')
    return obj


def _scene_bindings(scene, shot):
    armature = _scene_object(scene, shot['armature'], 'ARMATURE', '骨架')
    camera = _scene_object(scene, shot['camera'], 'CAMERA', '相机')
    if camera.data.type not in ('PERSP', 'ORTHO'):
        raise ValueError('拖影镜头需要使用透视或正交相机')
    for name in shot['meshes']:
        mesh = _scene_object(scene, name, 'MESH', '网格')
        if not any(modifier.type == 'ARMATURE' and modifier.object == armature
                   and modifier.show_viewport and modifier.show_render for modifier in mesh.modifiers):
            raise ValueError(f'网格 {name!r} 需要使用骨架 {armature.name!r}，并在视口和渲染中启用骨架修改器')
    for key in ('bone', 'proximal', 'root'):
        name = shot[key]
        if name and armature.pose.bones.get(name) is None:
            raise ValueError(f'骨架 {armature.name!r} 中找不到骨骼 {name!r}')
    markers = [marker for marker in scene.timeline_markers
               if marker.camera and not marker.camera.hide_render]
    cuts = sorted(marker.frame for marker in markers if shot['start'] < marker.frame <= shot['end'])
    if cuts:
        raise ValueError(f'第 {cuts[0]} 帧是相机切点。请将开始帧和结束帧设在同一镜头内')
    active_camera = scene.camera
    if markers:
        # Blender chooses the first matching marker at ties, and uses the
        # earliest camera marker even before the first cut.
        eligible = [marker for marker in markers if marker.frame <= shot['start']]
        binding = (max(eligible, key=lambda marker: marker.frame) if eligible else
                   min(markers, key=lambda marker: marker.frame))
        active_camera = binding.camera
    if active_camera != camera:
        if active_camera is None:
            raise ValueError(f'第 {shot["start"]} 帧没有活动相机。请先设置镜头相机')
        raise ValueError(f'第 {shot["start"]} 帧的活动相机是 {active_camera.name!r}。'
                         f'请按实际镜头选择相机，当前选择为 {camera.name!r}')
    return armature, camera


def validate_scene_shot(scene, shot):
    """Validate scene bindings and ensure the configured range stays inside one cut."""
    shot = validate_shot(shot)
    _scene_bindings(scene, shot)
    return shot


def _reference_bone(armature, shot):
    if shot['root']:
        return shot['root']
    ancestors = list(reversed(armature.pose.bones[shot['bone']].parent_recursive))
    for bone in ancestors:
        name = bone.name.casefold().replace('-', '_').replace(' ', '_')
        if bone.name != shot['proximal'] and (name.endswith('root') or name in (
                'master', 'global', 'hips', 'pelvis', 'cog', '根骨', '中心', 'センター', '全ての親')):
            return bone.name
    if len(ancestors) > 1 and ancestors[0].name != shot['proximal'] and len(ancestors[0].children) > 1:
        return ancestors[0].name
    return ''


def _probe_bones(scene, armature, shot):
    """Use fingertips or toes where the selected deformer has weighted branches."""
    bone = armature.data.bones[shot['bone']]
    proximal = armature.data.bones.get(shot['proximal'])
    if proximal is None:
        proximal = next((parent for parent in bone.parent_recursive if parent.use_deform), None)
    length = bone.length
    if proximal is not None:
        # Small wrist/ankle controls should not amplify motion noise.
        length = max(length, proximal.length * 0.30)
    weighted_groups = {group.name for name in shot['meshes']
                       for group in scene.objects[name].vertex_groups}
    tips = []
    for branch in bone.children:
        descendants = [child for child in (branch, *branch.children_recursive)
                       if child.use_deform and child.name in weighted_groups]
        if descendants:
            tip = max(descendants, key=lambda item: (item.tail_local - bone.head_local).length_squared)
            tips.append(((tip.tail_local - bone.head_local).length_squared, tip.name))
    tips.sort(reverse=True)
    return length, tuple(name for _, name in tips[:3])


def _sample(armature, bone_name, root_name, tip_names, radius):
    bones = armature.pose.bones
    bone = bones[bone_name]
    head, tail = bone.head.copy(), bone.tail.copy()
    center = head.lerp(tail, 0.6)
    basis = bone.matrix.to_3x3()
    x_offset, z_offset = basis.col[0] * radius, basis.col[2] * radius
    anchors = (head, tail, center, center + x_offset, center - x_offset,
               center + z_offset, center - z_offset, *(bones[name].tail.copy() for name in tip_names))
    world_matrix = armature.matrix_world.copy()
    relative = anchors
    if root_name:
        root = bones[root_name].matrix.inverted()
        relative = tuple(root @ point for point in anchors)
    return relative, anchors, world_matrix


def _motion_squared(left, right):
    # Corresponding landmarks allow a genuine pivot or toe/hand twist to move
    # without a matching change in wrist or ankle position.
    return max((a - b).length_squared for a, b in zip(left, right))


def _screen_settings(scene):
    render = scene.render
    width = render.resolution_x * render.pixel_aspect_x
    height = render.resolution_y * render.pixel_aspect_y
    left, right, bottom, top = (0.0, 1.0, 0.0, 1.0)
    if render.use_border:
        left, right = render.border_min_x, render.border_max_x
        bottom, top = render.border_min_y, render.border_max_y
    if not left < right or not bottom < top:
        raise ValueError('渲染框必须有可见的宽度和高度')
    short_side = min(width, height)
    if render.use_border and render.use_crop_to_border:
        short_side = min(width * (right - left), height * (top - bottom))
    return left, right, bottom, top, width / short_side, height / short_side


def _project_poses(scene, camera, history, screen):
    # Blender's view frame includes lens shift, sensor fit and pixel aspect.
    # Compute the inverse and view frame once for all poses at this exposure.
    data = camera.data
    view = camera.matrix_world.normalized().inverted()
    # view_frame uses top-right, bottom-right, bottom-left, top-left order.
    maximum, _, minimum, _ = data.view_frame(scene=scene)
    perspective = data.type == 'PERSP'
    if perspective:
        maximum /= -maximum.z
        minimum /= -minimum.z
    left, bottom = minimum.x, minimum.y
    inv_width, inv_height = 1.0 / (maximum.x - left), 1.0 / (maximum.y - bottom)
    crop_left, crop_right, crop_bottom, crop_top, scale_x, scale_y = screen
    near, far = data.clip_start, data.clip_end
    projected = []
    for pose in history:
        points = []
        in_frame = False
        for world in pose:
            local = view @ world
            depth = -local.z
            if not near <= depth <= far:
                continue
            divisor = depth if perspective else 1.0
            x, y = (local.x / divisor - left) * inv_width, (local.y / divisor - bottom) * inv_height
            if crop_left <= x <= crop_right and crop_bottom <= y <= crop_top:
                in_frame = True
            else:
                x = min(max(x, crop_left), crop_right)
                y = min(max(y, crop_bottom), crop_top)
            points.append((x * scale_x, y * scale_y))
        if not in_frame:
            return []
        projected.append(points)
    return projected


def _separation(scene, camera, history, threshold, screen):
    import numpy as np

    poses = _project_poses(scene, camera, history, screen)
    if not poses:
        return False
    positions = [np.asarray(pose) for pose in poses]
    extents = [float(np.ptp(pose, axis=0).max()) for pose in positions]
    for (left, left_extent), (right, right_extent) in combinations(zip(positions, extents), 2):
        footprint = min(left_extent, right_extent)
        limit = max(threshold, footprint * _MINIMUM_SCREEN_FOOTPRINT)**2
        # A rotated footprint can land on top of its earlier image even if
        # individual matching landmarks moved. Compare nearest points both ways.
        delta = left[:, None, :] - right[None, :, :]
        distances = np.einsum('ijk,ijk->ij', delta, delta)
        if distances.min(axis=1).mean() < limit and distances.min(axis=0).mean() < limit:
            return False
    return True


def analyze(context, shot):
    """Recompute automatic candidates while retaining manual overrides."""
    scene = context.scene
    shot = validate_shot(shot)
    armature, camera = _scene_bindings(scene, shot)
    root_name = _reference_bone(armature, shot)
    bone_name = shot['bone']
    reference_length, tip_names = _probe_bones(scene, armature, shot)
    fps = scene.render.fps / scene.render.fps_base
    minimum_speed = reference_length * shot['thresholds']['speed'] * _SPEED_REFERENCE_FPS / fps
    speed_threshold = minimum_speed**2
    pose_threshold = (reference_length * shot['thresholds']['speed'] * _MINIMUM_POSE_CHANGE)**2
    spacing = shot['settings']['spacing']
    poses = shot['settings']['poses']
    oldest_offset = spacing * (poses - 1)
    shot['auto_frames'] = []
    if oldest_offset > shot['end'] - shot['start']:
        return shot

    screen = _screen_settings(scene)
    threshold = shot['thresholds']['screen']
    samples = deque(maxlen=oldest_offset + 1)
    original_frame, original_subframe, original_camera = (
        scene.frame_current, scene.frame_subframe, scene.camera)
    depsgraph = context.evaluated_depsgraph_get()
    try:
        for frame in range(shot['start'], shot['end'] + 1):
            scene.frame_set(frame)
            if scene.camera != camera:
                raise ValueError(f'镜头区间内的活动相机在第 {frame} 帧改变了')
            samples.append(_sample(armature.evaluated_get(depsgraph), bone_name, root_name,
                                   tip_names, reference_length * 0.23))
            if len(samples) < samples.maxlen:
                continue
            if _motion_squared(samples[-1][0], samples[-2][0]) < speed_threshold:
                continue
            exposures = [samples[-1 - age * spacing] for age in range(poses)]
            if any(_motion_squared(left[0], right[0]) < pose_threshold
                   for left, right in combinations(exposures, 2)):
                continue
            history = [tuple(matrix @ point for point in points) for _, points, matrix in exposures]
            if _separation(scene, camera.evaluated_get(depsgraph), history, threshold, screen):
                shot['auto_frames'].append(frame)
    finally:
        scene.frame_set(original_frame, subframe=original_subframe)
        if scene.camera != original_camera:
            scene.camera = original_camera
    return shot
