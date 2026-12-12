# SPDX-License-Identifier: GPL-3.0-or-later
"""Saved shot operations shared by the sidebar and the public Blender runner."""
from math import isclose

from . import smear_analysis as analysis
from . import smear_geometry as geometry
from .smear_presets import PRESETS


_TARGET = {'armature', 'bone', 'proximal', 'root', 'meshes', 'camera', 'start', 'end'}
_CONFIG = _TARGET | {'settings', 'thresholds', 'preset'}


def _configured(context, saved, shot_id, config):
    if not isinstance(config, dict) or config.keys() - _CONFIG:
        raise ValueError('镜头配置包含未知字段')
    shot = dict(saved or {}, id=shot_id)
    preset = config.get('preset', shot.get('preset', 'CUSTOM'))
    if not isinstance(preset, str) or (preset != 'CUSTOM' and preset not in PRESETS):
        raise ValueError('请选择有效的拖影预设')
    profile = PRESETS.get(preset, {})
    config = dict(config)
    for key in ('settings', 'thresholds'):
        incoming = config.get(key, {})
        if not isinstance(incoming, dict):
            raise ValueError('拖影参数需要使用对象格式')
        base = profile.get(key, shot.get(key, {}))
        config[key] = {**base, **incoming}
    shot.update(config)
    shot = analysis.validate_shot(shot)
    if profile:
        # Blender stores slider values at single precision. Keep the canonical
        # numbers so the same preset makes identical decisions via GUI and CLI.
        if all(isclose(shot[group][key], value, rel_tol=1e-6, abs_tol=1e-8)
               for group in ('settings', 'thresholds') for key, value in profile[group].items()):
            for group in ('settings', 'thresholds'):
                shot[group] = dict(profile[group])
        else:
            shot['preset'] = 'CUSTOM'
    if saved and (any(saved.get(key) != shot[key] for key in _TARGET | {'thresholds'})
                  or any(saved['settings'][key] != shot['settings'][key] for key in ('poses', 'spacing'))):
        shot['auto_frames'] = []
    analysis.validate_scene_shot(context.scene, shot)
    return shot


def execute(context, request):
    operation = request['operation']
    shot_id = request.get('shot_id')
    if not isinstance(shot_id, str) or not shot_id.strip():
        raise ValueError('请填写镜头和肢体的名称')
    scene = context.scene
    if operation != 'inspect' and (scene.library or not scene.is_editable):
        raise ValueError('请在可编辑的场景工作副本中设置拖影')
    saved = analysis.load_shot(scene, shot_id)
    shot = saved
    if operation == 'configure' or operation == 'analyze' and 'config' in request:
        shot = _configured(context, saved, shot_id, request['config'])
    if shot is None:
        raise ValueError(f'尚未设置拖影镜头 {shot_id}')

    if operation == 'analyze':
        shot = analysis.analyze(context, shot)
    elif operation == 'override':
        shot = analysis.apply_override(shot, request['frame'], request['mode'], request.get('settings'))
    elif operation in {'enable', 'disable'}:
        shot = dict(shot, enabled=operation == 'enable')
    elif operation not in {'configure', 'bake', 'inspect', 'clear'}:
        raise ValueError(f'未知的拖影操作 {operation}')

    frames = analysis.effective_frames(shot)
    result = {'shot': shot, 'frames': sorted(frames), 'effective': frames}
    if operation == 'inspect':
        return result
    if shot['enabled'] and operation != 'clear' and any(row['strength'] for row in frames.values()):
        from . import media_render_ui, shot_look_ui
        look = shot_look_ui.snapshot(scene)
        if look and look.get('background_objects'):
            raise ValueError('此镜头使用了前景与背景分区。拖影联合输出需要统一的画面风格，请先在工作副本中调整。')
        media = getattr(scene, media_render_ui.PROP, None)
        if media and media.enabled and media.line_mode == 'EXCLUDE':
            raise ValueError('此镜头已排除艺术线。请在原生媒体输出中选择艺术叠层，再生成拖影线稿。')
    if operation == 'clear':
        geometry.clear(context, shot_id)
        shot = dict(shot, enabled=False)
        result['shot'] = shot
    elif operation == 'disable':
        geometry.set_enabled(context, shot_id, False)
    elif operation == 'override':
        result['bake'] = geometry.bake(context, shot, frames, only_frames={request['frame']})
    else:
        result['bake'] = geometry.bake(context, shot, frames)
    analysis.save_shot(scene, shot)
    return result
