# SPDX-License-Identifier: GPL-3.0-or-later
"""Author-state fingerprint when the original Scene's graph is inactive."""

import hashlib

import numpy as np


MAX_POINTS = 65536
DRAW_CURVE_LIMIT = 128
_UNBATCHABLE = set()
_RNA_FIELDS = {}


def _id(value):
    return 0 if value is None else value.as_pointer()


def _values(owner, names):
    return tuple(getattr(owner, name, None) for name in names)


def _matrix(value):
    return tuple(component for row in value for component in row)


def _fields(block):
    key = block.bl_rna.identifier
    names = _RNA_FIELDS.get(key)
    if names is None:
        names = tuple((prop.identifier, getattr(prop, 'is_array', False)) for prop in block.bl_rna.properties
                      if not prop.is_readonly and prop.type in {'BOOLEAN', 'INT', 'FLOAT', 'ENUM', 'STRING'})
        _RNA_FIELDS[key] = names
    return tuple((name, tuple(getattr(block, name)) if sequence else getattr(block, name)) for name, sequence in names)


def _batch(digest, collection, namespace, name, width, dtype, fallback):
    if not len(collection):
        return
    key = namespace, name
    if key not in _UNBATCHABLE:
        try:
            values = np.empty(width * len(collection), dtype=dtype)
            collection.foreach_get(name, values)
            digest.update(values)
            return
        except (AttributeError, TypeError, ValueError, RuntimeError):
            _UNBATCHABLE.add(key)
    digest.update(repr(tuple(fallback(row) for row in collection)).encode('utf8'))


def _action_curves(action):
    for layer in action.layers:
        for strip in layer.strips:
            for bag in getattr(strip, 'channelbags', ()):
                yield bag.slot_handle, bag.fcurves


def _nla(strips, actions):
    for strip in strips:
        action = getattr(strip, 'action', None)
        if action is not None:
            actions[_id(action)] = action
        yield (_id(action), _id(getattr(strip, 'action_slot', None)), _fields(strip),
               tuple(_nla(getattr(strip, 'strips', ()), actions)))


def _driver(curve):
    driver = curve.driver
    return (_values(curve, ('data_path', 'array_index', 'mute')), _values(driver, ('type', 'expression', 'use_self')),
            tuple((variable.name, variable.type, tuple((_id(target.id), _values(target, (
                'data_path', 'bone_target', 'transform_type', 'transform_space', 'rotation_mode')))
                for target in variable.targets)) for variable in driver.variables))


def author_actions(layer):
    actions = {}
    seen = set()
    for obj in layer.objects:
        for owner in (obj, obj.data, getattr(obj.data, 'shape_keys', None)):
            key = _id(owner)
            if key in seen:
                continue
            seen.add(key)
            animation = getattr(owner, 'animation_data', None)
            if animation is None:
                continue
            if animation.action is not None:
                actions[_id(animation.action)] = animation.action
            for track in animation.nla_tracks:
                list(_nla(track.strips, actions))
    return tuple(actions.values())


def curve_count(actions):
    return sum(len(curves) for action in actions for _, curves in _action_curves(action))


def key_coordinates(actions):
    """Read the current published Action points without retaining RNA Keyframes."""
    digest = hashlib.blake2b(digest_size=20)
    for action in actions:
        for slot, curves in _action_curves(action):
            digest.update(repr((slot, len(curves))).encode('ascii'))
            for curve in curves:
                points = curve.keyframe_points
                digest.update(repr((curve.data_path, curve.array_index, len(points))).encode('utf8'))
                _batch(digest, points, 'keyframe', 'co', 2, np.float32, lambda point: tuple(point.co))
    return digest.digest()


def signature(layer):
    """Hash author transforms, poses, shapes and complete keyframe inputs."""
    digest = hashlib.blake2b(digest_size=24)
    actions = {}
    animation_owners = set()
    shape_owners = set()

    def add(value):
        digest.update(repr(value).encode('utf8'))
        digest.update(b'\0')

    for obj in layer.objects:
        add((_id(obj), obj.name, _id(obj.data), obj.type, obj.hide_viewport, obj.hide_get(view_layer=layer),
             _matrix(obj.matrix_basis)))
        if obj.pose is not None:
            bones = obj.pose.bones
            add(tuple((bone.name, bone.rotation_mode) for bone in bones))
            _batch(digest, bones, 'pose', 'matrix_basis', 16, np.float32, lambda bone: _matrix(bone.matrix_basis))
        keys = getattr(obj.data, 'shape_keys', None)
        if keys is not None and _id(keys) not in shape_owners:
            shape_owners.add(_id(keys))
            blocks = keys.key_blocks
            add(tuple((key.name, _id(key.relative_key)) for key in blocks))
            _batch(digest, blocks, 'shape', 'value', 1, np.float32, lambda key: key.value)
            _batch(digest, blocks, 'shape', 'mute', 1, np.bool_, lambda key: key.mute)
        for owner in (obj, obj.data, keys):
            key = _id(owner)
            if key in animation_owners:
                continue
            animation_owners.add(key)
            animation = getattr(owner, 'animation_data', None)
            if animation is None:
                continue
            if animation.action is not None:
                actions[_id(animation.action)] = animation.action
            add((_id(owner), _id(animation.action), _id(animation.action_slot),
                 _values(animation, ('use_nla', 'action_blend_type', 'action_extrapolation', 'action_influence'))))
            for driver in animation.drivers:
                add(_driver(driver))
            for track in animation.nla_tracks:
                add((track.name, track.mute, track.is_solo, tuple(_nla(track.strips, actions))))

    count = 0
    for identity, action in actions.items():
        add((identity, action.name, _values(action, ('use_frame_range', 'frame_start', 'frame_end', 'use_cyclic'))))
        for slot, curves in _action_curves(action):
            add(slot)
            for curve in curves:
                points, samples = curve.keyframe_points, curve.sampled_points
                count += len(points) + len(samples)
                if count > MAX_POINTS:
                    raise ValueError('原始 Action 的关键帧超出安全检查预算，已回实时')
                add((_values(curve, ('data_path', 'array_index', 'mute', 'extrapolation', 'auto_smoothing')),
                     tuple((modifier.type, _fields(modifier)) for modifier in curve.modifiers), len(points), len(samples)))
                for collection, fields in ((points, ('co', 'handle_left', 'handle_right')), (samples, ('co',))):
                    if len(collection):
                        values = np.empty(2 * len(collection), dtype=np.float32)
                        for name in fields:
                            collection.foreach_get(name, values)
                            digest.update(values)
                for name in ('interpolation', 'easing', 'handle_left_type', 'handle_right_type'):
                    _batch(digest, points, 'keyframe', name, 1, np.int32, lambda point: getattr(point, name, None))
                for name in ('amplitude', 'back', 'period'):
                    _batch(digest, points, 'keyframe', name, 1, np.float32, lambda point: getattr(point, name, None))
    return digest.digest()
