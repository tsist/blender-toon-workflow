# SPDX-License-Identifier: GPL-3.0-or-later
"""One owned replay material for locally driven Combine XYZ input sockets."""

from dataclasses import dataclass
import hashlib
import math
import re
import struct

from . import _playback_source_guard as guard


LIMIT = 12
_MATRIX_COMPONENT = re.compile(r"matrix_world\[[0-3]\]\[[0-3]\]\Z")
_UI_FIELDS = {"location", "width", "height", "dimensions", "select", "show_options", "show_preview", "label"}


class Unsupported(ValueError):
    """Decline this shader and keep the standard Solid-only adapter."""


@dataclass(frozen=True, slots=True)
class InputTree:
    tree: object
    paths: tuple
    dependency_objects: tuple


def inputs(tree, layer_objects):
    """Only admit ordinary scalar reads of local evaluated Object matrices."""
    animation = tree.animation_data
    if (tree.bl_idname != "ShaderNodeTree" or tree.library is not None
            or animation is None or animation.action is not None or animation.nla_tracks):
        raise Unsupported("只支持本地节点树的矩阵分量驱动")
    candidates = {}
    for node in tree.nodes:
        if node.bl_idname != "ShaderNodeCombineXYZ":
            continue
        for socket in node.inputs:
            if socket.bl_idname == "NodeSocketFloat" and not socket.is_linked and not node.mute:
                path = socket.path_from_id("default_value")
                candidates[path] = path.rsplit(".", 1)[0]
    paths, dependencies = {}, {}
    for fcurve in animation.drivers:
        driver = fcurve.driver
        if (fcurve.data_path not in candidates or fcurve.array_index != 0 or fcurve.modifiers
                or fcurve.mute or driver.type != "AVERAGE" or len(driver.variables) != 1):
            raise Unsupported("动态输入超出 Combine XYZ 标量矩阵驱动范围")
        variable = driver.variables[0]
        target = variable.targets[0] if len(variable.targets) == 1 else None
        original = target.id if target is not None else None
        if (variable.type != "SINGLE_PROP" or original is None or original.library is not None
                or getattr(original, "type", None) != "EMPTY" or layer_objects.get(original.name) != original
                or target.use_fallback_value or _MATRIX_COMPONENT.fullmatch(target.data_path) is None):
            raise Unsupported("动态输入读取了未受管的外部依赖")
        paths[fcurve.data_path] = candidates[fcurve.data_path]
        dependencies[guard._id(original)] = original
    if not 1 <= len(paths) <= LIMIT or len(paths) != len(animation.drivers):
        raise Unsupported("动态着色输入数量或标识超出范围")
    return InputTree(tree, tuple(paths[key] for key in sorted(paths)), tuple(dependencies.values()))


def _pointer(value):
    return guard._id(value)


def _socket_values(tree, paths):
    return tuple(float(tree.path_resolve(path).default_value) for path in paths)


def sample(inputs_by_tree, graph, layout):
    """Read the current VIEWPORT dependency graph. No evaluated ID escapes."""
    values = []
    for row in inputs_by_tree:
        evaluated = row.tree.evaluated_get(graph)
        animation = evaluated.animation_data
        if (not evaluated.is_evaluated or animation is None or len(animation.drivers) != len(row.paths)
                or any(not curve.driver.is_valid for curve in animation.drivers)):
            raise Unsupported("当帧着色节点组或驱动没有求值")
        values.extend(_socket_values(evaluated, row.paths))
    if not all(math.isfinite(value) for value in values):
        raise Unsupported("当帧着色输入含非有限值")
    return layout.pack(*values)


def _static_value(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if hasattr(value, "as_pointer"):
        return _pointer(value)
    return tuple(value)


def _properties(owner):
    return tuple((name, value) for name, value in guard._fields(owner) if name not in _UI_FIELDS)


def _definition(tree):
    """Stable clone definition for checks while the author's graph is inactive."""
    nodes = []
    for node in tree.nodes:
        sockets = tuple((socket.identifier, socket.bl_idname, socket.is_linked,
                         _static_value(getattr(socket, "default_value", None)))
                        for socket in (*node.inputs, *node.outputs))
        ramp = getattr(node, "color_ramp", None)
        ramp_fields = None if ramp is None else (
            _properties(ramp), tuple((element.position, tuple(element.color)) for element in ramp.elements))
        # Static child groups and image data still belong to the author. Their
        # references remain shared, while changed wiring is a clone revision.
        pointers = tuple((p.identifier, _pointer(getattr(node, p.identifier)))
                         for p in node.bl_rna.properties
                         if p.type == "POINTER" and not p.is_readonly
                         and p.identifier not in {"parent"} and getattr(node, p.identifier) is not None)
        mapping = getattr(node, "mapping", None)
        mapping_fields = None if mapping is None or not hasattr(mapping, "curves") else (
            _properties(mapping), tuple(tuple((tuple(point.location), point.handle_type) for point in curve.points)
                                        for curve in mapping.curves))
        nodes.append((node.name, node.bl_idname, _properties(node), pointers, sockets, ramp_fields, mapping_fields))
    links = tuple((link.from_node.name, link.from_socket.identifier,
                   link.to_node.name, link.to_socket.identifier, link.is_muted) for link in tree.links)
    interface = tuple((item.item_type, item.name, _properties(item))
                      for item in tree.interface.items_tree)
    return tuple(nodes), links, interface


def _animation_definition(block):
    animation = block.animation_data
    if animation is None:
        return None
    return (_pointer(animation.action), _pointer(animation.action_slot),
            tuple((track.name, track.mute, tuple(_pointer(strip.action) for strip in track.strips))
                  for track in animation.nla_tracks),
            tuple(guard._driver(curve) for curve in animation.drivers))


@dataclass(frozen=True, slots=True)
class Replay:
    source: object
    proxy: object
    inputs_by_tree: tuple
    targets: tuple
    copied_trees: tuple
    layout: struct.Struct

    def sample(self, graph):
        return sample(self.inputs_by_tree, graph, self.layout)

    def apply(self, packet):
        for target, value in zip(self.targets, self.layout.unpack(packet), strict=True):
            old = float(target.default_value)
            if old != value or (value == 0 and math.copysign(1., old) != math.copysign(1., value)):
                target.default_value = value

    def signature(self):
        definitions = tuple((_pointer(tree), _definition(tree)) for tree in self.copied_trees)
        animations = tuple(_animation_definition(block) for block in (self.source, *self.copied_trees))
        dependencies = tuple((_pointer(obj), _pointer(obj.parent), obj.parent_bone,
            tuple((constraint.type, _properties(constraint),
                   _pointer(getattr(constraint, "target", None)),
                   _pointer(getattr(constraint, "pole_target", None))) for constraint in obj.constraints))
            for row in self.inputs_by_tree for obj in row.dependency_objects)
        return hashlib.blake2b(repr((definitions, animations, dependencies)).encode(), digest_size=24).digest()

    def subscriptions(self):
        for tree in self.copied_trees:
            for node in tree.nodes:
                for socket in (*node.inputs, *node.outputs):
                    if hasattr(socket, "default_value"):
                        yield socket, "default_value"


def make(material, rows, charge, owned):
    """Clone only ancestors of dynamic groups, children before their users."""
    import bpy

    by_id = {_pointer(row.tree): row for row in rows}
    count = sum(len(row.paths) for row in rows)
    if not 1 <= count <= LIMIT:
        raise Unsupported("单材质着色回放超过标量预算")
    root = material.node_tree
    parents = {}
    pending = set()

    def inspect(tree):
        key = _pointer(tree)
        if key in parents:
            return bool(parents[key]) or key in by_id
        if key in pending:
            raise Unsupported("着色组引用存在循环")
        pending.add(key)
        children = []
        for node in tree.nodes:
            child = getattr(node, "node_tree", None)
            if child is not None and inspect(child):
                children.append((node.name, child))
        pending.remove(key)
        parents[key] = tuple(children)
        return bool(children) or key in by_id

    if not inspect(root):
        raise Unsupported("动态输入不属于当前材质")
    layout = struct.Struct(f"<{count}f")
    active_trees = {}
    copies = {}

    def choose(tree):
        key = _pointer(tree)
        if key not in active_trees:
            for _, child in parents[key]:
                choose(child)
            active_trees[key] = tree

    choose(root)
    # Includes native node/links/strings and conservative ownership overhead.
    charge(65536 + sum(65536 + 32768 * len(tree.nodes) for tree in active_trees.values()))
    for key, tree in active_trees.items():
        if key == _pointer(root):
            proxy = material.copy()
            owned.append((bpy.data.materials, proxy))
            proxy.name = material.name + " · 着色缓存"
            proxy.use_fake_user = False
            proxy.animation_data_clear()
            clone = proxy.node_tree
        else:
            clone = tree.copy()
            owned.append((bpy.data.node_groups, clone))
            clone.use_fake_user = False
        if _pointer(clone) == key:
            raise Unsupported("Blender 返回了共享的材质节点树")
        clone.animation_data_clear()
        for node_name, child in parents[key]:
            clone.nodes[node_name].node_tree = copies[_pointer(child)]
        copies[key] = clone
    stable = tuple(rows)
    targets = tuple(copies[_pointer(row.tree)].path_resolve(path) for row in stable for path in row.paths)
    return Replay(material, proxy, stable, targets, tuple(active_trees.values()), layout)
