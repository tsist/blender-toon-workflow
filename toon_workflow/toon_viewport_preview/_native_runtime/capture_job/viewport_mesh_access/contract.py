# SPDX-License-Identifier: GPL-3.0-or-later
"""Capabilities of a current Blender viewport mesh and its active Toon consumers."""

from dataclasses import dataclass

from ..verified_access.guard import _attribute_only, _GEOMETRY_FIELDS


FIXED = {
    'freestyle_edge': ('EDGE', 'BOOLEAN'),
    'sharp_edge': ('EDGE', 'BOOLEAN'),
    'sharp_face': ('FACE', 'BOOLEAN'),
    'material_index': ('FACE', 'INT'),
}
DOMAINS = {'POINT': 'vertices', 'EDGE': 'edges', 'FACE': 'polygons', 'CORNER': 'loops'}


@dataclass(frozen=True)
class LayerUse:
    kind: str
    selector: int | str
    required: bool = True


def _selector(mode, value):
    if mode == 'INDEX' and type(value) is int and value >= 0:
        return value
    if mode == 'NAME' and isinstance(value, str):
        return value
    raise ValueError('Unsupported capture layer selector')


def _paint_layers(brush):
    for field in ('width_map', 'alpha_map'):
        mapping = brush[field]
        if mapping is None:
            continue
        selection = mapping['selection']
        if set(selection) == {'name'}:
            key = _selector('NAME', selection['name'])
        elif set(selection) == {'index'}:
            key = _selector('INDEX', selection['index'])
        else:
            raise ValueError('Unsupported capture paint layer selector')
        yield LayerUse('color', key, mapping['missing'] == 'error')


def _texture_layers(effect):
    for texture in effect['maps'].values():
        if not texture['enabled']:
            continue
        source = texture['source_type']
        coordinates = texture['uv_source']
        if source == 'OBJECT_COLOR':
            kind, prefix = 'color', 'object_color'
        elif source == 'IMAGE' and coordinates == 'UV':
            kind, prefix = 'uv', 'uv'
        elif source == 'IMAGE' and coordinates in ('STROKE', 'SCREEN', 'WORLD'):
            continue
        else:
            raise ValueError('Unsupported capture texture input')
        mode = texture[prefix + '_selection_mode']
        yield LayerUse(kind, _selector(mode, texture[prefix + '_' + mode.lower()]))


def required_layers(plan, effects, intersection, disabled):
    """Collect the geometry inputs read by possible boundary and intersection brushes."""
    aliases = {(row['group'], row['slot']): row['brush_id']
               for row in plan['raw']['request'].get('boundary_aliases', ())}
    brushes = []
    for group in plan['groups']:
        if group['id'] in disabled:
            continue
        for slot in group['brush_slots']:
            actual = aliases.get((group['id'], slot), group['brush_meta'][slot]['uid'] or slot)
            brushes.append((group['brushes'][slot], actual))
    if intersection is not None:
        for group in intersection['groups']:
            if group['id'] in disabled:
                continue
            channels = group.get('channels')
            if channels is not None:
                brushes.extend((row['brush'], row['actual_brush'])
                               for row in channels.values() if row['enabled'])
            elif group['visible_enabled'] or group['hidden_enabled']:
                brushes.append((group['brush'], group['actual_brush']))
    layers = set()
    for brush, actual in brushes:
        layers.update(_paint_layers(brush))
        if actual in effects:
            layers.update(_texture_layers(effects[actual]))
    return frozenset(layers)


def _selection(layers, selector):
    if isinstance(selector, int):
        return layers[selector] if selector < len(layers) else None
    return next((layer for layer in layers if layer.name == selector), None)


def _layer_signature(mesh, layer, kind):
    if kind == 'uv':
        if len(layer.uv) == len(mesh.loops):
            return layer.name, 'CORNER', 'FLOAT2'
    elif (layer.domain in ('POINT', 'CORNER') and layer.data_type in ('FLOAT_COLOR', 'BYTE_COLOR')
          and len(layer.data) == len(getattr(mesh, DOMAINS[layer.domain]))):
        return layer.name, layer.domain, layer.data_type
    return None


def _check_layers(source, mesh, uses, subdivided):
    for use in uses:
        collection = 'uv_layers' if use.kind == 'uv' else 'color_attributes'
        base = _selection(getattr(source, collection), use.selector)
        result = _selection(getattr(mesh, collection), use.selector)
        if base is None and result is None and not use.required:
            continue
        if base is None or result is None:
            return 'missing_' + use.kind + '_layer'
        signature = _layer_signature(mesh, result, use.kind)
        if signature is None or _layer_signature(source, base, use.kind) != signature:
            return 'changed_' + use.kind + '_layer'
        if subdivided and signature[1:] != ('POINT', 'FLOAT_COLOR'):
            # UV and corner/byte interpolation on these stacks has not been admitted.
            return 'subdivision_sampled_' + use.kind + '_layer'
    return None


def _shape(mesh):
    return len(mesh.vertices), len(mesh.edges), len(mesh.polygons), len(mesh.loops)


def _check_fixed(source, mesh):
    for name, schema in FIXED.items():
        old = source.attributes.get(name)
        new = mesh.attributes.get(name)
        if (old is None) != (new is None):
            return name
        if old is not None:
            for owner, row in ((source, old), (mesh, new)):
                if (row.domain, row.data_type) != schema or len(row.data) != len(getattr(owner, DOMAINS[schema[0]])):
                    return name
    return None


def _material_slots(obj):
    return tuple((slot.link, (slot.material.original or slot.material).as_pointer() if slot.material else 0)
                 for slot in obj.material_slots)


def _independent_nodes(modifier, protected):
    tree = modifier.node_group
    if tree is None:
        return False
    outputs = (node for node in tree.nodes if node.bl_idname == 'NodeGroupOutput' and node.is_active_output)
    if any(socket.type != 'GEOMETRY' and socket.bl_idname != 'NodeSocketVirtual'
           for node in outputs for socket in node.inputs):
        return False  # Modifier output sockets may write attributes through their bindings.
    return _attribute_only(tree, protected) is not None


def _modifier_family(obj, evaluated, source, mesh):
    modifiers = tuple(modifier for modifier in evaluated.modifiers if modifier.show_viewport)
    kinds = tuple(modifier.type for modifier in modifiers)
    if not kinds or kinds == ('ARMATURE',):
        return ('unmodified' if not kinds else 'armature'), None
    if kinds.count('SUBSURF') != 1:
        return None, 'unsupported_modifier_stack'
    index = kinds.index('SUBSURF')
    before, after = kinds[:index], kinds[index+1:]
    if 'ARMATURE' in after:
        return None, 'armature_after_subdivision'
    if before not in ((), ('ARMATURE',), ('NODES',), ('ARMATURE', 'NODES')) or after not in ((), ('MASK',)):
        return None, 'unsupported_modifier_order'
    sub = modifiers[index]
    if (sub.subdivision_type not in ('CATMULL_CLARK', 'SIMPLE')
            or getattr(sub, 'use_adaptive_subdivision', False)
            or getattr(getattr(obj, 'cycles', None), 'use_adaptive_subdivision', False)):
        return None, 'unsupported_subdivision'
    if after:
        mask = modifiers[-1]
        if mask.mode != 'VERTEX_GROUP' or mask.use_smooth:
            return None, 'unsupported_subdivision_mask'
    if 'NODES' in before:
        protected = _GEOMETRY_FIELDS.union(group.name for group in obj.vertex_groups)
        protected = protected.union(layer.name for data in (source, mesh)
                                    for collection in (data.uv_layers, data.color_attributes)
                                    for layer in collection)
        if not _independent_nodes(modifiers[index-1], protected):
            return None, 'unsupported_geometry_nodes'
    return ('subdivision_mask' if after else 'subdivision'), None


def admit(obj, evaluated, graph, uses):
    """Return the single borrowed Blender mesh, or a reason to capture all layers."""
    if (obj.type != 'MESH' or obj.mode != 'OBJECT' or obj.is_evaluated
            or evaluated.type != 'MESH' or not evaluated.is_evaluated or evaluated.original != obj
            or getattr(obj, 'is_instancer', False) or getattr(evaluated, 'is_from_instancer', False)):
        return None, 'unsupported_object'
    if graph.mode != 'VIEWPORT':
        return None, 'unsupported_graph'
    source, mesh = obj.data, evaluated.data  # RNA resolves deferred subdivision here.
    if source is None or mesh is None or source.is_editmode or mesh.is_editmode:
        return None, 'unavailable_object_mesh'
    family, decline = _modifier_family(obj, evaluated, source, mesh)
    if decline is not None:
        return None, decline
    shape = _shape(mesh)
    points, edges, faces, corners = shape
    if ((not points and (edges or faces or corners)) or bool(faces) != bool(corners) or corners < faces*3
            or (family in ('unmodified', 'armature') and shape != _shape(source))):
        return None, 'invalid_mesh_topology'
    if _material_slots(obj) != _material_slots(evaluated):
        return None, 'changed_material_slots'
    mismatch = _check_fixed(source, mesh)
    if mismatch is not None:
        return None, 'changed_' + mismatch
    decline = _check_layers(source, mesh, uses, family.startswith('subdivision'))
    if decline is not None:
        return None, decline
    return mesh, family
