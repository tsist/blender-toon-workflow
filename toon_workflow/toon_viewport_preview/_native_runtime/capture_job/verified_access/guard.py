# SPDX-License-Identifier: GPL-3.0-or-later
"""Reversibly certify detached Mesh columns before borrowing RENDER data."""

from collections import OrderedDict
from contextvars import ContextVar
from hashlib import sha256
from inspect import getsource
from os import environ
from threading import RLock
from textwrap import dedent
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


_AUTHOR_ATTRIBUTES = ('freestyle_edge', 'sharp_edge', 'sharp_face', 'material_index')
_FIXED_COLUMNS = ('edges', 'loop_edge', 'loop_vertex', 'face_start', 'triangles', 'triangle_loops',
                  'triangle_polygons', 'face_material', 'marks', 'smoothing')
_GEOMETRY_FIELDS = frozenset(('position', 'normal', 'id', 'material_index', 'corner_vert', 'corner_edge',
    'crease_edge', 'crease_vert', 'sharp_edge', 'sharp_face', 'freestyle_edge', 'custom_normal', 'custom_normals',
    'rest_position', 'uv_seam', 'skin'))


def _pointer(block):
    return int(block.as_pointer()) if block is not None else 0


def _author_schema(mesh):
    def attribute(value):
        return None if value is None else (value.name, value.domain, value.data_type)

    colors = tuple((attribute(value), len(value.data)) for value in mesh.color_attributes)
    uv = tuple((layer.name, len(layer.data)) for layer in mesh.uv_layers)
    fixed = tuple(attribute(mesh.attributes.get(name)) for name in _AUTHOR_ATTRIBUTES)
    return colors, uv, fixed


def _contains_source_layers(original, evaluated):
    original_colors, original_uv, original_fixed = original
    evaluated_colors, evaluated_uv, evaluated_fixed = evaluated
    return (set(schema for schema, _ in original_colors) <= set(schema for schema, _ in evaluated_colors)
            and set(name for name, _ in original_uv) <= set(name for name, _ in evaluated_uv)
            and all(a is None or a == b for a, b in zip(original_fixed, evaluated_fixed, strict=True)))


def _geometry_inputs(node):
    return [link for socket in node.inputs if socket.type == 'GEOMETRY' for link in socket.links
            if link.is_valid and not getattr(link, 'is_muted', False)]


def _attribute_only(group, protected):
    """Certify a single geometry passthrough writing only independent POINT fields."""
    if group is None:
        return None
    outputs = [node for node in group.nodes if node.bl_idname == 'NodeGroupOutput' and node.is_active_output]
    if len(outputs) != 1:
        return None
    node = outputs[0]
    visited, stores = set(), []
    while node.bl_idname != 'NodeGroupInput':
        if node.name in visited or node.mute:
            return None
        visited.add(node.name)
        if node.bl_idname == 'GeometryNodeStoreNamedAttribute':
            name = node.inputs.get('Name')
            if (node.domain != 'POINT' or node.data_type not in ('FLOAT', 'FLOAT_VECTOR') or name is None
                    or name.is_linked or not name.default_value.isidentifier() or name.default_value in protected):
                return None
            stores.append((node.name, node.data_type, name.default_value))
        elif node.bl_idname != 'NodeGroupOutput':
            return None
        links = _geometry_inputs(node)
        if len(links) != 1 or links[0].from_socket.type != 'GEOMETRY':
            return None
        node = links[0].from_node
    if sum(socket.type == 'GEOMETRY' for socket in node.outputs) != 1:
        return None
    return _pointer(group), tuple(stores)


def _modifier_contract(modifier, protected):
    kind = modifier.type
    if not modifier.show_render or kind == 'ARMATURE':
        return ()
    if kind == 'SUBSURF' and modifier.subdivision_type in ('CATMULL_CLARK', 'SIMPLE'):
        return (modifier.subdivision_type, modifier.render_levels, modifier.uv_smooth, modifier.boundary_smooth,
                modifier.use_creases, modifier.use_custom_normals, getattr(modifier, 'use_limit_surface', True))
    if kind == 'MASK' and modifier.mode == 'VERTEX_GROUP':
        return (modifier.mode, modifier.vertex_group, modifier.invert_vertex_group, modifier.threshold,
                modifier.use_smooth)
    if kind == 'DISPLACE' and modifier.texture is None:
        return (modifier.direction, modifier.space, modifier.vertex_group, modifier.strength, modifier.mid_level)
    if kind == 'NODES':
        return _attribute_only(getattr(modifier, 'node_group', None), protected)
    return None


def _protected_fields(obj, original, evaluated):
    fields = set(_GEOMETRY_FIELDS)
    fields.update(group.name for group in getattr(obj, 'vertex_groups', ()))
    for colors, uv, _ in (original, evaluated):
        fields.update(schema[0] for schema, _ in colors)
        fields.update(name for name, _ in uv)
    return fields


def _same(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and np.array_equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[key], b[key]) for key in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, (str, bool, int, float, np.generic)) or a is None:
        return bool(a == b)
    return False


def _fixed_digest(row):
    """Read back only arrays that the real constructor has already detached."""
    state = sha256()

    def add(key, array):
        state.update(repr((key, array.dtype.str, array.shape)).encode('utf-8'))
        state.update(memoryview(array).cast('B') if array.size and array.flags.c_contiguous else array.tobytes())

    for key in _FIXED_COLUMNS:
        add(key, getattr(row, key))
    for layer in row.layers:
        for key in ('linear_rgba', 'srgb_rgba'):
            add((layer['name'], layer['domain'], key), layer[key])
    for layer in row.uv_layers:
        add(layer['name'], layer['uv'])
    return state.digest()


class Authority:
    """Own a small, graph-bound table containing only primitive certificates."""

    def __init__(self, metrics, project_token, *, limit=64, fixed_witness_byte_limit=None, animation_policy=None):
        if not isinstance(project_token, str) or not project_token or not 1 <= limit <= 512:
            raise ValueError('A project snapshot identifier and bounded capture proof table are required')
        if fixed_witness_byte_limit is None:
            fixed_witness_byte_limit = 128*1024**2 if environ.get('TOON_AUDIT_FIXED_WITNESS') == '1' else 0
        if type(fixed_witness_byte_limit) is not int or not 0 <= fixed_witness_byte_limit <= 128*1024**2:
            raise ValueError('A fixed witness budget between zero and 128 MiB is required')
        self.metrics, self.project_token, self.limit = metrics, project_token, limit
        self._animation = animation_policy
        self.cold_capture = None
        self.scope = None
        self.certificates = OrderedDict()
        self.borrow = ContextVar('toon_verified_mesh_access', default=False)
        self.lock = RLock()
        self._fixed_witness = None
        if fixed_witness_byte_limit:
            from ...capture_job.verified_access.fixed_witness import FixedWitnessStore
            self._fixed_witness = FixedWitnessStore(fixed_fields=_FIXED_COLUMNS, digest=_fixed_digest,
                                                    byte_limit=fixed_witness_byte_limit)
        for key in ('hits', 'copied', 'proofs', 'rejections', 'invalidations', 'unsupported', 'guard_seconds',
                    'rna_guard_seconds', 'fixed_witness_seconds', 'cold_proof_seconds', 'fixed_witness_store_seconds',
                    'fixed_witness_retained_bytes', 'fixed_witness_peak_bytes', 'fixed_witness_released_bytes',
                    'fixed_witness_snapshot_proofs', 'fixed_witness_digest_proofs'):
            self.metrics['capture_verified_'+key] = 0
        self.metrics['capture_verified_fixed_witness_budget_bytes'] = fixed_witness_byte_limit
        self.metrics['capture_verified_meshes'] = {}

    def _record(self, event):
        self.metrics['capture_verified_'+event] += 1

    def _time(self, label, started):
        seconds = perf_counter()-started
        self.metrics['capture_verified_'+label+'_seconds'] += seconds
        self.metrics['capture_verified_guard_seconds'] += seconds

    def _update_witness_size(self, previous):
        if self._fixed_witness is not None:
            retained = self._fixed_witness.retained_bytes
            self.metrics['capture_verified_fixed_witness_retained_bytes'] = retained
            self.metrics['capture_verified_fixed_witness_peak_bytes'] = self._fixed_witness.peak_bytes
            self.metrics['capture_verified_fixed_witness_released_bytes'] += max(0, previous-retained)

    def _discard(self, key):
        self.certificates.pop(key, None)
        if self._fixed_witness is not None:
            previous = self._fixed_witness.retained_bytes
            self._fixed_witness.discard(key)
            self._update_witness_size(previous)

    def clear(self):
        with self.lock:
            if self._animation is not None:
                self._animation.clear()
            self.certificates.clear()
            self.scope = None
            if self._fixed_witness is not None:
                previous = self._fixed_witness.retained_bytes
                self._fixed_witness.clear()
                self._update_witness_size(previous)

    def _remember(self, key, schema, digest):
        if digest is None:
            self._discard(key)
        self.certificates[key] = schema, digest
        self.certificates.move_to_end(key)
        if len(self.certificates) > self.limit:
            self._discard(next(iter(self.certificates)))

    @staticmethod
    def _identity(obj, options):
        key = _pointer(obj), _pointer(obj.data), options.get('instance_key')
        hash(key)  # The normal render entry supplies a detached tuple.
        return key

    def _guard(self, obj, graph, options, audit):
        if graph.mode != 'RENDER':
            return None, 'outside_render_graph'
        if obj.type != 'MESH':
            return None, 'source_not_mesh'
        evaluated = obj.evaluated_get(graph)
        if evaluated.type != 'MESH' or not evaluated.is_evaluated or evaluated.data is None:
            return None, 'evaluated_mesh_unavailable'
        scene = getattr(graph.scene, 'original', None) or graph.scene
        scope = self.project_token, _pointer(graph), _pointer(scene), graph.view_layer.name
        if not scope[1] or not scope[2]:
            return None, 'unidentified_render_graph'
        if scope != self.scope:
            self.clear()
            self.scope = scope
        source = obj.data
        original_schema, evaluated_schema = _author_schema(source), _author_schema(evaluated.data)
        protected = _protected_fields(obj, original_schema, evaluated_schema)
        modifiers = []
        unsafe = []
        for modifier in getattr(evaluated, 'modifiers', obj.modifiers):
            contract = _modifier_contract(modifier, protected)
            enabled = bool(modifier.show_render)
            label = f'{modifier.type}/{modifier.name}/render={int(enabled)}'
            audit['modifiers'][label] = audit['modifiers'].get(label, 0)+1
            if contract is None:
                unsafe.append(modifier.type)
            modifiers.append((modifier.name, modifier.type, enabled, contract))
        if unsafe:
            return None, 'unverified_modifiers:'+','.join(sorted(set(unsafe)))
        if not _contains_source_layers(original_schema, evaluated_schema):
            return None, 'evaluated_author_layer_missing'
        materials = tuple((slot.link, _pointer(slot.material.original if slot.material else None))
                          for slot in evaluated.material_slots)
        explicit = tuple(_pointer(material.original if material else None)
                         for material in (options.get('material_blocks') or ()))
        schema = (tuple(modifiers), original_schema, evaluated_schema, materials, explicit,
                  tuple(options.get('material_names') or ()))
        return schema, None

    def _accept_proof(self, key, schema, digest, row, borrowed, difference, record_reason):
        if self._animation is not None and self._animation.proved(key, schema, row, difference):
            self._discard(key)
        else:
            if self._fixed_witness is not None:
                began = perf_counter()
                previous = self._fixed_witness.retained_bytes
                proof_kind = self._fixed_witness.remember(key, SimpleNamespace(**borrowed))
                self._time('fixed_witness_store', began)
                self._record('fixed_witness_'+proof_kind+'_proofs')
                self._update_witness_size(previous)
            self._remember(key, schema, digest)
        self._record('proofs')
        record_reason('proof_accepted')

    def wrap(self, constructor):
        def run(row, obj, graph, **options):
            def capture(target, borrowed, *, trial=False):
                token = self.borrow.set(borrowed)
                started = perf_counter()
                try:
                    # A provisional row must not publish into the production
                    # topology cache before the authoritative copy agrees.
                    arguments = dict(options, connectivity_cache=None) if trial else options
                    constructor(target, obj, graph, **arguments)
                finally:
                    self.borrow.reset(token)
                    if audit is not None:
                        name = 'borrowed_seconds' if borrowed else 'copied_seconds'
                        audit[name] = audit.get(name, 0.)+perf_counter()-started

            def record_reason(reason):
                if audit is not None:
                    reasons = audit['outcomes']
                    reasons[reason] = reasons.get(reason, 0)+1

            def copied():
                self._record('copied')
                capture(row, False)

            with self.lock:
                began = perf_counter()
                key = None
                audit = None
                try:
                    if graph.mode == 'RENDER':
                        rows = self.metrics['capture_verified_meshes']
                        label = options.get('source_name') or obj.name
                        if label not in rows and len(rows) >= self.limit:
                            label = '<additional meshes>'
                        audit = rows.setdefault(label, dict(modifiers={}, outcomes={}))
                    key = self._identity(obj, options)
                    schema, reason = self._guard(obj, graph, options, audit)
                except (AttributeError, ReferenceError, TypeError, ValueError, RuntimeError) as error:
                    schema = None
                    reason = 'guard_error:'+type(error).__name__
                self._time('rna_guard', began)
                if schema is None:
                    if self._animation is not None and key is not None:
                        self._animation.forget(key)
                    if key is not None and key in self.certificates:
                        self._discard(key)
                        self._record('invalidations')
                    self._record('unsupported')
                    record_reason(reason)
                    return copied()
                old = self.certificates.get(key)
                if old == (schema, None):
                    self.certificates.move_to_end(key)
                    record_reason('previous_proof_failed')
                    return copied()
                if self._animation is not None and self._animation.copy_only(key, schema):
                    record_reason('animation_authoritative_copy')
                    return copied()
                cold_capture = self.cold_capture
                shadow = None
                if old is None and cold_capture is not None:
                    shadow = cold_capture.capture(row, obj, graph, options, audit)
                    if shadow is not None and not cold_capture.witness:
                        row.__dict__.update(vars(shadow))
                        self._record('copied')
                        record_reason('detached_raw_proof')
                        digest = _fixed_digest(row) if self._fixed_witness is None else True
                        self._accept_proof(key, schema, digest, row, vars(row), None, record_reason)
                        return None
                candidate = row if old is not None and old[0] == schema else object.__new__(type(row))
                if candidate is not row:
                    copied()
                try:
                    capture(candidate, True, trial=candidate is not row)
                    began = perf_counter()
                    if self._fixed_witness is None:
                        digest = _fixed_digest(candidate)
                        equivalent = old == (schema, digest)
                    else:
                        digest = True  # The store owns the immutable proof; None still means rejection.
                        equivalent = candidate is row and self._fixed_witness.matches(key, candidate)
                    self._time('fixed_witness', began)
                except (AttributeError, ReferenceError, TypeError, ValueError, RuntimeError) as error:
                    if shadow is not None:
                        cold_capture.check_witness(row, shadow, False, _same)
                    if self._animation is not None:
                        self._animation.forget(key)
                    self._remember(key, schema, None)
                    if candidate is row:
                        row.__dict__.clear()
                    self._record('rejections')
                    record_reason('borrow_error:'+type(error).__name__)
                    return copied() if candidate is row else None
                if equivalent:
                    if self._animation is not None:
                        self._animation.hit(key, schema)
                    self.certificates.move_to_end(key)
                    self._record('hits')
                    record_reason('certified_borrow')
                    return None
                difference = None
                if candidate is row and self._animation is not None:
                    difference = self._animation.difference(self._fixed_witness, key, candidate)
                if old is not None:
                    self._record('invalidations')
                    self._discard(key)
                    record_reason('schema_changed' if schema != old[0] else 'fixed_capture_columns_changed')
                if candidate is row:
                    borrowed = dict(vars(row))
                    row.__dict__.clear()
                    copied()
                else:
                    borrowed = vars(candidate)
                began = perf_counter()
                matches = _same(vars(row), borrowed)
                self._time('cold_proof', began)
                if shadow is not None:
                    cold_capture.check_witness(row, shadow, matches, _same)
                if matches:
                    self._accept_proof(key, schema, digest, row, borrowed, difference, record_reason)
                else:
                    if self._animation is not None:
                        self._animation.forget(key)
                    self._remember(key, schema, None)
                    self._record('rejections')
                    record_reason('copied_and_borrowed_columns_differ')

        return run


def source_body(body):
    """Rewrite only the acquisition and matching release in frozen Mesh."""
    line = '    mesh = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=graph)'
    release = '        evaluated.to_mesh_clear()'
    if body.count(line) != 1 or body.count(release) != 1:
        raise ValueError('Frozen Mesh acquire/release anchors changed')
    return body.replace(line, '    borrowed = _verified_mesh_borrow()\n'
                        '    mesh = evaluated.data if borrowed else '+line.removeprefix('    mesh = ')).replace(
        release, '        if not borrowed:\n    '+release)


def install(pencil, stack, metrics, project_token, *, limit=64):
    """Install on frozen Mesh, or combine Authority.wrap with existing acquire hooks."""
    geometry = pencil('geometry')
    authority = Authority(metrics, project_token, limit=limit)
    body = source_body(dedent(getsource(geometry.Mesh.__init__)))
    namespace = dict(vars(geometry), _verified_mesh_borrow=authority.borrow.get)
    exec(compile(body, '<verified RENDER Mesh capture>', 'exec'), namespace)
    stack.enter_context(patch.object(geometry.Mesh, '__init__', authority.wrap(namespace['__init__'])))
    stack.callback(authority.clear)
    return authority
