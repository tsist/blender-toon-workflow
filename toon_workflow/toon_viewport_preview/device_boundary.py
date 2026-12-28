# SPDX-License-Identifier: GPL-3.0-or-later
"""Numerical boundary inputs from authored mesh routing, with the 50 byte contract."""

from dataclasses import dataclass
import hashlib
import math

import numpy as np


class LegacyRequired(ValueError):
    """Decline the whole batch before publishing a device result."""


@dataclass
class Selection:
    mesh: int
    group: str
    actual: str
    slot: str
    channel: str
    edge: np.ndarray
    vertex: np.ndarray
    world: np.ndarray
    xy: np.ndarray
    w: np.ndarray
    near: np.ndarray
    support: np.ndarray
    corner: np.ndarray
    kind: np.ndarray
    categories: np.ndarray
    side: np.ndarray
    virtual: np.ndarray
    source_hash: np.ndarray | None
    start: int
    welded: bool


@dataclass
class DeviceDomain:
    name: str
    rows: np.ndarray
    endpoint_codes: np.ndarray
    vertex_names: tuple
    source_rank: np.ndarray
    xy: np.ndarray
    w: np.ndarray
    chord: np.ndarray
    chord_sum: float
    max_gap_px: float
    policy: dict


def _array(chunks, name, dtype):
    return np.ascontiguousarray(np.concatenate([getattr(chunk, name) for chunk in chunks]), dtype=dtype)


def endpoint_codes(chunks, checkpoint):
    welded = chunks[0].welded
    if welded:
        # Equality of positions is the binary64 bit pattern, as in float.hex
        # for finite values. In particular -0.0 and +0.0 are different welds.
        positions = _array(chunks, 'world', '<f8').reshape(-1, 3)
        if not np.isfinite(positions).all():
            raise LegacyRequired('non-finite weld position')
        raw = positions.view('V24').ravel()
        _, positions_idx, inv = np.unique(raw, return_index=True, return_inverse=True)
        names = ['owned-world:' + ','.join(value.hex() for value in xyz)
                 for xyz in positions[positions_idx].tolist()]
    else:
        vertices = _array(chunks, 'vertex', '<i8').ravel()
        unique, inv = np.unique(vertices, return_inverse=True)
        prefix = f'mesh:{chunks[0].mesh}/vertex:'
        names = [prefix + str(vertex) for vertex in unique.tolist()]
    checkpoint()
    order = sorted(range(len(names)), key=names.__getitem__)
    rank = np.empty(len(names), dtype='<i4')
    rank[order] = np.arange(len(names), dtype='<i4')
    return rank[inv].reshape(-1, 2), tuple(names[i] for i in order)


def numeric_domain(name, chunks, control, pixel_scale, checkpoint):
    checkpoint()
    ends, names = endpoint_codes(chunks, checkpoint)
    xy = _array(chunks, 'xy', '<f8')
    w = _array(chunks, 'w', '<f8')
    geometry = np.column_stack((xy.reshape(-1, 2), w.ravel()))
    if not np.isfinite(geometry).all() or not np.all(w > 0):
        raise LegacyRequired('boundary requires finite projection with positive w')
    first = np.full(ends.size, ends.size, dtype='<i4')
    np.minimum.at(first, ends.ravel(), np.arange(ends.size, dtype='<i4'))
    # The legacy equality rule accepts either sign of zero for projected xy.
    # Keep every original row untouched for downstream binary64 consumers.
    if not np.equal(geometry, geometry[first[ends.ravel()]]).all():
        raise LegacyRequired('conflicting xy/w for the same (domain, endpoint_id)')
    # The router emits a stable physical source order. Capture-scoped hashes
    # are audit identities and cannot pick the first of coincident half-edges.
    source_rank = np.arange(len(ends), dtype='<i4')
    with np.errstate(over='ignore', invalid='ignore'):
        delta = xy[:, 1] - xy[:, 0]
    chord = np.fromiter(map(math.hypot, delta[:, 0], delta[:, 1]), dtype='<f8', count=len(delta))
    if not np.isfinite(chord).all():
        raise LegacyRequired('source chord length is outside binary64 range')
    try:
        chord_sum = math.fsum(chord)
    except OverflowError as error:
        raise LegacyRequired('total source length is outside binary64 range') from error
    rows = np.concatenate([np.arange(row.start, row.start + len(row.edge), dtype='<i4') for row in chunks])
    policy = dict(control['policy'])
    policy['min_length_px'] *= pixel_scale
    return DeviceDomain(name, rows, ends, names, source_rank, xy, w, chord, chord_sum,
                        control['max_gap_px'] * pixel_scale, policy)


def collect_domains(build, boundary, payload, meshes, pose, checkpoint, *, local_ids=False):
    capture_id = payload['capture_id']
    controls = payload['controls']['brushes']
    owned = payload.get('owned_brush_chains', {})
    domains = {}
    selections = []
    source_count = 0

    def collect(mesh, group, actual, slot, channel, ids, pairs, world, pixel, w,
                near, support, corner, kinds, categories, side, virtual):
        nonlocal source_count
        gid = group['id']
        mid = mesh['mesh_index']
        control = controls[actual]
        chain = owned.get(actual, {})
        if control['max_gap_px'] * payload['pixel_scale'] != 0 or chain.get('seam_anchor') is not None:
            raise LegacyRequired('explicit gap or seam anchor')
        welded = chain.get('weld_edges') is True
        source_domain = boundary.linker_domain_key(gid, actual, channel, mid)
        domain = ('owned-weld|' + gid + '|' + actual + '|' + channel) if welded else source_domain
        if len(domain) > boundary.LINKER_MAX_IDENTIFIER_LENGTH:
            raise LegacyRequired('domain exceeds legacy identifier length')
        source_hashes = None
        if not local_ids:
            prefix = boundary._canonical([capture_id, mid])[:-2] + b','
            suffix = b',' + boundary._canonical([gid, actual, channel])[1:]
            source_hashes = np.empty(len(ids), dtype='V32')
            for offset in range(0, len(ids), 256):
                checkpoint()
                batch = slice(offset, offset + 256)
                digest = b''.join(hashlib.sha256(prefix + str(edge).encode('ascii') + suffix).digest()
                                  for edge in ids[batch].tolist())
                source_hashes[batch] = np.frombuffer(digest, dtype='V32')
        row = Selection(mid, gid, actual, slot, channel, ids, pairs, world, pixel, w, near, support,
                        corner, kinds, categories, side, virtual, source_hashes, source_count, welded)
        source_count += len(ids)
        if source_count > boundary.LINKER_MAX_SOURCES:
            raise LegacyRequired('boundary source count exceeds legacy limit')
        known = domains.setdefault(domain, [])
        if known:
            first = known[0]
            if (first.group, first.actual, first.channel, first.welded) != (gid, actual, channel, welded):
                raise LegacyRequired('legacy domain aliases collide')
        known.append(row)
        selections.append(row)

    metadata = build(meshes=meshes, frame=payload['frame'], plan=payload['plan'], settings=payload['settings'],
          capture_id=capture_id, actual_registry=payload['actual_registry'], weld_requests=payload['weld_requests'],
          enabled_actuals={key for key, row in controls.items() if row['boundary_enabled']},
          projection_profile=('viewport_chain' if payload.get('viewport_chain_metric') else 'positive_w_unclipped'), _captured_rows=pose, _collect_device=collect)
    weld_requests = metadata['weld']['requests']
    request_groups = [request['group_id'] for request in weld_requests]
    if any(request['requested'] for request in weld_requests) or len(request_groups) != len(set(request_groups)):
        raise LegacyRequired('explicit native weld request')
    if not selections:
        return [], [], metadata
    if local_ids:
        # Check the complete identity before assigning compact row ordinals.
        # Capture is common; the author ID includes actual and excludes slot.
        buckets = {}
        for batch in selections:
            buckets.setdefault((batch.mesh, batch.group, batch.actual, batch.channel), []).append(batch.edge)
        for parts in buckets.values():
            checkpoint()
            edges = parts[0] if len(parts) == 1 else np.concatenate(parts)
            if (edges[1:] <= edges[:-1]).any() and len(np.unique(edges)) != len(edges):
                raise LegacyRequired('repeated boundary source identity')
    elif len(np.unique(_array(selections, 'source_hash', 'V32'))) != source_count:
        raise LegacyRequired('legacy source identifiers are not unique')
    packed = [numeric_domain(name, rows, controls[rows[0].actual], payload['pixel_scale'], checkpoint)
              for name, rows in domains.items()]
    return selections, packed, metadata


def packed_walk(native, walk, domain, checkpoint):
    n = len(domain.rows)
    ends = domain.endpoint_codes.ravel()
    count_vertices = len(domain.vertex_names)
    steps = np.empty(n, dtype='<i4')
    offsets = np.empty(n + 1, dtype='<i4')
    terminals = np.empty(2 * n, dtype='<i4')
    degrees = np.empty(count_vertices, dtype='<i4')
    failure = None

    @native._CHECKPOINT
    def check_native():
        nonlocal failure
        try:
            checkpoint()
        except BaseException as error:
            failure = error
            return 1
        return 0

    count = walk(ends, domain.source_rank, n, count_vertices, steps, offsets, terminals, degrees, check_native)
    if failure is not None:
        raise failure
    checkpoint()
    if not 0 < count <= n:
        raise LegacyRequired('native walk declined')
    offsets = offsets[:count + 1]
    terminals = terminals[:2 * count]
    if (offsets[0] != 0 or offsets[-1] != n or not (offsets[:-1] < offsets[1:]).all()
            or steps.min() < 0 or steps.max() >= ends.size
            or terminals.min() < 0 or terminals.max() >= count_vertices
            or degrees.min() < 1 or degrees.sum(dtype=np.int64) != ends.size):
        raise LegacyRequired('native walk returned invalid arrays')
    return steps, offsets, terminals, degrees
