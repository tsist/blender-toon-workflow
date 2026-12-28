# SPDX-License-Identifier: GPL-3.0-or-later
"""Material slot lookup for evaluated polygon arrays."""
from dataclasses import dataclass
from os import environ

import numpy as np


def names_for_faces(palette, slots, dtype, *, immutable=False):
    if not len(slots):
        names = np.empty(0, dtype=dtype)
        return _freeze_text(names) if immutable else names
    first = int(slots[0])
    if np.all(slots == first):
        value = palette[first] if 0 <= first < len(palette) else ''
        names = np.array(value, dtype=dtype)
        return np.broadcast_to(_freeze_text(names) if immutable else names, (len(slots),))
    # Only used slot names determine the original Unicode width.
    used, inverse = np.unique(slots, return_inverse=True)
    values = [palette[i] if 0 <= i < len(palette) else '' for i in used]
    names = np.asarray(values, dtype=dtype)
    faces = names[inverse]
    return _freeze_text(faces) if immutable else faces


def _freeze_text(values):
    if values.dtype.kind != 'U':
        raise TypeError('Immutable material names require Unicode storage')
    return np.frombuffer(values.tobytes(), dtype=values.dtype).reshape(values.shape)


def uniform(values):
    return isinstance(values, np.ndarray) and values.ndim == 1 and len(values) and values.strides[0] == 0


def unicode_column(values):
    """Only the plain dtype contract certifies that every item is a string."""
    return type(values) is np.ndarray and values.ndim == 1 and values.dtype.kind == 'U'


def distinct_names(values, cache):
    """Reuse only truly immutable capture columns within one author build."""
    if cache is None or not unicode_column(values):
        return values
    owner = values
    while type(owner) is np.ndarray:
        owner = owner.base
    if not isinstance(owner, bytes):
        return values
    key = id(values)
    previous = cache.get(key)
    if previous is not None and previous[0] is values:
        return previous[1]
    names = (values[0],) if uniform(values) else frozenset(values)
    cache[key] = (values, names)
    return names



from contextvars import ContextVar as _ScopeAI
_current_ai=_ScopeAI('material_runs_ai',default=None)

def _key_ai(values):
    if (type(values) is not np.ndarray or values.ndim!=1 or values.dtype.kind!='U'
            or values.dtype.metadata or not values.dtype.isnative or not values.flags.c_contiguous
            or values.flags.writeable or not 1024<=len(values)<=262144
            or not 0<values.nbytes<=16*1024**2 or values.strides!=(values.itemsize,)):
        return None
    base=values
    while type(base) is np.ndarray:
        base=base.base
    if type(base) is not bytes or len(base)!=values.nbytes:return None
    return (id(base),len(values),values.dtype.str),base

def _borrow_ai(values):
    state=_current_ai.get()
    if state is None or _key_ai(values) is None:return None
    state[1]+=values.nbytes
    return values.view()

def _runs_ai(values):
    state=_current_ai.get()
    if state is None:return None
    captured=_key_ai(values)
    if captured is None:return None
    key,base=captured
    row=state[0].get(key)
    if row is not None and row[0] is base:
        state[3]+=1

        return row[1]
    starts=np.r_[0,np.flatnonzero(values[1:]!=values[:-1])+1]
    if len(state[0])<16 and state[4]+len(base)+starts.nbytes<=24*1024**2:
        starts.flags.writeable=False
        state[0][key]=(base,starts)
        state[2]+=1
        state[4]+=len(base)+starts.nbytes
    return starts

def membership(values, targets):
    if unicode_column(values) and type(targets) in (list, tuple) and not targets:
        return np.zeros(len(values), dtype=bool)
    if uniform(values):
        return np.full(len(values), values[0] in targets, dtype=bool)
    # Visible faces arrive predominantly in long runs of the same
    # material key. Test each run once, with NumPy's normal string
    # semantics. Never memoize a mutable phase or selector column.
    if (unicode_column(values) and len(values)>=512 and type(targets) in (list,tuple)
            and all(type(t) is str for t in targets)):
        starts=_runs_ai(values)
        if starts is None:starts=np.r_[0,np.flatnonzero(values[:-1]!=values[1:])+1]
        if len(starts)*4<len(values):
            return np.repeat(np.isin(values[starts],targets),np.diff(np.r_[starts,len(values)]))
    return np.isin(values, targets)


def _storage(values):
    while type(values.base) is np.ndarray:
        values = values.base
    return values


@dataclass(frozen=True, slots=True)
class _CapturedPhasePalette:
    names: np.ndarray
    palette: tuple[str, ...]
    ids: np.ndarray

    def matches(self, names):
        original = self.names
        if (type(names) is not np.ndarray or original.flags.writeable or names.flags.writeable
                or _storage(original).flags.writeable):
            return False
        return (names is original or
                (names.shape == original.shape and names.dtype == original.dtype and names.strides == original.strides
                 and names.ctypes.data == original.ctypes.data and _storage(names) is _storage(original)))


def captured_phase_materials(labels, slots):
    """Build the display column and its Boundary encoding from the same capture."""
    if (environ.get('TOON_AUDIT_PHASE_FACE_PALETTE') != '1' or type(labels) not in (tuple, list)
            or any(type(label) is not str for label in labels) or type(slots) is not np.ndarray
            or slots.ndim != 1 or slots.dtype != np.dtype(np.int32)):
        return names_for_faces(labels, slots, object), None
    if not len(slots):
        names, palette, ids = np.empty(0, dtype=object), (), np.empty(0, dtype=np.int32)
    else:
        # Slots below zero or beyond the captured table denote an unbound face.
        values = (*labels, '')
        sentinel = len(labels)
        safe = np.where((slots >= 0) & (slots < sentinel), slots, sentinel)
        present = np.zeros(len(values), dtype=np.bool_)
        present[safe] = True
        used = np.flatnonzero(present)
        palette = tuple(sorted({values[slot] for slot in used}))
        if len(palette) == 1:
            names = np.broadcast_to(np.array(palette[0], dtype=object), slots.shape)
            ids = np.broadcast_to(np.array(0, dtype=np.int32), slots.shape)
        else:
            codes = {name: code for code, name in enumerate(palette)}
            lookup = np.empty(len(values), dtype=np.int32)
            lookup[used] = [codes[values[slot]] for slot in used]
            ids = lookup[safe]
            names = np.asarray(palette, dtype=object)[ids]
    names.flags.writeable = False
    _storage(names).flags.writeable = False
    ids.flags.writeable = False
    _storage(ids).flags.writeable = False
    return names, _CapturedPhasePalette(names, palette, ids)


def assign_captured_materials(mesh, labels, slots):
    names, proof = captured_phase_materials(labels, slots)
    mesh.face_material_names = names
    if proof is not None:
        mesh._phase_face_palette = proof
    elif getattr(mesh, '_phase_face_palette', None) is not None:
        del mesh._phase_face_palette


def bind_phase_palette(proof, names, snapshot):
    if type(proof) is not _CapturedPhasePalette or not proof.matches(names):
        return None
    snapshot.flags.writeable = False
    return _CapturedPhasePalette(snapshot, proof.palette, proof.ids)


def phase_palette_columns(proof, names):
    if (type(proof) is _CapturedPhasePalette and proof.matches(names)
            and not proof.ids.flags.writeable and not _storage(proof.ids).flags.writeable):
        return list(proof.palette), proof.ids
    return None
