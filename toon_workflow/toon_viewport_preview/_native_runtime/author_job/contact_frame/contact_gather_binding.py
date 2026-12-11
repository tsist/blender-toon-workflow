# SPDX-License-Identifier: GPL-3.0-or-later
"""Borrow selected columns from an already owned native contact frame."""

import ctypes as ct
from dataclasses import dataclass

import numpy as np


PHASE, PAINT = 1, 2


class ContactGather(ct.Structure):
    _fields_ = [(name, ct.c_void_p) for name in ("indices", "sides", "xy", "w", "weights", "overshoot", "valid")]
    _fields_ += [("rows", ct.c_int64), ("fields", ct.c_uint32)]


class GatherError(ValueError):
    def __init__(self, status):
        super().__init__(f"Native contact gather status {status}")
        self.status = status


@dataclass(frozen=True, slots=True)
class Columns:
    valid: np.ndarray
    xy: np.ndarray | None
    w: np.ndarray | None
    weights: np.ndarray | None
    overshoot: np.ndarray | None


def address(value):
    return None if value is None else value.ctypes.data


def _contiguous(value, shape, dtype):
    return (type(value) is np.ndarray and value.shape == shape and value.dtype == dtype
            and value.flags.c_contiguous and value.flags.aligned)


class ContactGatherer:
    def __init__(self, dll):
        self.call = dll.toon_contact_frame_gather
        self.call.argtypes = [ct.c_void_p, ct.POINTER(ContactGather), ct.c_void_p]
        self.call.restype = ct.c_int

    def gather(self, owner, indices, *, phase=False, sides=None, token=None):
        if type(indices) is not np.ndarray or indices.ndim != 1 or not _contiguous(indices, indices.shape, np.int64):
            raise ValueError("Contact indices must be a contiguous int64 vector")
        n = len(indices)
        paint = sides is not None
        if paint and not _contiguous(sides, (n,), np.int8):
            raise ValueError("Contact sides must be a contiguous int8 vector")
        if not phase and not paint:
            raise ValueError("A contact gather requires projection or support output")
        xy = np.empty((n, 2, 2), np.float64) if phase else None
        w = np.empty((n, 2), np.float64) if phase else None
        weights = np.empty((n, 2, 3), np.float64) if paint else None
        overshoot = np.empty(n, np.float64) if paint else None
        valid = np.empty(n, np.uint8)
        descriptor = ContactGather(*(address(value) for value in (indices, sides, xy, w, weights, overshoot, valid)),
                                   n, PHASE * phase + PAINT * paint)
        status = self.call(owner, ct.byref(descriptor), token)
        if status != 0:
            raise GatherError(status)
        return Columns(valid, xy, w, weights, overshoot)
