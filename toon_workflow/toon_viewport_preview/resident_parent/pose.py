# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np

MAX_U32 = np.iinfo(np.uint32).max

def packed_u32(value):
    value = np.asarray(value)
    if value.size and (np.min(value)<0 or np.max(value)>MAX_U32):
        raise ValueError("Packed index exceeds the 32-bit topology index range")
    return np.ascontiguousarray(value,dtype=np.uint32)


def incidence(meshes, *, checkpoint=None):
    """Prepare original edge rank tables from inputs and device vertex/triangle columns."""
    vertices,triangles,triangle_precision,core = ([] for _ in range(4))
    vertices_base = triangles_base = 0
    for mesh in meshes:
        if checkpoint is not None:
            checkpoint()
        saved = np.asarray(mesh["vertices"])
        if saved.dtype not in (np.dtype(np.float32),np.dtype(np.float64)):
            raise ValueError("Only captured float32 and float64 vertex dtypes are supported")
        xyz = np.ascontiguousarray(saved,dtype=np.float64)
        tri = np.asarray(mesh["triangles"],dtype=np.int64)
        ep = np.asarray(mesh["edges"],dtype=np.int64)
        initial = int(mesh["original_edge_count"])
        if xyz.ndim!=2 or xyz.shape[1]!=3 or not np.isfinite(xyz).all():
            raise ValueError("Expected finite Nx3 world vertices")
        if (np.max(np.abs(xyz),initial=0)>1e40 or np.any((np.abs(xyz)<1e-60)&(xyz!=0))):
            raise ValueError("Extreme world coordinates require the original CPU path")
        if not 0<=initial<=len(ep):
            raise ValueError("Original edge count exceeds captured edges")
        for value,width in ((tri,3),(ep,2)):
            if (value.ndim!=2 or value.shape[1]!=width
                    or np.any(value<0) or np.any(value>=len(xyz))):
                raise ValueError("Out-of-bounds triangle or edge connectivity")
        if len(xyz)>3_037_000_499:
            raise ValueError("Vertex-pair identity exceeds int64 capacity")
        pairs = tri[:,[[0,1],[1,2],[2,0]]].reshape(-1,2)
        direction_sign = np.where(pairs[:,0]<=pairs[:,1],1,-1).astype(np.int8)
        pairs.sort(axis=1)
        raw_keys = pairs[:,0]*len(xyz)+pairs[:,1]
        keys,inverse,counts = np.unique(raw_keys,return_inverse=True,return_counts=True)
        captured_keys = np.minimum(ep[:,0],ep[:,1])*len(xyz)+np.maximum(ep[:,0],ep[:,1])
        if len(ep)>initial and len(np.unique(captured_keys[initial:]))!=len(ep)-initial:
            raise ValueError("Duplicate captured virtual edge")
        index = np.searchsorted(keys,captured_keys)
        valid = index<len(keys)
        valid[valid] &= keys[index[valid]]==captured_keys[valid]
        vertices.append(xyz)
        triangles.append(packed_u32(tri+vertices_base))
        triangle_precision.append(np.full(len(tri),saved.dtype==np.float32,dtype=np.uint8))
        topology = dict(keys=keys,inverse=inverse,counts=counts,direction_sign=direction_sign)
        core.append((slice(triangles_base,triangles_base+len(tri)),topology,(captured_keys,index,valid)))
        vertices_base += len(xyz)
        triangles_base += len(tri)
    if checkpoint is not None:
        checkpoint()
    arrays = dict(
        positions=np.concatenate(vertices) if vertices else np.empty((0,3),dtype=np.float64),
        triangles=np.concatenate(triangles) if triangles else np.empty((0,3),dtype=np.uint32),
        triangle_precision=np.concatenate(triangle_precision) if triangle_precision else np.empty(0,dtype=np.uint8),
    )
    return arrays,core


