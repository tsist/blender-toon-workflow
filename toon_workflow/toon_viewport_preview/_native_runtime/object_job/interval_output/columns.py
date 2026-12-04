# SPDX-License-Identifier: GPL-3.0-or-later
"""Mesh-local CSR Object coverage, with lazy compatibility reads."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np


_CHANNEL=('VISIBLE','HIDDEN')
_KIND=('outline','object')


@dataclass(frozen=True, slots=True)
class CoverageCSR:
    edges: np.ndarray
    starts: np.ndarray
    spans: np.ndarray

    def select(self,edge_ids,required):
        ranks=np.searchsorted(self.edges,edge_ids)
        positions=np.minimum(ranks,max(0,len(self.edges)-1))
        present=((ranks<len(self.edges)) & (self.edges[positions]==edge_ids) & required
                 if len(self.edges) else np.zeros(len(edge_ids),bool))
        begins=np.zeros(len(edge_ids),np.int64)
        counts=np.zeros(len(edge_ids),np.int64)
        begins[present]=self.starts[positions[present]]
        counts[present]=self.starts[positions[present]+1]-begins[present]
        prefix=np.r_[0,np.cumsum(counts)]
        touch=int(prefix[-1])
        if not touch:
            return prefix,np.empty((0,2),np.float64)
        gather=np.repeat(begins,counts)+np.arange(touch)-np.repeat(prefix[:-1],counts)
        return prefix,self.spans[gather]

    def row(self,edge):
        position=int(np.searchsorted(self.edges,edge))
        if position>=len(self.edges) or self.edges[position]!=edge:
            return ()
        a,b=self.starts[position:position+2]
        return self.spans[a:b]


def _pack(edges,spans,unite):
    if not len(edges):
        return CoverageCSR(np.empty(0,np.int64),np.zeros(1,np.int64),np.empty((0,2),np.float64))
    order=np.lexsort((spans[:,1],spans[:,0],edges))
    edges,spans=edges[order],spans[order]
    hits=(edges[1:]==edges[:-1])&(spans[1:,0]<=spans[:-1,1])
    if hits.any():
        # Disjoint ranges already have the old union ordering. Scalar precise
        # union is needed only for the few touching/overlapping edge groups.
        overlap=np.unique(edges[1:][hits])
        affected=np.isin(edges,overlap)
        bunches=[(edges[~affected],spans[~affected])]
        for edge in overlap:
            selected=spans[edges==edge]
            merged=unite(selected.tolist(),max_pieces=100_000)
            bunches.append((np.full(len(merged),edge,np.int64),np.asarray(merged,np.float64).reshape(-1,2)))
        edges=np.concatenate([block[0] for block in bunches]); spans=np.concatenate([block[1] for block in bunches])
        order=np.argsort(edges,kind='stable')
        edges,spans=edges[order],spans[order]
    unique,starts=np.unique(edges,return_index=True)
    result=CoverageCSR(unique,np.r_[starts,len(edges)],spans)
    for array in (result.edges,result.starts,result.spans):
        array.flags.writeable=False
    return result


class IntervalTable(Mapping):
    """Four immutable coverage columns per mesh, in legacy first-hit key order."""
    def __init__(self,mesh_count,keys,channels,spans,unite,*,packer=None):
        if packer is not None:
            self._ordered,self._meshes=packer(mesh_count,keys,channels,spans)
            self._unite=unite
            return
        if (keys.shape!=(len(spans),2) or channels.shape!=(len(spans),) or spans.shape!=(len(spans),2)
                or np.any((channels<0)|(channels>=4)) or np.any((keys[:,0]<0)|(keys[:,0]>=mesh_count))
                or np.any(keys[:,1]<0) or not np.isfinite(spans).all()
                or np.any((spans[:,0]<0)|(spans[:,1]>1)|(spans[:,0]>spans[:,1]))):
            raise ValueError('Invalid detached Object coverage columns')
        positive=spans[:,0]<spans[:,1]
        keys,channels,spans=keys[positive],channels[positive],spans[positive]
        _,first=np.unique(keys,axis=0,return_index=True)
        self._ordered=keys[np.sort(first)]
        self._ordered.flags.writeable=False
        self._unite=unite
        self._meshes=[]
        for mesh in range(mesh_count):
            selected=keys[:,0]==mesh
            edge,kind,ends=keys[selected,1],channels[selected],spans[selected]
            columns=[]
            for category in range(4):
                rows=kind==category
                columns.append(_pack(edge[rows],ends[rows],unite))
            self._meshes.append(tuple(columns))
        self._meshes=tuple(self._meshes)

    def __len__(self):
        return len(self._ordered)

    def __iter__(self):
        return (tuple(row) for row in self._ordered.tolist())

    def __getitem__(self,key):
        if not isinstance(key,tuple) or len(key)!=2 or not all(isinstance(v,(int,np.integer)) for v in key):
            raise KeyError(key)
        mesh,edge=key
        if not 0<=mesh<len(self._meshes) or edge<0:
            raise KeyError(key)
        rows=tuple(group.row(edge) for group in self._meshes[mesh])
        if not any(len(row) for row in rows):
            raise KeyError(key)
        return {channel:{kind:list(map(tuple,rows[2*i+j].tolist())) if len(rows[2*i+j]) else []
                         for j,kind in enumerate(_KIND)} for i,channel in enumerate(_CHANNEL)}

    def columns(self,mesh,channel,kind):
        return self._meshes[mesh][2*_CHANNEL.index(channel)+_KIND.index(kind)]


def mesh_edges(meshes):
    results=[]
    for mesh in meshes:
        edges=np.asarray(mesh['edges'])
        count=mesh['original_edge_count']
        pairs=np.sort(edges[count:],axis=1)
        n=len(mesh['vertices'])
        keys=pairs[:,0].astype(np.int64)*n+pairs[:,1]
        order=np.argsort(keys,kind='stable')
        keys=keys[order]
        if np.any(keys[:-1]==keys[1:]):
            raise ValueError('Duplicate captured virtual edge')
        results.append((edges,keys,order+count,n))
    return results


def resolve_edges(frame_rows,blocks,meshes,domain_indices):
    keys=np.empty((len(frame_rows),2),np.int64)
    flipped=np.zeros(len(frame_rows),bool)
    for b,block in enumerate(blocks):
        indices=np.flatnonzero(frame_rows['block']==b)
        source=frame_rows['source'][indices]
        mesh=domain_indices[block.object_id]
        captured,virtual_keys,virtual_ids,n=meshes[mesh]
        pairs=block.pairs[source]
        edge_ids=block.original[source].copy()
        missing=edge_ids<0
        if missing.any():
            selected=np.sort(pairs[missing],axis=1)
            lookup=selected[:,0]*n+selected[:,1]
            ranks=np.searchsorted(virtual_keys,lookup)
            if np.any(ranks>=len(virtual_keys)) or not np.array_equal(virtual_keys[ranks],lookup):
                raise ValueError('Object virtual source has no captured edge')
            edge_ids[missing]=virtual_ids[ranks]
        orientation=captured[edge_ids]
        forward=(orientation==pairs).all(axis=1)
        reverse=(orientation[:,::-1]==pairs).all(axis=1)
        if not np.all(forward|reverse):
            raise ValueError('Object source vertex orientation differs')
        keys[indices,0]=mesh
        keys[indices,1]=edge_ids
        flipped[indices]=~forward
    return keys,flipped
