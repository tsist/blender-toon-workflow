# SPDX-License-Identifier: GPL-3.0-or-later
"""Deterministic UV witnesses for the UV-invariant Subsurf case on Blender 5.3.

The converter merges nearby UV corners but parallel face updates may supply
different values to the same slot. Unify only in a temporary database.
No originals, evaluated meshes or actual pixels are altered.
"""
import hashlib

import numpy as np

_SUB=('levels','quality','uv_smooth','subdivision_type','boundary_smooth',
      'use_creases','use_limit_surface','use_custom_normals')
_MASK=('mode','vertex_group','invert_vertex_group','threshold','use_smooth')
_SHELL=('use_rim','use_rim_only','use_flip_normals','thickness','offset')
_EPS=np.finfo(np.float32).eps


def _array(rows,field,width=1,kind='<i4'):
    flat=np.empty(len(rows)*width,kind)
    if flat.size:
        rows.foreach_get(field,flat)
    return flat if width==1 else flat.reshape(-1,width)


def _passes_geometry(tree,names):
    # Accept only a direct unanimated chain of unrelated named attribute stores.
    if not tree or tree.animation_data:
        return False
    out=[n for n in tree.nodes if n.type=='GROUP_OUTPUT' and n.is_active_output]
    if len(out)!=1:
        return False
    node=out[0]
    seen=set()
    while node.type!='GROUP_INPUT':
        if node in seen or node.mute:
            return False
        seen.add(node)
        socket=next((s for s in node.inputs if s.type=='GEOMETRY'),None)
        if not socket or len(socket.links)!=1:
            return False
        node=socket.links[0].from_node
        if node.type=='GROUP_INPUT':
            break
        if node.bl_idname!='GeometryNodeStoreNamedAttribute' or node.data_type=='FLOAT2':
            return False
        field=node.inputs.get('Name')
        if not field or field.is_linked or not field.default_value or field.default_value in names:
            return False
    return True


def _spec(ob,names):
    stack=[]
    for m in ob.modifiers:
        if not m.show_viewport and not m.show_render:
            continue
        if m.show_viewport!=m.show_render:
            return None
        if m.type=='ARMATURE':
            continue
        if m.type=='NODES' and _passes_geometry(m.node_group,names):
            continue
        if not stack and m.type=='SUBSURF' and m.levels and not m.use_adaptive_subdivision:
            props=_SUB
        elif (len(stack)==1 and m.type=='MASK' and m.mode=='VERTEX_GROUP' and
              not m.use_smooth and m.vertex_group and ob.vertex_groups.get(m.vertex_group)):
            props=_MASK
        elif (stack and stack[-1][0] in ('SUBSURF','MASK') and m.type=='SOLIDIFY'
              and m.solidify_mode=='EXTRUDE'):
            props=_SHELL
        else:
            return None
        stack.append((m.type,tuple((k,getattr(m,k)) for k in props)))
    return tuple(stack) or None


def _winding(uv,sizes):
    start=np.cumsum(sizes)-sizes
    prev=np.arange(len(uv))-1
    prev[start]+=sizes
    cross=(uv[prev,0]-uv[:,0])*(uv[prev,1]+uv[:,1])
    signed=np.zeros(len(sizes),np.float32)
    np.add.at(signed,np.repeat(np.arange(len(sizes)),sizes),cross)
    return np.repeat(signed<0,sizes)


def _representative(uv,verts,sizes):
    if not np.isfinite(uv).all() or not len(verts):
        return None
    winding=_winding(uv,sizes)
    keys=verts.astype(np.int64)*2+winding
    order=np.argsort(keys,kind='stable')
    cuts=np.flatnonzero(np.diff(keys[order]))+1
    target=uv.copy()
    touched=False
    for group in np.split(order,cuts):
        if len(group)<2:
            continue
        left=group.tolist()
        while len(left)>1:
            anchor=left.pop()
            remain=[]
            for idx in left:
                d0=abs(uv[idx,0]-uv[anchor,0])
                d1=abs(uv[idx,1]-uv[anchor,1])
                if d0>=np.float32(1e-4) or d1>=np.float32(1e-4):
                    remain.append(idx)
                elif d0 or d1:
                    if max(d0,d1)>4*_EPS:
                        return None
                    target[idx]=uv[anchor]
                    touched=True
            left=remain
    if touched and np.array_equal(winding,_winding(target,sizes)):
        return target
    return None


def _topology(me):
    h=hashlib.sha256()
    h.update(_array(me.loops,'vertex_index'))
    h.update(_array(me.polygons,'loop_total'))
    return h.digest()


def reference(ob):
    import bpy
    src=ob.data
    if (not src.uv_layers or src.is_editmode or src.animation_data or
            not any(m.type=='SUBSURF' for m in ob.modifiers)):
        return None
    names=frozenset(src.attributes.keys())|{'position','crease_edge','crease_vert','sharp_edge','uv_seam'}
    spec=_spec(ob,names)
    if not spec:
        return None
    verts=_array(src.loops,'vertex_index')
    sizes=_array(src.polygons,'loop_total')
    changes={}
    for layer in src.uv_layers:
        a=_representative(_array(layer.uv,'vector',2,'<f4'),verts,sizes)
        if a is not None:
            changes[layer.name]=a
    if not changes:
        return None
    with bpy.data.temp_data() as temp:
        # Keep all new IDs in a different database. No links to the working file.
        scene=temp.scenes.new('UV')
        layer=scene.view_layers[0]
        mesh=temp.meshes.new('UV')
        edges=_array(src.edges,'vertices',2)
        mesh.from_pydata(_array(src.vertices,'co',3,'<f4').tolist(),edges.tolist(),
                         [v.tolist() for v in np.split(verts,np.cumsum(sizes)[:-1])])
        if (not np.array_equal(_array(mesh.loops,'vertex_index'),verts) or
                not np.array_equal(_array(mesh.edges,'vertices',2),edges)):
            return None
        for name in ('crease_edge','crease_vert'):
            attribute=src.attributes.get(name)
            if attribute and attribute.data_type=='FLOAT':
                attr=mesh.attributes.new(name,'FLOAT',attribute.domain)
                attr.data.foreach_set('value',_array(attribute.data,'value',1,'<f4'))
        for name,data in changes.items():
            field=mesh.uv_layers.new(name=name,do_init=False)
            field.uv.foreach_set('vector',data.ravel())
        mesh.update()
        obj=temp.objects.new('UV',mesh)
        scene.collection.objects.link(obj)
        for kind,props in spec:
            if kind=='MASK':
                name=dict(props)['vertex_group']
                index=ob.vertex_groups[name].index
                group=obj.vertex_groups.new(name=name)
                weights={}
                for vertex in src.vertices:
                    for link in vertex.groups:
                        if link.group==index:
                            weights.setdefault(link.weight,[]).append(vertex.index)
                            break
                for value,indices in weights.items():
                    group.add(indices,value,'REPLACE')
            modifier=obj.modifiers.new(kind,kind)
            for key,value in props:
                setattr(modifier,key,value)
        layer.update()
        sample=obj.evaluated_get(layer.depsgraph).data
        fixed={k:_array(sample.uv_layers[k].uv,'vector',2,'<f4').ravel() for k in changes}
        return spec,names,_topology(sample),fixed


def match(evaluated,ref):
    if ref:
        spec,names,topology,values=ref
        if _spec(evaluated,names)==spec and _topology(evaluated.data)==topology:
            return values
    return {}


def stable(actual,canonical):
    # The upstream source is hashed bit-for-bit. Other UV layers, colors,
    # geometry and metadata retain the original byte stream.
    if canonical is not None and actual.shape==canonical.shape:
        if np.array_equal(actual,canonical) or np.all(np.abs(actual-canonical)<=4*_EPS):
            return canonical
    return actual
