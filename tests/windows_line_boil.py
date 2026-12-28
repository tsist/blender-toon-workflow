# SPDX-License-Identifier: GPL-3.0-or-later
"""Exercise source and clock contracts inside the real Blender Python runtime."""
import sys
from types import SimpleNamespace as NS
from pathlib import Path
import numpy as np, bpy
sys.dont_write_bytecode=True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import toon_workflow
from toon_workflow.toon_viewport_preview import boil_strokes as ink
from toon_workflow.toon_workflow_addon import line_boil as lb
from toon_workflow.toon_viewport_preview._object_core import analytic_visibility as vis
toon_workflow.register()
scene=bpy.context.scene
assert ink.snapshot(scene) is None
lb.execute(scene,{'operation':'update','patch':dict(enabled=True)})
cfg=ink.snapshot(scene)
lb.execute(scene, {'operation':'update', 'patch':{'amount':0.}})
assert ink.snapshot(scene) == {'amount':0.}
lb.execute(scene, {'operation':'update', 'patch':{'amount':1.}})
assert [lb.drawing_at(k,3,0,1,[(5,10)], [15]) for k in (4,5,10,11,14,15,17)] == [1,1,1,2,3,0,0]

def bands(names):
    s=NS(toon_viewport_preview=NS(groups=[NS(label=x,name=str(i)) for i,x in enumerate(names)]))
    return [r['scale'] for r in lb.group_regions(s)]
assert bands(['头发与脸部混合','Dress accessories and face','领口','02_Skin_FaceBody / 脸与躯干','眼影','头发','未识别'])==[None,None,1.,.35,0.,1.,None]
assert [lb.drawing_at(i,3,0,1,[(3,8)]) for i in (1,3,4,8,9,11,12)]==[0,0,0,0,1,1,2]
for period in [3,4,5]:
    assert all(lb.drawing_at(k,3,period,1,[])==lb.drawing_at(k+period*3,3,period,1,[]) for k in range(-20,40))
def mesh(name,smear=False):
    m=NS(name=name,vertices=np.array([[-.33,0.,0.],[0.,0.,0.],[.33,0.,0.]],float),edges=np.array([[0,1],[1,2]]),
         material_names=['ink'],face_material=np.array([0]),counts=np.ones(2,dtype=int),faces0=np.zeros(2,dtype=int),faces1=np.zeros(2,dtype=int),
         loop_vertex=np.array([0,1,2]),layers=[],selector_meta={'smear_source':'QA_MESH','smear_slots':{'ink':'baseink'}} if smear else {},
         triangle_polygons=np.array([0]),triangles=np.array([[0,1,2]]),face_offset=1)
    return m
m=mesh('QA_MESH')
def make(m,ix=False):
    w=m.vertices[m.edges]
    v=w.copy();v[:,:,:2]=w[:,:,:2]*540+540
    return dict(world=w.copy(), projected=v, group_id='__BASIC__',visibility='VISIBLE',
                widths=np.ones((2,2),np.float32)*3,alphas=np.ones((2,2),np.float32),
                supports=np.ones((2,2),np.float32), source_mesh_indices=np.full(2,-1 if ix else 0),
                source_indices=np.arange(2),source_kinds=np.full(2,5 if ix else 1),category_bits=np.full(2,4 if ix else 1))
def draw(m,ix=False,**kwargs):
    layer=make(m,ix)
    result,report=ink.apply(NS(meshes=[m]),[layer],dict(cfg,**kwargs),1080,1080,np.eye(4))
    result=result[0]
    return result['projected'][:,:,:2]-result['boil_source'],result['widths'],report
def maximum(m,**kwargs):
    return float(np.max(np.abs(draw(m,**kwargs)[0])))
a,b,r=draw(m)
assert len(a)>2 and np.array_equal(a[1:,0],a[:-1,1]) and np.max(abs(a))>0
assert np.array_equal(draw(m,drawing=123)[0],draw(m,drawing=123)[0])
assert np.max(abs(draw(m,amplitude=0)[0]))==0 and np.max(abs(draw(m,pressure=0)[1]-3))==0
assert maximum(m,objects={'QA_MESH':0})==0 and maximum(m,materials={'ink':0})==0 and maximum(m,mask='unavailable')==0
assert maximum(m,objects={'QA_MESH':0},materials={'ink':1})>0
for domain in ['POINT','CORNER']:
    m.layers=[dict(name='line',domain=domain,linear_rgba=np.array([[0,0,1,1],[0,0,1,1],[1,0,1,1]],float))]
    assert maximum(m,mask='line',mask_channel='G')==0 and maximum(m,mask='line',mask_channel='B')>0
    c,d,_=draw(m,mask='line')
    assert np.max(abs(c[0]))==0 and np.max(abs(c[-1]))>0
shadow=mesh('QA_SHADOW',True)
assert maximum(shadow,objects={'QA_MESH':0})==0 and maximum(shadow,materials={'baseink':0})==0
assert np.allclose(draw(shadow)[0],.35*a,atol=1e-6)
assert np.allclose(draw(m,ix=True)[0],.35*draw(m,ix=True,reduced_intersection=1.)[0],atol=1e-6)
assert maximum(m,ix=True,materials={'ink':0})==0
xy=np.array([[[0.,0.],[0.,2.]],[[.001,0.],[.001,2.]]])
values=np.ones((2,2,3)); gain=np.array([[1.,1.],[0.,0.]])
delta,_=ink._join(xy,values,gain,np.ones((2,2))*3,.8,.1,np.arange(4).reshape(2,2))
assert np.allclose(delta[:,0,0],[.8,0.])
# The live classifier may defer strict depth rounding. A camera must replay it.
with vis.live_projection():
    live_flags=np.zeros(1,bool)
    vis._clip_positive(np.array([1.]),np.array([-1.e-21]),np.zeros(1),np.ones(1),strict=True,unresolved=live_flags)
    assert not live_flags.any()
from toon_workflow.toon_viewport_preview import fixed_camera_playback as fixed, selector_bindings
from unittest.mock import patch
job=NS(source=scene,screen=None,area=None,space=None,mutating=False,state='READY',sampled_author=[('same',)])
with patch.object(fixed, '_session', job), patch.object(fixed, '_line_options', return_value=('same',)):
    fixed.line_changed(scene)
    assert job.state=='READY'
    job.mutating=True
    fixed.line_changed(scene, force=True)
    assert job.state=='READY'
    job.mutating=False
    fixed.line_changed(scene, force=True)
    assert job.state=='INVALID'
meta=selector_bindings.checked_meta(dict(objects=[],collections=[],materials=np.array(['baseink','other']),
    smear_source='QA_MESH',smear_slots={'ink':'baseink'}),2)
faces=np.array(['ink','other'])
for fn in (selector_bindings.face_membership,selector_bindings.route_membership):
    group=dict(object_ids=[],material_names=['baseink'])
    whole, mask=fn('QA_SHADOW',faces,group,meta)
    assert not whole and mask.tolist()==[True,False]
    group.update(object_ids=['QA_MESH'])
    assert fn('QA_SHADOW',faces,group,meta)[0]
flags=np.zeros(1,bool)
vis._clip_positive(np.array([1.]),np.array([-1.e-21]),np.zeros(1),np.ones(1),unresolved=flags)
assert flags.all()
try: vis._clip_positive(np.array([1.]),np.array([-1.e-21]),np.zeros(1),np.ones(1))
except vis.UnresolvedVisibility: pass
else: raise AssertionError('must not silently round a collapsed interval')
print('PASS: classification, holds, cycles, deterministic field, resampling, object and material, POINT and CORNER, smear, clipping, crossings')
toon_workflow.unregister()
toon_workflow.register()
toon_workflow.unregister()
