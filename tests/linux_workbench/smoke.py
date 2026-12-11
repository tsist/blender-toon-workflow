# SPDX-License-Identifier: GPL-3.0-or-later
"""Use the public Linux launcher on a synthetic .blend; no rendering."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

REPO=Path(__file__).resolve().parents[2]
LAUNCH=REPO/'linux_staging/launch_workbench.py'
TEMPLATE='5c1b8a42-9c83-4e84-a217-9c1d310a5312'
SYNTHETIC="""
import bpy,sys
from pathlib import Path
root=Path(sys.argv[sys.argv.index('--')+1])
a=bpy.data.objects['Cube']; a.name='FixedProbeSurface'
a.data.materials.clear(); a.data.materials.append(bpy.data.materials.new('KeepOriginal'))
b=bpy.data.objects.new('Untouched',a.data.copy())
b.location.x=3.0;bpy.context.collection.objects.link(b)
b.data.materials.clear();b.data.materials.append(bpy.data.materials.new('KeepNeighbor'))
bpy.context.scene.render.engine='BLENDER_EEVEE'
bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(root/'seed.blend'))
texture=bpy.data.images.new('external-reference',32,32)
texture.source='FILE';texture.filepath=str(root/'never-consume.png')
a.active_material.use_nodes=True
n=a.active_material.node_tree.nodes.new('ShaderNodeTexImage'); n.image=texture
bpy.ops.wm.save_as_mainfile(filepath=str(root/'external.blend'))
texture.filepath=''
bpy.data.images.remove(texture)
a.name='Hair_block';b.name='Cloth_block'
a.active_material.name='Front_Hair';b.active_material.name='Cloth_Shirt'
a.location=(-1.25,0,0);b.location=(1.25,0,0)
a.scale=(.55,.65,.25);b.scale=(.55,.65,.25)
scene=bpy.context.scene;cam=scene.camera
cam.location=(0,0,7);cam.rotation_euler=(0,0,0)
cam.data.type='ORTHO';cam.data.ortho_scale=5
scene.render.resolution_x=320;scene.render.resolution_y=240;scene.render.resolution_percentage=100
bpy.ops.wm.save_as_mainfile(filepath=str(root/'outline-seed.blend'))
a.location.x+=.25
bpy.ops.wm.save_as_mainfile(filepath=str(root/'outline-moved.blend'))
"""


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(blender,stage,out):
    out.mkdir(mode=0o700)
    profile=out/'profile'
    profile.mkdir()
    setup=out/'setup.py';setup.write_text(SYNTHETIC,encoding='utf-8')
    with (out/'setup.log').open('wb') as log:
        subprocess.run([str(blender/'blender'),'-b','-noaudio','--factory-startup','--disable-autoexec',
                       '--offline-mode','--python-exit-code','11','--python',str(setup),'--',str(out)],
                       env={**os.environ,'BLENDER_USER_RESOURCES':str(profile)},stdout=log,stderr=subprocess.STDOUT,check=True,timeout=30)
    seed=out/'seed.blend'; ext=out/'external.blend'; before=sha(seed); exterior=sha(ext)
    common=[sys.executable,'-B',str(LAUNCH)]
    def call(action, job, more=(), fail=None, stage_override=None):
        result=subprocess.run([*common,action,'--blender',str(blender),'--stage',str(stage_override or stage),
                               '--output',str(out/job),*more],capture_output=True,text=True,timeout=75)
        (out/(job+'.stdout')).write_text(result.stdout,encoding='utf-8')
        (out/(job+'.stderr')).write_text(result.stderr,encoding='utf-8')
        if fail:
            assert result.returncode!=0 and fail in (result.stdout+result.stderr), result
            return
        assert result.returncode==0,result
        r=json.loads(result.stdout)
        assert r['status']=='passed' and r['rendered'] is False
        return r
    ready=call('check','check')
    assert ready['readonly_payload'] and ready['native_chain']
    def selects(file,fingerprint):
        return ['--source',str(file),'--sha256',fingerprint,'--object','FixedProbeSurface','--slot','0']
    editing=call('apply','author',[*selects(seed,before),'--template',TEMPLATE])
    saved=out/'author/candidate.blend'
    assert editing['candidate_sha256']==sha(saved)
    seen=call('inspect','cold',selects(saved,editing['candidate_sha256']))
    assert seen['payload_sha256']==ready['payload_sha256']==editing['payload_sha256']
    assert seen['target']=='FixedProbeSurface' and seen['owner']==editing['owner'] and seen['settings']==editing['settings']
    assert all(abs(seen['settings'][k]-v)<2e-7 for k,v in {'threshold_low':.18,'threshold_high':.52,'reflection_strength':.18}.items())
    call('apply','bad-sha',[*selects(seed,'0'*64),'--template',TEMPLATE],fail='SHA-256 differs')
    assert not (out/'bad-sha').exists()
    call('inspect','external-rejected',selects(ext,exterior),fail='Blender workbench failed')
    assert 'self-contained Blender sources' in (out/'external-rejected/blender.stderr').read_text()
    call('check','check',fail='File exists')
    bad=out/'bad.zip';bad.write_bytes(stage.read_bytes()+b'negative control')
    call('check','bad-stage',fail='SHA-256 differs',stage_override=bad)
    assert not (out/'bad-stage').exists() and sha(seed)==before and sha(ext)==exterior and sha(saved)==editing['candidate_sha256']
    def contours(p):
        rows=[[],[]]; current=[]
        for line in p.read_text(encoding='ascii').splitlines():
            vals=line.split()
            if len(vals)==3 and vals[-1] in ('moveto','lineto'):
                current.append((float(vals[0]),float(vals[1])))
            elif line.strip()=='closepath' and current:
                rows[int(sum(a[0] for a in current)/len(current)>160)].append(current)
                current=[]
        assert all(rows) and sum(map(len,rows))==29
        return rows
    vecs={}
    for stem in ('outline-seed','outline-moved'):
        source=out/(stem+'.blend');fingerprint=sha(source)
        authored=call('outline-apply',stem+'-author',['--source',str(source),'--sha256',fingerprint])
        assert authored['outline_groups']==2 and sha(source)==fingerprint
        cand=out/(stem+'-author')/'candidate.blend'
        seen_outline=call('vector-export',stem+'-cold',['--source',str(cand),'--sha256',authored['candidate_sha256']])
        eps=out/(stem+'-cold')/'outline.eps'
        assert sha(eps)==seen_outline['vector_sha256'] and sha(cand)==authored['candidate_sha256']
        vecs[stem]=contours(eps)
    prior,moved=vecs['outline-seed'],vecs['outline-moved']
    assert prior[1]==moved[1]
    assert len(prior[0])==len(moved[0]) and len(prior[0])>0
    min_x=lambda paths:min(x for path in paths for x,y in path)
    assert abs(min_x(moved[0])-min_x(prior[0])-16.0)<.15
    print(json.dumps({'status':'passed','checked_cases':11,'sample_source_unchanged':True,
                      'vectors_verified_after_cold_open':True,'non_target_outline_identical':True,
                      'candidate_sha256':editing['candidate_sha256'],'receipt':seen},ensure_ascii=True))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--blender',type=Path,required=True)
    p.add_argument('--stage',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    run(a.blender.resolve(strict=True),a.stage.resolve(strict=True),a.output.absolute())
