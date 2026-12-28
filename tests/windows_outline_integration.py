# SPDX-License-Identifier: GPL-3.0-or-later
"""Check camera redraws, motion layers and rigged geometry in a new Blender process."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import tempfile
import time
import bpy
import numpy as np

root = Path(__file__).resolve().parents[1]
assert bpy.app.background and not bpy.data.filepath and __debug__
workspace = tempfile.TemporaryDirectory(prefix='toon-outline-')
output = Path(workspace.name)
sys.path.insert(0, str(root))
import toon_workflow
assert Path(toon_workflow.__file__).resolve().parent == root/'toon_workflow'
toon_workflow.register()
from toon_workflow.toon_viewport_preview import addon, output_scope, sequence_output
from toon_workflow.toon_workflow_addon import line_boil, motion_service, smear_workflow

ctx = bpy.context
ctx.preferences.filepaths.save_version = 0
ctx.preferences.filepaths.use_auto_save_temporary_files = False
s = ctx.scene
s.frame_start, s.frame_end = 1, 5
s.render.resolution_x, s.render.resolution_y = 320, 240
s.render.resolution_percentage, s.render.fps = 100, 24
s.render.engine = 'CYCLES'
s.cycles.samples = 2
s.cycles.use_denoising = False
s.cycles.max_bounces = 1
s.render.filepath = str(output/'frame')
cam = s.camera
cam.location = (0, 0, 8)
cam.rotation_euler = (0, 0, 0)
cam.data.type = 'ORTHO'
cam.data.ortho_scale = 8
cube = s.objects['Cube']
cube.rotation_euler = (0.22, 0.31, 0.13)
cube.scale = (0.69, 0.78, 0.61)
mat = bpy.data.materials.new('Moving orange')
mat.diffuse_color = (1, 0.37, 0.02, 1)
if mat.node_tree is None:
    mat.use_nodes = True
mat.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value = mat.diffuse_color
cube.data.materials.clear()
cube.data.materials.append(mat)
s.frame_set(1)
s.toon_viewport_preview.style_mode = 'BASIC'
ctx.view_layer.update()

def png(path):
    im = bpy.data.images.load(str(path), check_existing=False)
    try:
        assert tuple(im.size) == (320, 240)
        data = np.empty(320*240*4, dtype=np.float32)
        im.pixels.foreach_get(data)
        assert np.isfinite(data).all()
        return data.reshape(240,320,4)
    finally:
        bpy.data.images.remove(im)

def redraw():
    frame_ids = [1,2,4]
    try:
        line_boil.execute(s, dict(operation='update', patch=dict(enabled=True, amplitude=5.,
                          amount=1., pressure=.3, basic_scale=1., cadence=3, start_frame=1)))
        with output_scope.scoped(s, ctx.view_layer.name):
            job = addon.request_sequence_output(str(output/'ink.png'), ctx, frames=frame_ids)
        deadline = time.monotonic() + 180
        done = None
        while done is None and time.monotonic() < deadline:
            done = next((row for row in sequence_output.poll() if row['id']==job['id']), None)
            if done is None:
                time.sleep(.04)
        if done is None:
            sequence_output.cancel_all()
            raise TimeoutError(job['work_directory'])
        assert done['status'] == 'COMPLETE', done.get('failure') or done.get('message')
        proto = sequence_output.protocol
        stats = []
        for i, frame in enumerate(frame_ids):
            raw = proto.read_json(Path(job['work_directory'])/proto.marker_name(i))
            result = proto.checked_frame_marker(raw, token=job['id'], index=i, frame=frame)
            stats.append(result['line_boil'])
        drawings = [row['drawing'] for row in stats]
        assert drawings == [0,0,1], stats
        alpha = [png(path)[...,3] for path in job['paths']]
        coverage = [int((a>.01).sum()) for a in alpha]
        assert all(0 < n < 320*240 for n in coverage), coverage
        assert np.array_equal(alpha[0],alpha[1])
        diff = int(np.count_nonzero(alpha[0] != alpha[2]))
        assert diff > 0
        return dict(frames=frame_ids, drawings=drawings, covered_pixels=coverage, changed_pixels=diff)
    finally:
        line_boil.execute(s, dict(operation='reset'))

def animate(target):
    for frame in range(1,6):
        target.location.x = frame-3.
        target.keyframe_insert(data_path='location', frame=frame)
    s.frame_set(3)
    ctx.view_layer.update()

def motion():
    import OpenEXR
    animate(cube)
    def call(operation, **kw):
        return motion_service.execute(ctx, dict(operation=operation, **kw), destination=output)
    opts = dict(start=1, end=5, roles={cube.name:'OBJECT'}, only=[cube.name])
    pre = call('precompute', options=opts)
    assert pre['capture_count'] == 5
    layers = {}
    counts = {}
    for preset in ('MANGA','NEON'):
        report = call('apply', preset=preset)
        assert report['reused_motion'] and report['capture_count'] == 0 and not report['reused_art']
        assert report['active_frames'] > 0, report
        path, art = motion_service.locate(motion_service.read_state(s), output, 'art')
        pixels = []
        for item in art['frames']:
            with OpenEXR.File(str(path.parent/item['file']), separate_channels=True) as source:
                channels = source.parts[0].channels
                pixels.append(np.stack([channels[ch].pixels for ch in 'RGBA'],axis=-1))
        layer = layers[preset] = np.stack(pixels)
        assert layer.shape == (7,240,320,4) and np.isfinite(layer).all()
        counts[preset] = int((layer[...,3] > .01).sum())
        assert counts[preset] and not layer[[0,-1],...,3].any(), counts
    assert not np.array_equal(layers['MANGA'], layers['NEON'])
    repeat = call('apply', preset='NEON')
    assert repeat['reused_motion'] and repeat['reused_art'] and repeat['capture_count'] == 0
    call('disable')
    assert not motion_service.read_state(s)['enabled']
    call('enable')
    assert motion_service.read_state(s)['enabled']
    call('clear')
    assert 'art' not in motion_service.read_state(s)
    return dict(captured=5, painted_pixels=counts, motion_reuse=True, art_reuse=True, toggled=True)

def geometry():
    cube.animation_data_clear()
    cube.location = (0,0,0)
    bpy.ops.object.armature_add(location=(0,0,0))
    rig = ctx.active_object
    bone = rig.pose.bones[0]
    cube.vertex_groups.new(name=bone.name).add(list(range(len(cube.data.vertices))),1.,'REPLACE')
    cube.modifiers.new('Test skin','ARMATURE').object = rig
    animate(bone)
    def call(operation, **kw):
        return smear_workflow.execute(ctx,dict(operation=operation,shot_id='Probe',**kw))
    call('configure', config=dict(armature=rig.name,bone=bone.name,meshes=[cube.name],
                                  camera=cam.name,start=1,end=5))
    baked = call('override', frame=4, mode='ADD', settings=dict(strength=1., poses=2, spacing=1))['bake']
    assert baked['count'] and baked['frames']==[4], baked
    meshes = [s.objects[name] for name in baked['objects']]
    assert all(len(obj.data.polygons) for obj in meshes)
    for frame in [3,4,5]:
        s.frame_set(frame)
        assert all(obj.hide_render == (frame!=4) for obj in meshes), frame
    call('clear')
    assert all(name not in s.objects for name in baked['objects'])
    return dict(objects=baked['count'], visible_frames=[4], cleared=True)

try:
    for test in (redraw, motion, geometry):
        print(test.__name__, test(), flush=True)
finally:
    try:
        toon_workflow.unregister()
    finally:
        workspace.cleanup()
print('PASS: sequence redraw, motion layers, cache reuse, geometry smears')
