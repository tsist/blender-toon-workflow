# SPDX-License-Identifier: GPL-3.0-or-later
"""Exercise the Windows screen-smear service in a fresh Blender background process."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile

import bpy
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import toon_workflow
from toon_workflow.toon_workflow_addon import motion_service, motion_ui


def fixture(path):
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 4
    scene.cycles.use_denoising = False
    scene.render.resolution_x, scene.render.resolution_y = 320, 180
    scene.render.resolution_percentage = 100
    scene.frame_start, scene.frame_end = 1, 5
    camera = scene.camera
    camera.location = (0, 0, 8)
    camera.rotation_euler = (0, 0, 0)
    camera.data.type = 'ORTHO'
    camera.data.ortho_scale = 8
    marker = scene.objects['Cube']
    marker.scale = (0.48, 0.70, 0.16)
    material = bpy.data.materials.new('Signal')
    material.use_nodes = True
    tree = material.node_tree
    emission = tree.nodes.new('ShaderNodeEmission')
    emission.inputs['Color'].default_value = (0.95, 0.27, 0.04, 1)
    tree.links.new(emission.outputs[0], tree.nodes.get('Material Output').inputs['Surface'])
    marker.data.materials.clear()
    marker.data.materials.append(material)
    for frame, x in enumerate((-2.4, -1.3, 0.0, 1.3, 2.4), start=1):
        marker.location.x = x
        marker.keyframe_insert(data_path='location', frame=frame)
    scene.frame_set(3)
    assert bpy.ops.wm.save_as_mainfile(filepath=str(path)) == {'FINISHED'}
    return marker.name


def pixels(path):
    image = bpy.data.images.load(path, check_existing=False)
    try:
        assert tuple(image.size) == (320, 180)
        rgba = np.empty(320 * 180 * 4, dtype=np.float32)
        image.pixels.foreach_get(rgba)
        return rgba.reshape(-1, 4)
    finally:
        bpy.data.images.remove(image)


def run(folder):
    source = folder / 'shot.blend'
    marker = fixture(source)
    original = sha256(source.read_bytes()).hexdigest()

    def call(operation, **kwargs):
        return motion_service.execute(bpy.context, dict(operation=operation, **kwargs), folder)

    settings = {'roles': {marker: 'CHARACTER'}}
    geometry = call('analyze', options=settings)['summary']['geometry']
    captured = call('precompute', options=settings)
    assert captured['capture_count'] == 5
    applied = call('apply', preset='SAKUGA')
    assert applied['reused_motion'] and not applied['capture_count']
    assert applied['active_frames'] > 0
    state = call('inspect')['observed']
    assert state['active'] and state['cache']['motion']['status'] == 'OK'
    art = state['cache']['art']
    assert art['status'] == 'OK' and art['warp'] and art['warped_frames'] > 0
    frames = json.loads(Path(art['manifest']).read_bytes())['frames']
    assert not frames[0]['painted'] and not frames[-1]['painted']
    review = call('preview', compare=True, frames=[3])['preview']
    delta = np.abs(pixels(review['result'][0]) - pixels(review['source'][0]))
    changed = np.count_nonzero(delta[:, :3].max(axis=1) > 0.05)
    assert 10 < changed < len(delta) // 2, changed

    motion_ui.sync(bpy.context.scene)
    assert bpy.context.scene.toon_screen_smear.character.stretch > 0
    for op, expected in [('disable', False), ('enable', True)]:
        assert bpy.ops.toon_ink.command(operation=op) == {'FINISHED'}
        assert call('inspect')['observed']['active'] == expected
    for look in ('CEL', 'MANGA', 'NEON'):
        switched = call('apply', preset=look)
        assert switched['reused_motion'] and not switched['capture_count']
        assert switched['active_frames'] and not call('inspect')['observed']['cache']['art']['warp']
    protected = call('apply', preset='SAKUGA', options={'protect_objects': [marker]})
    assert protected['reused_motion'] and protected['active_frames'] == 0
    call('clear')
    assert not call('inspect')['observed']['active']
    assert call('analyze')['summary']['geometry'] == geometry
    assert bpy.context.scene.frame_current == 3
    assert sha256(source.read_bytes()).hexdigest() == original
    print(f'PASS: motion reuse, four looks, {changed} changed pixels, sidebar switches, protection and cleanup')


if __name__ == '__main__':
    if not bpy.app.background or bpy.data.filepath or 'Cube' not in bpy.context.scene.objects:
        raise RuntimeError('Start a fresh Blender process with --background --factory-startup')
    toon_workflow.register()
    try:
        with tempfile.TemporaryDirectory(prefix='toon-test-') as work:
            run(Path(work))
    finally:
        toon_workflow.unregister()
    assert not hasattr(bpy.types.Scene, motion_ui.PROP)
