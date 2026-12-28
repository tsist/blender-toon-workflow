# SPDX-License-Identifier: GPL-3.0-or-later
"""Isolated Blender worker. All files written here belong to one private job."""
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def _native_action_range(app, scene, node_groups, frames, extension, element_config):
    if (tuple(app.version) != (5, 3, 0) or app.build_hash != b'02f0899d78e3'
            or extension != '.png' or element_config is not None or frames is None or len(frames) < 2):
        return False
    render = scene.render
    if (frames[0] < 1 or frames[0] != scene.frame_start or frames[-1] != scene.frame_end
            or scene.frame_step != 1 or scene.use_preview_range
            or any(b != a + 1 for a, b in zip(frames, frames[1:]))
            or render.frame_map_old != render.frame_map_new or render.use_border or render.use_multiview
            or scene.animation_data is not None or scene.rigidbody_world is not None
            or any(marker.camera is not None for marker in scene.timeline_markers)):
        return False
    stateful_modifiers = {'CLOTH', 'SOFT_BODY', 'FLUID', 'DYNAMIC_PAINT', 'PARTICLE_SYSTEM', 'MESH_SEQUENCE_CACHE'}
    if any(modifier.type in stateful_modifiers for obj in scene.objects for modifier in obj.modifiers):
        return False
    stateful_nodes = {'GeometryNodeSimulationInput', 'GeometryNodeSimulationOutput', 'GeometryNodeBake'}
    if any(node.bl_idname in stateful_nodes for group in node_groups if group.bl_idname == 'GeometryNodeTree'
           for node in group.nodes):
        return False
    return any(obj.animation_data is not None and obj.animation_data.action is not None
               and obj.animation_data.action_slot is not None for obj in scene.objects)


def main(request_path):
    import bpy
    import numpy as np
    sys.dont_write_bytecode=True
    request_path=Path(request_path).resolve()
    work=request_path.parent
    request=json.loads(request_path.read_text(encoding='utf8'))
    snapshot=work/'scene.blend'
    root=Path(request['package_root']).resolve()
    report={};last_progress=0.
    callback_count=0
    progress_diagnostics=dict(advisory=True,write_errors=0,last_error=None)
    sequence_index=None;sequence_frame=None
    destination=work

    def write(name,value):
        tmp=work/(name+'.tmp')
        tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
        os.replace(tmp,work/name)

    def progress(stage,**extra):
        nonlocal last_progress
        now=time.perf_counter()
        if now-last_progress>=.2 or stage in {'LOADING','CAPTURING','COMPLETE','FAILED','FRAME_COMPLETE'}:
            value=dict(stage=stage,**extra)
            if sequence_index is not None:
                value.update(sequence_id=request['sequence_id'],index=sequence_index,frame=sequence_frame,total=len(sequence_frames))
            try:write('progress.json',value)
            except OSError as error:
                # Progress is advisory. A host/file-sharing failure here must
                # not fail a complete render or weaken pixel/marker commits.
                progress_diagnostics['write_errors']+=1
                progress_diagnostics['last_error']=str(error)[-1000:]
            last_progress=now

    if digest(snapshot)!=request['snapshot_sha256']:
        raise ValueError('Scene snapshot changed before the worker opened it')
    for name,expected in request['package_files'].items():
        path=root/name
        if not path.resolve().is_relative_to(root) or digest(path)!=expected:
            raise ValueError('Worker package changed: '+name)
    sys.path.insert(0, str(root.parent.parent))
    package = importlib.import_module('toon_workflow.toon_viewport_preview')
    if Path(package.__file__).resolve().parent != root:
        raise ValueError('Line worker imported the wrong candidate bundle')
    from toon_workflow.toon_viewport_preview import _candidate_runtime
    from toon_workflow.toon_workflow_addon import line_boil
    from toon_workflow.toon_viewport_preview import boil_strokes
    package.register()
    try:
        line_boil.register()
        progress('LOADING')
        bpy.ops.wm.open_mainfile(filepath=str(snapshot),use_scripts=False)
        scene=bpy.data.scenes[request['scene']]
        layer=scene.view_layers[request['view_layer']]
        from toon_workflow.toon_viewport_preview import addon,camera,render_geometry
        from toon_workflow.toon_viewport_preview.drawing import Renderer
        from toon_workflow.toon_viewport_preview.geometry import project_segments
        from toon_workflow.toon_viewport_preview.strokes import build_layers_steps
        from toon_workflow.toon_viewport_preview.output import save_image_new
        from toon_workflow.toon_viewport_preview import render_elements
        sequence_frames=None
        if 'sequence_frames' in request or 'sequence_id' in request:
            from toon_workflow.toon_viewport_preview import sequence_protocol
            sequence_frames=sequence_protocol.frames(request['sequence_frames'])
            sequence_protocol.sequence_id(request['sequence_id'])
            (work/'frames').mkdir(exist_ok=False)
        extension=request['extension']
        if extension not in {'.png','.exr'}:raise ValueError('Unsupported line image format')
        element_config=request.get('element_config');element_buffers={}
        if element_config is not None:
            if extension!='.exr' or render_elements.config_sha(element_config)!=request['element_config_sha256']:
                raise ValueError('Invalid frozen element request')
        connectivity_cache = None
        if sequence_frames is not None and len(sequence_frames) > 1:
            from toon_workflow.toon_viewport_preview._mesh_topology import ConnectivityCache
            connectivity_cache = ConnectivityCache.for_render_sequence()
        markers = []
        native_schedule = False
        native_cancelled = False
        native_error = None

        def start_frame(index, target):
            nonlocal callback_count, sequence_index, sequence_frame, destination
            callback_count = 0
            sequence_index, sequence_frame = index, target
            destination = work / 'frames' / format(index, '06d')
            destination.mkdir(exist_ok=False)
            report.clear()
            element_buffers.clear()
            progress('FRAME_START')

        def complete_frame():
            marker = work / sequence_protocol.marker_name(sequence_index)
            value = dict(schema=sequence_protocol.FRAME_SCHEMA, ok=True, sequence_id=request['sequence_id'],
                         index=sequence_index, frame=sequence_frame, result=report['result'],
                         progress_diagnostics=dict(progress_diagnostics))
            sequence_protocol.atomic_json(marker, value, create_only=True)
            markers.append(dict(index=sequence_index, frame=sequence_frame, marker_sha256=digest(marker)))
            progress('FRAME_COMPLETE', completed=sequence_index + 1)
            element_buffers.clear()
            report.clear()

        class TOON_ISOLATED_RENDER(bpy.types.RenderEngine):
            bl_idname='TOON_ISOLATED_RENDER'
            bl_label='Isolated Toon Line Worker'
            bl_use_preview=False
            bl_use_postprocess=False
            bl_use_gpu_context=True

            def render(self,depsgraph):
                nonlocal callback_count, native_cancelled
                renderer=None
                try:
                    with _candidate_runtime.render_job(frame_plan=True):
                        if depsgraph.mode!='RENDER':raise ValueError('Expected RENDER depsgraph')
                        if depsgraph.view_layer.name!=layer.name:
                            raise ValueError('Render callback evaluated a different requested view layer')
                        if native_schedule:
                            if report.get('ok') is False:
                                return
                            if self.test_break():
                                native_cancelled = True
                                raise RuntimeError('Native Line sequence was cancelled')
                            index = len(markers)
                            if index >= len(sequence_frames):
                                raise ValueError('Unexpected extra native Line frame')
                            actual = depsgraph.scene_eval
                            if actual.frame_current != sequence_frames[index] or actual.frame_subframe != 0.0:
                                raise ValueError('RENDER depsgraph did not evaluate the requested native Action frame')
                            start_frame(index, sequence_frames[index])
                        callback_count+=1
                        if callback_count!=1:raise ValueError('Repeated requested view-layer render callback')
                        progress('CAPTURING')
                        from toon_workflow.toon_viewport_preview._native_runtime.capture_job.authority_validation.one_shot import camera_capture
                        geometry=camera_capture(render_geometry.capture, depsgraph, connectivity_cache)
                        frame=camera.capture_render(depsgraph.scene_eval,depsgraph,camera=self.camera_override)
                        if sequence_frames is not None and (frame['metadata']['frame'] != sequence_frame
                                or frame['metadata']['frame_subframe'] != 0.0):
                            raise ValueError('RENDER camera witness does not match the requested integer frame')
                        settings=scene.toon_viewport_preview
                        redraw=boil_strokes.snapshot(scene, depsgraph.scene_eval)
                        plan=addon.effective_preset(scene,evaluated_scene=depsgraph.scene_eval) if settings.style_mode=='PRESET' else None
                        map_amounts=addon._map_amounts(scene,plan,evaluated_scene=depsgraph.scene_eval) if plan is not None else {}
                        dash_patterns=addon._dash_patterns(scene,plan) if plan is not None else {}
                        style=None;layers=None;w,h=frame['width'],frame['height']
                        admission=None
                        if element_config is not None:
                            admission=render_elements.admit(w,h,len(element_config['elements']),request['memory_budget_bytes'],
                                depth=any(e['type']=='DEPTH' for e in element_config['elements']))
                        if plan is not None:
                            chain_inputs=addon._chain_inputs(scene,plan)
                            if (# The isolated Line worker already owns a native request ticket.
                                    # Keep strict camera projection. Only detached geometry enters
                                    # the background classifier. No viewport state is reused.
                                    os.environ.get('TOON_AUDIT_PUBLIC_FRAME_OWNER', '1') == '1'
                                    and chain_inputs is not None and geometry.evaluation == 'RENDER'):
                                from toon_workflow.toon_viewport_preview import public_frame_job

                                def check_cancelled():
                                    nonlocal native_cancelled
                                    if self.test_break():
                                        native_cancelled = True
                                        raise RuntimeError('Isolated Line frame was cancelled')

                                next_cancel_check = 0.

                                def frame_progress(stage, **extra):
                                    nonlocal next_cancel_check
                                    now = time.perf_counter()
                                    if now >= next_cancel_check:
                                        check_cancelled()
                                        next_cancel_check = now + .025
                                    progress(stage, **extra)

                                layers, style = public_frame_job.build_layers(
                                    geometry, plan, frame, settings, chain_inputs, map_amounts, dash_patterns,
                                    addon.dash_controls, element_config is not None or redraw is not None, frame_progress)
                                check_cancelled()
                            else:
                                chain_phase=None
                                if chain_inputs is not None:
                                    from toon_workflow.toon_viewport_preview import chain_snapshot,chain_compute
                                    bindings,controls=chain_inputs
                                    if (settings.intersection_enabled
                                            and any(row['intersection_enabled'] for row in controls['brushes'].values())):
                                        from toon_workflow.toon_viewport_preview.intersection_strokes import _plan as intersection_plan
                                        if intersection_plan(plan) is not None and not hasattr(geometry,'intersection_sources'):
                                            from toon_workflow.toon_viewport_preview.intersection_sources import capture_steps
                                            intersection_capture=capture_steps(geometry.meshes)
                                            try:
                                                while True:
                                                    try:value=next(intersection_capture)
                                                    except StopIteration as done:
                                                        geometry.intersection_sources=done.value
                                                        break
                                                    progress('INTERSECTION_CAPTURE',detail=value)
                                            finally:
                                                intersection_capture.close()
                                    snapshot_steps=chain_snapshot.snapshot_steps(geometry,plan,frame['view'],frame['mvp'],
                                        frame['perspective'],w,h,1,settings,bindings,controls,share_geometry=True)
                                    while True:
                                        try:detail=next(snapshot_steps);progress('CHAIN_SNAPSHOT',detail=detail)
                                        except StopIteration as done:chain_payload=done.value;break
                                    if addon.dash_controls.needs_metric(dash_patterns):chain_payload['include_dash_metric']=True
                                    chain_phase=chain_compute.compute_snapshot(chain_payload,lambda:progress('CHAIN_PHASE'))
                                    del chain_payload
                                steps=build_layers_steps(geometry,plan,frame['view'],frame['mvp'],frame['perspective'],w,h,1,settings,
                                                        include_provenance=element_config is not None or redraw is not None,chain_phase=chain_phase,
                                                         map_amounts=map_amounts,dash_patterns=dash_patterns)
                                while True:
                                    try:value=next(steps);progress('STYLING',detail=value)
                                    except StopIteration as done:layers,style=done.value;break
                                del chain_phase
                            projected=np.empty((0,2,3),np.float32);supports=np.empty((0,2),np.float32);world=None
                        else:
                            segments,supports=geometry.segment_records(frame['view'],frame['perspective'],settings)
                            projected,indices,u=project_segments(segments,frame['mvp'],w,h,with_parameters=True)
                            world=segments[indices,0,None,:]+u[:,:,None]*(segments[indices,1]-segments[indices,0])[:,None,:]
                            supports=supports[indices]
                            if element_config is not None or redraw is not None:layers=render_elements.basic_layers(geometry,frame,settings)
                        if redraw is not None:
                            layers=boil_strokes.preview_layers(layers,plan,dash_patterns)
                        layers, boil_report = boil_strokes.apply(geometry,layers,redraw,w,h,frame['mvp'])
                        renderer=(boil_strokes.preview_renderer(Renderer) if redraw is not None else Renderer)()
                        combined=render_elements.combined_layers(layers) if element_config is not None else layers
                        for value in renderer.render_steps(geometry,frame['mvp'],projected,settings,w,h,1,supports,world=world,layers=combined):
                            progress('DRAWING',detail=value)
                        pixels=np.asarray(renderer.color.read(),np.float32).reshape(h,w,4)
                        raw_line=camera.extract_pixels(frame,pixels)
                        from toon_workflow.toon_viewport_preview import output_scope
                        pixels=output_scope.render_background(scene,layer.name,raw_line)
                        if element_config is None:
                            result=save_image_new(destination/('pixels'+extension),pixels,pixel_aspect=frame['metadata']['pixel_aspect'], _camera=True)
                        else:
                            # extract_pixels and the optional background produce owned
                            # CPU arrays. The element writer only reads this frame.
                            element_buffers['Combined']=pixels
                            for index,element in enumerate(element_config['elements']):
                                progress('ELEMENT',element_id=element['id'],index=index+1,total=len(element_config['elements']))
                                selected=render_elements.select_layers(layers,element,share_full_layers=True)
                                from toon_workflow.toon_viewport_preview import depth_output
                                if render_elements.matches_combined_color(element,selected,combined):
                                    value=raw_line
                                    progress('ELEMENT_DRAWING',element_id=element['id'],detail=dict(reused_combined_color=True))
                                else:
                                    for value in renderer.render_steps(geometry,frame['mvp'],projected,settings,w,h,1,supports,world=world,layers=selected,
                                                                       depth=depth_output.parameters(element,frame)):
                                        progress('ELEMENT_DRAWING',element_id=element['id'],detail=value)
                                    value=camera.extract_pixels(frame,np.asarray(renderer.color.read(),np.float32).reshape(h,w,4))
                                element_buffers[element['pass_name']]=render_elements.with_background(value,element['background']).copy()
                            result=dict(element_admission=admission,
                                element_config_sha256=request['element_config_sha256'],
                                element_passes=[dict(id=e['id'],pass_name=e['pass_name'],label=e['label']) for e in element_config['elements']],
                                classification_profile=(render_elements.PROFILE if plan else render_elements.BASIC_PROFILE),
                                native_category_equivalent=False,depth_implemented=any(e['type']=='DEPTH' for e in element_config['elements']))
                            if result['depth_implemented']:
                                result.update(depth_profile=depth_output.PROFILE,native_depth_equivalent=False,
                                    depth_background='canonical premultiplied line-over-straight-linear-author-background',
                                    depth_precision='FLOAT32_GPU_RGBA')
                        result.update(frame['metadata'],contract=('camera_render_depsgraph_elements_exr.v1' if element_config is not None else
                                      'camera_render_depsgraph_line_'+extension[1:]+'.v1'),mode='RENDER',
                            scene=scene.name,view_layer=layer.name,triangles=geometry.triangle_count,source_names=geometry.names,
                            geometry_report=geometry.capture_report,style_report=style,snapshot_sha256=request['snapshot_sha256'],
                            parameter_animation=addon.parameter_animation.receipt(scene,evaluated_scene=depsgraph.scene_eval),
                            source_engine=request['source_engine'],evaluation_engine=self.bl_idname,
                            settings_time='SUBMISSION_SNAPSHOT',source_text_executed=False,
                            evaluated_view_layer=depsgraph.view_layer.name,source_layer_enabled_flags=layer_flags_before,
                            render_callback_count=callback_count)
                        if boil_report is not None:
                            result['line_boil'] = boil_report
                        report.update(ok=True,result=result)
                        # Only a tiny private Render Result is needed. The line PNG is
                        # already resolved above; no compositor or beauty pass is run.
                        tiny=self.begin_result(0,0,min(w,4),min(h,4))
                        tiny.layers[0].passes['Combined'].rect=np.zeros((min(w,4)*min(h,4),4),np.float32)
                        self.end_result(tiny)
                        if native_schedule:
                            if self.test_break():
                                native_cancelled = True
                                raise RuntimeError('Native Line sequence was cancelled during frame rendering')
                            complete_frame()
                except Exception:
                    report.update(ok=False,error=traceback.format_exc())
                finally:
                    renderer=None

        bpy.utils.register_class(TOON_ISOLATED_RENDER)
        old_engine=scene.render.engine
        layer_flags_before={candidate.name:bool(candidate.use) for candidate in scene.view_layers}

        def prepare_render():
            scene.render.engine=TOON_ISOLATED_RENDER.bl_idname
            # These are private-copy render-pipeline controls, not geometry flags.
            scene.render.use_compositing=False
            scene.render.use_sequencer=False
            # Blender can call a custom engine for every enabled layer even with
            # the operator's layer name. This private snapshot explicitly owns
            # exactly the requested layer for both single images and sequences.
            for candidate in scene.view_layers:candidate.use=(candidate==layer)

        def run_native_schedule():
            render = scene.render
            settings = render.image_settings
            # Blender writes an animation carrier. Real PNGs are written by the
            # callback and published through the existing per-frame protocol.
            with tempfile.TemporaryDirectory(prefix='native-carrier-', dir=work) as carrier:
                render.filepath = str(Path(carrier) / 'carrier-')
                render.use_file_extension = True
                render.use_overwrite = False
                render.use_placeholder = False
                settings.media_type = 'IMAGE'
                settings.file_format = 'PNG'
                settings.color_mode = 'RGBA'
                settings.color_depth = '8'
                settings.compression = 15
                return bpy.ops.render.render(animation=True, scene=scene.name)

        try:
            prepare_render()
            native_schedule = _native_action_range(bpy.app, scene, bpy.data.node_groups, sequence_frames, extension, element_config)
            native_complete = False
            if native_schedule:
                status = None
                try:
                    status = run_native_schedule()
                    if status != {'FINISHED'} or len(markers) != len(sequence_frames) or report.get('ok') is False:
                        native_error = report.get('error', 'Native RENDER did not finish the exact requested range')
                    else:
                        native_complete = True
                except Exception:
                    native_error = traceback.format_exc()
                finally:
                    native_schedule = False
                if not native_complete:
                    # The parent may have already published a marker. Only an
                    # attempt with no committed frames can return to cold stills.
                    if (native_cancelled or status == {'CANCELLED'} or markers
                            or (work / sequence_protocol.marker_name(0)).exists()):
                        raise RuntimeError(native_error)
                    abandoned = work / 'frames' / '000000'
                    if abandoned.exists():
                        abandoned.rename(work / 'native-uncommitted-first-frame')
                    connectivity_cache.clear()
                    if digest(snapshot) != request['snapshot_sha256']:
                        raise ValueError('Scene snapshot changed before the isolated fallback')
                    if bpy.ops.wm.open_mainfile(filepath=str(snapshot),use_scripts=False) != {'FINISHED'}:
                        raise RuntimeError('Cannot cold-reopen the snapshot after native RENDER failed')
                    scene = bpy.data.scenes[request['scene']]
                    layer = scene.view_layers[request['view_layer']]
                    prepare_render()
            # Single files, elements, irregular ranges and a private native
            # failure keep the existing still RENDER callback.
            remaining = () if native_complete else (sequence_frames or (None,))
            for index,target_frame in enumerate(remaining):
                callback_count=0
                if sequence_frames is not None:
                    start_frame(index, target_frame)
                    scene.frame_set(target_frame,subframe=0.0)
                result=bpy.ops.render.render(write_still=False,scene=scene.name,layer=layer.name)
                if result!={'FINISHED'} or not report.get('ok'):
                    raise RuntimeError(report.get('error','Render callback did not complete'))
                if element_config is not None:
                    from toon_workflow.toon_viewport_preview.multilayer_output import save_multilayer_new
                    progress('PACKING_ELEMENTS')
                    packed=save_multilayer_new(destination/'pixels.exr',element_buffers,pixel_aspect=report['result']['pixel_aspect'])
                    packed.pop('contract',None)
                    packed['output_view_layer']=packed.pop('view_layer')
                    report['result'].update(packed)
                    render_elements.validate_file(destination/'pixels.exr',element_config,
                        report['result']['output_extent'][0],report['result']['output_extent'][1],report['result']['pixel_aspect'])
                if sequence_frames is not None:
                    complete_frame()
                else:
                    progress('COMPLETE')
                    report['progress_diagnostics']=dict(progress_diagnostics)
                    write('result.json',report)
            if sequence_frames is not None:
                progress('COMPLETE')
                sequence_protocol.atomic_json(work/'result.json',dict(schema=sequence_protocol.RESULT_SCHEMA,
                    ok=True,sequence_id=request['sequence_id'],frames=sequence_frames,markers=markers,
                    scheduler=dict(mode='NATIVE_ACTION' if native_complete else 'ISOLATED_STILLS',
                                   native_fallback=None if native_error is None else native_error[-2000:]),
                    progress_diagnostics=dict(progress_diagnostics)),create_only=True)
        finally:
            if connectivity_cache is not None:
                connectivity_cache.clear()
            scene.render.engine=old_engine
            bpy.utils.unregister_class(TOON_ISOLATED_RENDER)
    finally:
        line_boil.unregister()
        package.unregister()


if __name__=='__main__':
    request=Path(sys.argv[sys.argv.index('--')+1])
    try:main(request)
    except Exception:
        (request.parent/'error.txt').write_text(traceback.format_exc(),encoding='utf8')
        raise
