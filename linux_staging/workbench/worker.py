# SPDX-License-Identifier: GPL-3.0-or-later
"""Private Blender-side entry for launch_workbench's protected snapshot."""
import ctypes as C
import hashlib
import importlib
import json
import os
import shutil
import uuid
from pathlib import Path

import bpy


def require(condition,message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    with Path(path).open('rb') as guarded:
        return hashlib.file_digest(guarded,'sha256').hexdigest()


def setup(request):
    require(bpy.app.background and bpy.app.build_hash==b'02f0899d78e3','Mismatched Blender host')
    repo=bpy.context.preferences.extensions.repos.get('User Default')
    root=Path(repo.directory)/'toon_workflow'
    require(root==Path('/home/toon/blender/extensions/user_default/toon_workflow'),'Unexpected extension scope')
    require(sha(root/'bundle.json')==request['payload_sha256'],'Mounted bundle does not match request')
    module='bl_ext.'+repo.module+'.toon_workflow'
    require(bpy.ops.preferences.addon_enable(module=module)=={'FINISHED'} and module in bpy.context.preferences.addons,
            'Toon registration failed')
    pkg=importlib.import_module(module)
    domain=importlib.import_module(module+'.toon_workflow_addon')
    candidate=importlib.import_module(module+'.toon_viewport_preview._candidate_runtime')
    require(Path(pkg.__file__).resolve().parent==root and domain.__version__==request['edition'] and domain._active and domain._owned,
            'Incomplete or mismatched Toon registration')
    native=candidate._owner._active.runtime.dll
    require(native._name==str(root/'toon_viewport_preview/_native_runtime/bin/libtoon_outline_core.so')
            and native._name in Path('/proc/self/maps').read_text(),'Unexpected loaded Toon core')
    abi=native.native_chain_abi
    abi.argtypes=[];abi.restype=C.c_uint32
    require(abi()==1,'Toon native chain ABI mismatch')
    return module,domain,candidate,native,root


def verify_chain(native):
    i=C.c_int32
    ptr=C.POINTER(i)
    cb=C.CFUNCTYPE(C.c_int)
    call=native.walk_boundary
    call.argtypes=[ptr,ptr,i,i,ptr,ptr,ptr,ptr,cb]
    call.restype=i
    ends,rank=(i*4)(0,1,1,2),(i*2)(0,1)
    steps,offs,terms,degs=(i*2)(),(i*3)(),(i*4)(),(i*3)()
    result=call(ends,rank,2,3,steps,offs,terms,degs,cb(lambda:0))
    require((result,steps[:],offs[:2],terms[:2],degs[:])==(1,[0,2],[0,2],[0,2],[1,2,1]),'Toon CPU chain result differs')
    require(call(ends,rank,2,3,steps,offs,terms,degs,cb(lambda:1))==-1,'Toon CPU chain cancellation differs')


def input_source(r):
    source=Path('/input/source.blend')
    require(sha(source)==r['source_sha256'],'Source snapshot digest differs')
    require(bpy.ops.wm.open_mainfile(filepath=str(source),load_ui=False,use_scripts=False)=={'FINISHED'},
            'Source snapshot could not be opened')
    brushes=Path(bpy.utils.system_resource('DATAFILES'))/'assets/brushes/essentials_brushes-gp_draw.blend'
    if r['operation'] == 'inspect-author':
        # The default scene records a stock brush as material append provenance.
        # A path relative to the original .blend resolves differently in /input.
        allowed = {str(brushes), r['stock_brush'],
                   '//' + os.path.relpath(r['stock_brush'], Path(r['source_file']).parent)}
        raw = set(bpy.utils.blend_paths(absolute=False, packed=False, local=False))
        provenance = {mat.library_weak_reference.filepath for mat in bpy.data.materials
                      if mat.library_weak_reference}
        required = []
        bpy.data.file_path_foreach(lambda owner, path, meta: required.append(path) if path else None,
                                   flags={'SKIP_PACKED', 'SKIP_WEAK_REFERENCES'})
        require(not bpy.data.libraries and not required and raw <= allowed & provenance,
                'Only self-contained author sources and stock brush provenance are supported')
    else:
        actual=bpy.utils.blend_paths(absolute=True,packed=False,local=False)
        require(not bpy.data.libraries and not any(Path(path)!=brushes for path in actual),
                'Only trusted, self-contained Blender sources are supported')
    return source


def input_object(r):
    source=input_source(r)
    item=bpy.context.view_layer.objects.get(r['object'])
    require(item is not None and item.type=='MESH' and item.mode=='OBJECT'
            and 0<=r['slot']<len(item.material_slots),
            'Expected a named local editable mesh and existing slot in Object Mode')
    bpy.context.view_layer.objects.active=item
    item.active_material_index=r['slot']
    return source,item


def commit_file(staged,filename):
    output=Path('/work')/filename
    expected=sha(staged)
    transport=output.parent/('.toon-candidate-'+uuid.uuid4().hex)
    try:
        with staged.open('rb') as src, transport.open('xb') as dst:
            shutil.copyfileobj(src,dst)
            dst.flush();os.fsync(dst.fileno())
        require(sha(transport)==expected,'Candidate copy digest changed')
        os.link(transport,output,follow_symlinks=False)
    finally:
        transport.unlink(missing_ok=True)
    return expected


def save_candidate():
    staged=Path('/tmp/toon-candidate.blend')
    bpy.context.preferences.filepaths.save_version=0
    require(bpy.ops.wm.save_as_mainfile(filepath=str(staged),check_existing=False)=={'FINISHED'},
            'Could not save the private candidate')
    return commit_file(staged,'candidate.blend')


def outline_work(module,r,out):
    source=input_source(r)
    scene=bpy.context.scene
    lib=importlib.import_module(module+'.toon_workflow_addon.preset_library_53')
    if r['operation']=='outline-apply':
        ui_reg=importlib.import_module(module+'.toon_workflow_addon.preset_library_ui')
        ui=getattr(scene,ui_reg.PROP)
        ui.outline_preset='mygo_mu_1080p_fast_batch'
        ui.distance_mode='FAST_RELATIVE'
        ui.ink_mode='EXPLICIT_PALETTE'
        require(bpy.ops.toon53.outline_preset_detect()=={'FINISHED'},'Could not detect outline source')
        require(bpy.ops.toon53.outline_preset_apply()=={'FINISHED'},'Could not apply the shipped outline preset')
        require(bpy.ops.toon53.outline_preset_inspect()=={'FINISHED'},'Outline preset inspection failed')
    verified=lib.inspect_outline_preset(scene)
    require(verified.get('status')=='valid' and verified.get('group_count',0)>0,
            'A valid managed outline preset with geometry is required')
    out['outline_groups']=verified['group_count']
    if r['operation']=='outline-apply':
        out['candidate_sha256']=save_candidate()
    else:
        vector=importlib.import_module(module+'.toon_viewport_preview.vector_output')
        view=vector.vector_state(scene,view_layer=bpy.context.view_layer)
        view.vector_output_base_path='/tmp/toon-vector'
        Path(view.vector_output_base_path).mkdir()
        # Existing source output definitions stay in the source .blend; do not
        # run any of their paths. This new definition is never saved to disk.
        view.vector_outputs.clear()
        require(bpy.ops.toon_vector.new_vector_output()=={'FINISHED'},'Could not create a private EPS definition')
        item=view.vector_outputs[0]
        item.file_type='EPS'; item.hidden_lines_on=False; item.sub_path='outline'
        require(bpy.ops.toon_vector.export_vector()=={'FINISHED'},'The native CPU EPS exporter failed')
        files=list(Path(view.vector_output_base_path).glob('*.eps'))
        require(len(files)==1 and files[0].is_file() and not files[0].is_symlink(),'Expected one private EPS file')
        text=files[0].read_text(encoding='ascii')
        require(text.startswith('%!PS-Adobe') and 'lineto' in text and 'closepath' in text,
                'No vector geometry in the producer output')
        out['vector_sha256']=commit_file(files[0],'outline.eps')
    out['source_sha256']=sha(source)
    require(out['source_sha256']==r['source_sha256'],'Frozen source SHA changed')


def inspect_author(module, request, receipt):
    source = input_source(request)
    scene = bpy.data.scenes[request['scene']]
    bpy.context.window.scene = scene
    bpy.context.window.view_layer = scene.view_layers[request['view_layer']]

    prefix = module + '.toon_workflow_addon.'
    workflow = importlib.import_module(prefix + 'joint_workflow')
    family = importlib.import_module(prefix + 'style_family_ui')
    if family.settings(bpy.context).receipt:
        family.inspect_current(bpy.context)
    workflow.admit_legacy(scene)
    workflow._resources({'resources': []})
    importlib.import_module(prefix + 'joint_render')._admit_drivers()
    settings = scene.toon_viewport_preview
    if settings.curve_tree is not None:
        workflow.pencil('curve_editor').synchronize(scene)
        require(not settings.curve_error, 'Author curves need repair before inspection')

    author = workflow.capture_author(scene)
    fingerprint = workflow.fingerprint(author)
    source_descriptor = {'file': request['source_file'], 'expected_sha256': request['source_sha256']}
    snapshot = {'schema': 'toon-workflow-author-snapshot.v1', 'source': source_descriptor,
                'author': author, 'author_sha256': fingerprint}
    author_file = Path('/work/toon-author.json')
    workflow._write(author_file, snapshot)
    author_sha = sha(author_file)
    report = {'schema': 'toon-workflow-report.v1', 'status': 'passed', 'operation': 'inspect',
              'source': source_descriptor, 'source_text_executed': False, 'artistic_approval': False,
              'implementation': {'bundle.json': request['payload_sha256']},
              'result': {'author': {'file': str(Path(request['output_dir']) / author_file.name),
                                    'expected_sha256': author_sha},
                         'author_sha256': fingerprint, 'source_saved': False,
                         'legacy_geometry_policy': 'reject; no migration'}}
    report_file = Path('/work/toon-workflow-report.json')
    workflow._write(report_file, report)
    require(sha(source) == request['source_sha256'], 'Author source snapshot changed')
    receipt.update(source_sha256=request['source_sha256'], source_saved=False, author_sha256=fingerprint,
                   author_file_sha256=author_sha, report_sha256=sha(report_file))


def main():
    r=json.loads(Path('/input/request.json').read_text())
    module,domain,rt,native,root=setup(r)
    out={'operation':r['operation'],'status':'passed','blender_build':bpy.app.build_hash.decode(),
         'payload_sha256':r['payload_sha256'],'addon':domain.__version__,'rendered':False,'gui_verified':False}
    if r['operation']=='check':
        require(all(os.statvfs(path).f_flag & os.ST_RDONLY for path in
                    [root,*[p for p in root.parents if p.is_relative_to('/home/toon')]]),
                'Unexpectedly writable path leading to mounted Toon payload')
        verify_chain(native)
        out['native_chain']=True
        out['readonly_payload']=True
    elif r['operation'] == 'inspect-author':
        inspect_author(module, r, out)
    elif r['operation'] in ('outline-apply','vector-export'):
        outline_work(module,r,out)
    else:
        src,item=input_object(r)
        surface=importlib.import_module(module+'.toon_workflow_addon.surface_slots')
        if r['operation']=='apply':
            library=root/'toon_workflow_addon/presets/material_presets/cel3_mygo_standard.json'
            raw=json.loads(library.read_text(encoding='utf-8'))
            require(any(t['template_id']==r['template'] for t in raw['templates']),
                    'Choose a shipped cel3_mygo_standard preset UUID')
            # Do not silently change an existing project's render engine.
            require(bpy.context.scene.render.engine=='BLENDER_EEVEE','Source must explicitly use EEVEE')
            surface.apply_library(bpy.context,str(library),r['template'])
        found=surface.inspect(bpy.context)
        require(found['status']=='valid',str(found.get('issues')))
        out.update({k:found[k] for k in ('settings','target','slot_index','owner','original_material','material')})
        out['source_sha256']=sha(src)
        require(out['source_sha256']==r['source_sha256'],'Frozen source SHA changed')
        if r['operation']=='apply':
            out['candidate_sha256']=save_candidate()
    # This is the normal installed add-on lifecycle, not hand-written RNA.
    require(bpy.ops.preferences.addon_disable(module=module)=={'FINISHED'}
            and not domain._active and rt._owner._active is None
            and module not in bpy.context.preferences.addons
            and not hasattr(bpy.types.Scene,'toon_viewport_preview'),'Toon cleanup was incomplete')
    receipt_name = 'worker-result.json' if r['operation'] == 'inspect-author' else 'workbench.json'
    with (Path('/work') / receipt_name).open('x',encoding='utf-8') as stream:
        json.dump(out,stream,indent=2,ensure_ascii=True)
        stream.write('\n')


if __name__=='__main__':
    main()
