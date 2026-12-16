# SPDX-License-Identifier: GPL-3.0-or-later
"""Public Toon command. Uses the project's file guard, independent worker and create-only commit."""
from contextlib import ExitStack
from pathlib import Path
import json
import os
import subprocess
import sys
import time
import traceback
import uuid

ENTRY=Path(__file__).resolve()
if str(ENTRY.parent) not in sys.path:
    sys.path.insert(0,str(ENTRY.parent))
from deployment import core_directory,domain
sys.path.append(str(core_directory()))
from filesystem import FileGuard,PathLocks
from line_boil_command import prepare_output,protect_bundle
from material_draft_handoff import canonical,failure,guard_file,open_saved_context,read_document,require
from protocol import CODES,Failure,atomic_json,digest,envelope,read_json,timeout_value
from toon_panel_handoff import execute

COMMAND='toon-workflow.screen-smear'


def describe_contract(schema=False):
    service=domain('motion_contract')
    style=domain('motion_style')
    ops={k:sorted(v) for k,v in service.FIELDS.items()}
    names=list(style.ROLES)
    text={'type':'string','minLength':1}
    boolean={'type':'boolean'}
    integer={'type':'integer','minimum':-1048572,'maximum':1048572}
    colors={'type':'array','minItems':3,'maxItems':3,'items':{'type':'number','minimum':0,'maximum':1}}
    fields={k:dict(type='integer' if type(d) is int else 'number',minimum=lo,maximum=hi,title=title)
            for k,(title,d,lo,hi) in style.FIELDS.items()}
    fields.update(enabled=boolean,stop={'enum':list(style.STOPS)},brush={'enum':list(style.LOOKS)})
    fields.update({k:colors for k in style.COLORS})
    def closed(properties,required=()):
        return dict(type='object',properties=properties,additionalProperties=False,required=list(required))
    array={'type':'array','items':text,'uniqueItems':True}
    options=closed(dict(start=integer,end=integer,camera={'type':'string'},only=array,protect_face=boolean,
                        protect_objects=array,protect_materials=array,
                        roles=dict(type='object',additionalProperties={'enum':names+['OFF']})))
    args=dict(options=options,refresh=boolean,preset=text,mix=closed({k:text for k in names}),
              patch=closed({k:closed(fields) for k in names+['ALL']}),compare=boolean,source_only=boolean,
              frames={'oneOf':[{'const':'ALL'},dict(type='array',items=integer,uniqueItems=True,minItems=1)]},
              name=text,path=text)
    if schema:
        operations=[]
        for op,keys in ops.items():
            needed=['operation']
            if op in ('save_preset','export_preset'):
                needed.append('name')
            if op in ('import_preset','export_preset'):
                needed.append('path')
            operations.append(closed(dict(operation={'const':op},**{k:args[k] for k in keys}),needed))
        return closed(dict(file=text,expected_sha256={'type':'string','pattern':'^[0-9a-f]{64}$'},
                           context=closed(dict(scene=text,view_layer=text,frame=integer,
                               subframe={'type':'number','minimum':0,'exclusiveMaximum':1}),
                               ['scene','view_layer','frame']),
                           request={'oneOf':operations}),['file','expected_sha256','request'])
    return dict(command=COMMAND,edition=domain().__version__,
                fields=['file','expected_sha256','context (optional saved scene, view_layer and frame)','request'],
                operations=ops,read_only=sorted(service.READ_ONLY),presets=style.LOOKS,stops=style.STOPS,
                options=options['properties'],roles=names,parameters=fields,
                examples=[dict(operation='analyze'),dict(operation='preview',source_only=True,frames='ALL'),
                    dict(operation='apply',preset='CEL'),
                    dict(operation='apply',preset='NEON',mix={'CHARACTER':'CEL','OBJECT':'MANGA'},
                         patch={'SCENE':{'line':1.8,'stop':'FADE','duration':2}}),
                    dict(operation='preview',frames='ALL',compare=True)],
                output='Edits need a NEW absolute .blend. Preview writes the native review PNGs in its job. Keep the sibling motion and ink folders with the work copy.')


def _read(path,guards):
    request=read_document(guard_file(path.absolute(),guards))
    required={'file','expected_sha256','request'}
    require(type(request) is dict and required<=set(request)<=required|{'context'},
            'INVALID_REQUEST','Expected file, expected_sha256, request and optional context')
    require(type(request['file']) is str and Path(request['file']).suffix.lower()=='.blend'
            and type(request['expected_sha256']) is str,'INVALID_REQUEST','Expected a hashed absolute .blend')
    request['file']=str(guard_file(Path(request['file']),guards,request['expected_sha256']))
    if 'context' in request:
        c=request['context']
        require(type(c) is dict and set(c) in ({'scene','view_layer','frame'},{'scene','view_layer','frame','subframe'})
                and type(c['frame']) is int and all(type(c[k]) is str and c[k] for k in ('scene','view_layer'))
                and type(c.get('subframe',0)) in (float,int) and 0<=c.get('subframe',0)<1,
                'INVALID_REQUEST','Invalid saved context')
    try:
        op=domain('motion_contract').check_request(request['request'])
    except (TypeError,ValueError) as exc:
        raise Failure('INVALID_REQUEST',str(exc)) from exc
    if op=='import_preset':
        guard_file(Path(request['request']['path']),guards)
    if op=='export_preset':
        target=Path(request['request']['path'])
        require(target.is_absolute() and target.suffix.lower()=='.json','INVALID_REQUEST','Use a new absolute .json file')
        canonical(target.parent)
        guards.enter_context(PathLocks([target]))
        require(not os.path.lexists(target),'CONFLICT','A preset cannot overwrite an existing file')
    return request


def _worker(params):
    import bpy
    service=domain('motion_service')
    ui=domain('motion_ui')
    ui.register()
    if 'context' in params:
        context=open_saved_context(bpy,params,allow_subframe='subframe' in params['context'])
    else:
        require(bpy.ops.wm.open_mainfile(filepath=params['file'],load_ui=True,use_scripts=False)=={'FINISHED'}
                and Path(bpy.data.filepath).samefile(params['file']),'VALIDATION_FAILED','Cannot open the saved source')
        context=bpy.context
    require(tuple(bpy.data.version[:2])<=tuple(bpy.app.version[:2]),'UNSUPPORTED','Saved file requires a newer host')
    output=Path(params['stage']).parent if 'stage' in params else Path(params['review'])
    result=service.execute(context,params['request'],output)
    result['runtime']={'pid':os.getpid(),'build':bpy.app.build_hash.decode(),'blender':bpy.app.version_string}
    if 'verify' in params:
        base=Path(params['file']).parent
        require(service.other_scenes(context.scene,base,base)==params.get('others',{}),
                'VALIDATION_FAILED','Another scene lost its cache links on Save As')
        observed=result['observed']
        require(observed==params['verify'],'VALIDATION_FAILED',
                'The reopened scene, cache or effect differs: '+', '.join(
                    k for k,v in observed.items() if params['verify'].get(k)!=v))
        if params.get('geometry'):
            scan=service._scan(context,observed['options'])
            require(scan['geometry']==params['geometry'],'VALIDATION_FAILED',
                    'Original or evaluated geometry changed across the operation')
            require(scan['signature']==observed['summary']['signature'],'VALIDATION_FAILED',
                    'Capturing inputs changed on reopening')
            result['geometry_verified']=scan['geometry']
        if observed['active']:
            require(observed['cache']['art']['status']=='OK','VALIDATION_FAILED','Active layer files missing')
            expected=Path(observed['cache']['art']['manifest']).parent/'ink_000001.exr'
            require(Path(observed['stack']['sequence'])==expected,'VALIDATION_FAILED','Effect points outside the verified sequence')
            service.stack.verify(context.scene,service.read_state(context.scene)['owner'],expected,
                                 observed['options']['start'],observed['options']['end'],
                                 warp=observed['cache']['art']['warp'])
        return result
    if 'stage' in params:
        result['other_scenes']=service.other_scenes(context.scene,Path(params['file']).parent,output,remap=True)
        ui.sync(context.scene)
        bpy.context.preferences.filepaths.save_version=0
        require(bpy.ops.wm.save_as_mainfile(filepath=params['stage'],copy=True,relative_remap=True,
                check_existing=False)=={'FINISHED'},'IO_ERROR','Cannot save new screen-smear candidate')
        result['output_sha256']=digest(Path(params['stage']))
    return result


def worker(request_path,response_path):
    try:
        response={'data':_worker(read_json(request_path))}
    except Exception as exc:
        traceback.print_exc()
        code='INVALID_REQUEST' if isinstance(exc,(TypeError,KeyError,ValueError)) else 'VALIDATION_FAILED'
        response={'error':failure(exc,code)}
    atomic_json(response_path,response)


def run(args):
    deadline=time.monotonic()+timeout_value(args.timeout)
    job=args.jobs_dir.absolute()/uuid.uuid4().hex
    job.mkdir(parents=True,exist_ok=False)
    artifacts={'job_directory':str(job),'result':str(job/'result.json')}
    data=error=None
    def remaining():
        value=deadline-time.monotonic()
        require(value>0,'TIMEOUT','Screen exposure worker exceeded its time budget')
        return value
    try:
        with ExitStack() as guards:
            product=protect_bundle(guards)
            params=_read(args.params,guards)
            blender=canonical(args.blender)
            op=params['request']['operation']
            read_only=op in domain('motion_contract').READ_ONLY
            if read_only:
                require(args.output is None,'INVALID_REQUEST',op+' does not use --output')
            else:
                require(args.output and args.output.is_absolute() and args.output.suffix.lower()=='.blend',
                        'INVALID_REQUEST','Please supply --output with a new absolute .blend path')
                output,stage=prepare_output(args.output,guards)
                params['stage']=str(stage)
            params['review']=str(job)
            result=execute(blender,job,params,'author',remaining(),entry=ENTRY)
            if not read_only:
                checksum=result.pop('output_sha256')
                observed=result['observed']
                cold={'file':str(stage),'context':observed['context'],'review':str(job),
                      'verify':observed,'others':result['other_scenes'],'request':{'operation':'inspect'}}
                if op in ('apply','precompute','enable'):
                    cold['geometry']=observed['summary']['geometry']
                with FileGuard(stage) as gate:
                    require(gate.sha256()==checksum,'CONFLICT','Saved copy has changed')
                    reopened=execute(blender,job,cold,'reopen',remaining(),entry=ENTRY)
                    require(reopened['runtime']['pid']!=result['runtime']['pid'],
                            'VALIDATION_FAILED','No independent Blender process')
                with FileGuard(stage,renameable=True) as gate:
                    remaining()
                    require(gate.sha256()==checksum,'CONFLICT','Work copy changed after verification')
                    gate.rename_new(output)
                result.update(candidate={'file':str(output),'sha256':checksum},
                              independent_reopen=reopened['runtime'],geometry_verified=reopened.get('geometry_verified'))
                artifacts['candidate']=str(output)
            if 'preview' in result:
                artifacts['review']=result['preview']['folder']
            if 'exported' in result:
                artifacts['preset']=result['exported']
            require(digest(Path(params['file']))==params['expected_sha256'],'CONFLICT','Source changed')
            data=dict(result,source=dict(file=params['file'],sha256=params['expected_sha256']),
                      product=product,source_unchanged=True)
    except subprocess.TimeoutExpired:
        error={'code':'TIMEOUT','message':'Screen-smear worker or reopen timed out'}
    except Exception as exc:
        error=failure(exc,'IO_ERROR')
    for step in ('author','reopen'):
        for suffix in ('.log','-result.json'):
            name=step+suffix
            if (job/name).is_file():
                artifacts[name]=str(job/name)
    result=envelope(COMMAND,job.name,data,error,artifacts)
    atomic_json(job/'result.json',result)
    return result


def main(args):
    require(not args.background,'INVALID_REQUEST','Use a bounded synchronous save and reopen')
    result=run(args)
    if args.human:
        print(result['artifacts']['result'] if result['ok'] else result['error']['message'])
    else:
        if args.compact and result['ok']:
            data=result['data']
            data.pop('analysis',None)
            data.pop('roles',None)
            if 'observed' in data:
                data['observed']={k:v for k,v in data['observed'].items() if k!='settings'}
            if 'preview' in data:
                data['preview']={k:v for k,v in data['preview'].items() if k not in ('source','result')}
        print(json.dumps(result,ensure_ascii=False,allow_nan=False))
    return 0 if result['ok'] else CODES.get(result['error']['code'],8)


if __name__=='__main__':
    worker(*(Path(s) for s in sys.argv[sys.argv.index('--')+1:]))
