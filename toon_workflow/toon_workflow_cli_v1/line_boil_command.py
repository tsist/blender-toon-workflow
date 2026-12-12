# SPDX-License-Identifier: GPL-3.0-or-later
"""Save and independently reopen a protected hand-redrawn line candidate."""

from contextlib import ExitStack
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import uuid

ENTRY = Path(__file__).resolve()
if str(ENTRY.parent) not in sys.path:
    sys.path.insert(0, str(ENTRY.parent))

from deployment import core_directory, domain
sys.path.append(str(core_directory()))
from filesystem import FileGuard, PathLocks
from material_draft_handoff import canonical, failure, guard_file, name, open_saved_context, read_document, require
from protocol import CODES, Failure, atomic_json, digest, envelope, read_json, timeout_value
from toon_panel_handoff import execute


COMMAND = 'toon-workflow.line-boil'
OPERATIONS = ('inspect', 'update', 'reset', 'apply_preset', 'hold', 'unhold',
              'restart', 'unrestart', 'key', 'remove_key')


def describe_contract(*, schema=False):
    if schema:
        return {
            'type': 'object',
            'required': ['file', 'expected_sha256', 'context', 'request'],
            'additionalProperties': False,
            'properties': {
                'file': {'type': 'string', 'description': 'absolute path of the saved .blend'},
                'expected_sha256': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
                'context': {
                    'type': 'object',
                    'required': ['scene', 'view_layer', 'frame'],
                    'additionalProperties': False,
                    'properties': {
                        'scene': {'type': 'string', 'minLength': 1},
                        'view_layer': {'type': 'string', 'minLength': 1},
                        'frame': {'type': 'integer'},
                        'subframe': {'type': 'number', 'minimum': 0, 'exclusiveMaximum': 1},
                    },
                },
                'request': {
                    'type': 'object',
                    'required': ['operation'],
                    'properties': {'operation': {'enum': list(OPERATIONS)}},
                    'description': 'Operation-specific fields are validated by the line-boil author service',
                },
            },
        }
    return {
        'command': COMMAND,
        'edition': domain().__version__,
        'fields': ['file', 'expected_sha256', 'context', 'request'],
        'context': ['scene', 'view_layer', 'frame', 'subframe (optional)'],
        'operations': list(OPERATIONS),
        'output': 'new absolute .blend, required for edits and prohibited for inspect',
        'consumer': 'toon-workflow run with the candidate SHA and the same edition implementation',
    }


def read_request(path, guards):
    document = read_document(guard_file(path.absolute(), guards))
    require(type(document) is dict and document.keys() == {'file', 'expected_sha256', 'context', 'request'},
            'INVALID_REQUEST', 'Expected file, expected_sha256, context and request')
    context = document['context']
    require(type(context) is dict and context.keys() in (
        {'scene', 'view_layer', 'frame'}, {'scene', 'view_layer', 'frame', 'subframe'}),
        'INVALID_REQUEST', 'Expected scene, view_layer and frame in context')
    require(all(name(context[key]) for key in ('scene', 'view_layer')) and type(context['frame']) is int,
            'INVALID_REQUEST', 'Expected named scene and view layer with an integer frame')
    subframe = context.get('subframe', 0)
    require(type(subframe) in (int, float) and 0 <= subframe < 1 and math.isfinite(subframe),
            'INVALID_REQUEST', 'Expected subframe in [0, 1)')
    request = document['request']
    require(type(request) is dict and request.get('operation') in OPERATIONS,
            'INVALID_REQUEST', 'Expected a supported line-boil operation')
    require(type(document['file']) is str and Path(document['file']).suffix.lower() == '.blend',
            'INVALID_REQUEST', 'Supply the absolute path of a saved .blend')
    require(type(document['expected_sha256']) is str, 'INVALID_REQUEST', 'Supply expected_sha256')
    document['file'] = str(guard_file(document['file'], guards, document['expected_sha256']))
    return document


def protect_bundle(guards):
    root = ENTRY.parent.parent
    manifest = root / 'bundle.json'
    pinned = os.environ.get('TOON_WORKFLOW_CANDIDATE_MANIFEST_SHA256')
    require(bool(pinned), 'INVALID_REQUEST', 'Use the version-pinned public candidate launcher')
    guard_file(manifest, guards, pinned)
    descriptor = read_json(manifest)
    closure_path = guard_file(root / '_bundle_closure.py', guards, descriptor['files']['_bundle_closure.py'])
    package_closure = importlib.util.spec_from_file_location('_line_boil_bundle_closure', closure_path)
    module = importlib.util.module_from_spec(package_closure)
    package_closure.loader.exec_module(module)
    try:
        members = module.hold_bundle(root, guards, pinned, file_guard=FileGuard)
    except ValueError as exc:
        raise Failure('CONFLICT', str(exc)) from exc
    require('toon_workflow_addon/line_boil.py' in members, 'UNSUPPORTED',
            'The selected Toon package lacks the line-boil service')
    require(descriptor.get('version') == domain().__version__, 'CONFLICT', 'Toon package edition differs')
    return {'edition': descriptor['version'], 'directory': str(root), 'manifest_sha256': pinned}


def prepare_output(path, guards):
    require(path is not None and path.is_absolute() and path.suffix.lower() == '.blend',
            'INVALID_REQUEST', 'A line-boil edit requires a new absolute .blend --output')
    parent = canonical(path.parent)
    for directory in reversed((parent, *parent.parents)):
        if directory != Path(directory.anchor):
            guards.enter_context(FileGuard(directory, directory=True))
    output = parent / path.name
    guards.enter_context(PathLocks([output]))
    require(not os.path.lexists(output), 'CONFLICT', f'Output already exists: {output}')
    with tempfile.NamedTemporaryFile(dir=parent, prefix='.toon-line-boil-', suffix='.blend', delete=False) as temporary:
        stage = Path(temporary.name)
    guards.callback(stage.unlink, missing_ok=True)
    return output, stage


def persisted_witness(report):
    if not report['keys']:
        return report
    # Blender evaluates this RNA field on load. Verify its keys and sampled value instead.
    settings = {name: value for name, value in report['settings'].items() if name != 'amount'}
    return {**report, 'settings': settings}


def work(params):
    import bpy

    context = open_saved_context(bpy, params, allow_subframe='subframe' in params['context'])
    service = domain('line_boil')
    package = importlib.import_module(service.__package__.rsplit('.', 1)[0] + '.toon_viewport_preview')
    package.register()
    service.register()
    request = params['request']
    result = {
        'operation': request['operation'],
        'runtime': {'blender': bpy.app.version_string, 'build': bpy.app.build_hash.decode(), 'pid': os.getpid()},
        'observed': service.execute(context.scene, request),
    }
    if request['operation'] == 'inspect':
        if 'verify' in params:
            require(persisted_witness(result['observed']) == params['verify'], 'VALIDATION_FAILED',
                    'Line-boil settings, keys or effective frame differ on independent reopen')
        return result
    bpy.context.preferences.filepaths.save_version = 0
    require(bpy.ops.wm.save_as_mainfile(filepath=params['stage'], copy=True, relative_remap=True,
                                       check_existing=False) == {'FINISHED'}, 'IO_ERROR',
            'Could not save the line-boil work copy')
    result['output_sha256'] = digest(params['stage'])
    return result


def worker(request_path, response_path):
    try:
        response = {'data': work(read_json(request_path))}
    except Exception as exc:
        fallback = 'INVALID_REQUEST' if isinstance(exc, (KeyError, TypeError, ValueError)) else 'VALIDATION_FAILED'
        response = {'error': failure(exc, fallback)}
    atomic_json(response_path, response)


def run(args):
    deadline = time.monotonic() + timeout_value(args.timeout)
    job = args.jobs_dir.absolute() / uuid.uuid4().hex
    job.mkdir(parents=True, exist_ok=False)
    artifacts = {'job_directory': str(job), 'result': str(job / 'result.json')}
    data = error = None

    def remaining():
        seconds = deadline - time.monotonic()
        require(seconds > 0, 'TIMEOUT', 'Line-boil operation reached the time limit')
        return seconds

    try:
        with ExitStack() as guards:
            params = read_request(args.params, guards)
            blender = canonical(args.blender)
            read_only = params['request']['operation'] == 'inspect'
            if read_only:
                require(args.output is None, 'INVALID_REQUEST', 'Inspect does not use --output')
            else:
                output, stage = prepare_output(args.output, guards)
                params['stage'] = str(stage)
            product = protect_bundle(guards)
            result = execute(blender, job, params, 'author', remaining(), entry=ENTRY)
            if not read_only:
                output_sha = result.pop('output_sha256')
                observed = result['observed']
                cold = {**params, 'file': str(stage), 'verify': persisted_witness(observed),
                        'request': {'operation': 'inspect', 'frame': observed['frame']}}
                cold.pop('stage')
                with FileGuard(stage) as staged_guard:
                    require(staged_guard.sha256() == output_sha, 'CONFLICT', 'Saved work copy SHA differs')
                    verified = execute(blender, job, cold, 'reopen', remaining(), entry=ENTRY)
                    require(verified['runtime']['pid'] != result['runtime']['pid'], 'VALIDATION_FAILED',
                            'Independent Blender reopen was not observed')
                with FileGuard(stage, renameable=True) as staged_guard:
                    remaining()
                    require(staged_guard.sha256() == output_sha, 'CONFLICT', 'Work copy changed after reopen')
                    staged_guard.rename_new(output)
                artifacts['candidate'] = str(output)
                result.update(observed=verified['observed'], candidate={'file': str(output), 'sha256': output_sha},
                              independent_reopen=verified['runtime'])
            data = {**result, 'source': {'file': params['file'], 'sha256': params['expected_sha256']},
                    'source_unchanged': True, 'product': product}
    except subprocess.TimeoutExpired:
        error = {'code': 'TIMEOUT', 'message': 'Line-boil operation or independent reopen timed out'}
    except (Failure, ValueError, OSError, RuntimeError, KeyError) as exc:
        error = failure(exc, 'IO_ERROR')
    for stage_name in ('author', 'reopen'):
        for suffix in ('.log', '-result.json'):
            filename = stage_name + suffix
            if (job / filename).is_file():
                artifacts[filename] = str(job / filename)
    result = envelope(COMMAND, job.name, data, error, artifacts)
    atomic_json(job / 'result.json', result)
    return result


def main(args):
    require(not args.background, 'INVALID_REQUEST', 'Line-boil edits use a bounded synchronous save and reopen')
    result = run(args)
    if args.human:
        print(result['artifacts']['result'] if result['ok'] else result['error']['message'])
    else:
        print(json.dumps(result, ensure_ascii=False, allow_nan=False,
                         separators=(',', ':') if args.compact else None))
    return 0 if result['ok'] else CODES[result['error']['code']]


if __name__ == '__main__':
    worker(*(Path(value) for value in sys.argv[sys.argv.index('--') + 1:]))
