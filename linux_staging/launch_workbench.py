#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Run a protected Linux Toon workbench operation on a verified snapshot.

This launcher does not enable an unprotected or system Blender extension.
"""
import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import stat
import subprocess
import sys
from build_candidate import STAGES
from workbench.vector_overlay import TARGET, qualify
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
BP = '/home/toon/blender'
PACKAGE = BP+'/extensions/user_default/toon_workflow'
OVERLAY = '''\n\nif os.name == "posix":\n    from ._linux_mount_guard import MountFileGuard as FileGuard\n'''
_MIB = 1024 * 1024


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(path, directory=False):
    plain = Path(os.path.abspath(path))
    if plain.resolve(strict=True)!=plain or (not plain.is_dir() if directory else not plain.is_file()):
        raise ValueError('Use an existing ordinary path without symlinks')
    return plain


def read_source(path, expected, cap):
    path=canonical(path)
    with os.fdopen(os.open(path,os.O_RDONLY|os.O_CLOEXEC|os.O_NOFOLLOW),'rb') as file:
        info=os.fstat(file.fileno())
        if not stat.S_ISREG(info.st_mode) or not 0<info.st_size<=cap:
            raise ValueError('Snapshot source is not an ordinary file or exceeds its size limit')
        raw=file.read(cap+1)
    allowed = (expected,) if isinstance(expected, str) else expected
    if len(raw)!=info.st_size or digest(raw) not in allowed:
        raise ValueError('Snapshot source SHA-256 differs')
    return raw


def manifest_payload(raw):
    release = STAGES.get(digest(raw))
    if release is None:
        raise ValueError('Linux workbench requires the exact reviewed staging archive')
    version, count = release
    with ZipFile(io.BytesIO(raw)) as z:
        rows=z.infolist()
        if len(rows)!=count or len(set(x.filename for x in rows))!=count or sum(x.file_size for x in rows)>20*_MIB:
            raise ValueError('Unqualified archive inventory')
        for row in rows:
            p=PurePosixPath(row.filename)
            if p.is_absolute() or '..' in p.parts or p.as_posix()!=row.filename or '\\' in row.filename or row.is_dir() or stat.S_ISLNK(row.external_attr>>16):
                raise ValueError('Unqualified archive member')
        originals={row.filename:z.read(row) for row in rows}
    manifest=json.loads(originals['bundle.json'])
    if manifest.get('version')!=version or manifest.get('schema')!='toon-unified-bundle.v1' or {k:digest(v) for k,v in originals.items() if k!='bundle.json'}!=manifest['files']:
        raise ValueError('Archive does not match the bundled inventory')
    payload=dict(originals)
    payload['_bundle_fileguard.py']+=OVERLAY.encode()
    payload['_linux_mount_guard.py']=(HERE/'workbench/mount_guard.py').read_bytes()
    payload[TARGET]=qualify(payload[TARGET])
    manifest['files']={k:digest(v) for k,v in sorted(payload.items()) if k!='bundle.json'}
    payload['bundle.json']=(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode()
    return payload


def sealed_fd(data, stack):
    fd=os.memfd_create('toon-workbench-member',os.MFD_CLOEXEC|os.MFD_ALLOW_SEALING)
    stack.callback(os.close,fd)
    cursor=0
    while cursor<len(data):
        added=os.write(fd,data[cursor:])
        if added<=0:
            raise OSError('could not populate Toon member')
        cursor+=added
    os.lseek(fd,0,os.SEEK_SET)
    # Linux UAPI names may be absent in the host Python build.
    fcntl.fcntl(fd,getattr(fcntl,'F_ADD_SEALS',1033),15)
    if fcntl.fcntl(fd,getattr(fcntl,'F_GET_SEALS',1034))&15!=15:
        raise OSError('kernel could not freeze the Toon inputs')
    return fd


def base_command(blender,out_fd):
    return ['/usr/bin/bwrap','--unshare-user','--unshare-pid','--new-session','--die-with-parent',
            '--cap-drop','ALL','--ro-bind','/usr','/usr','--symlink','usr/lib','/lib',
            '--symlink','usr/lib64','/lib64','--proc','/proc','--dev','/dev','--tmpfs','/tmp',
            '--dir','/home','--tmpfs','/home/toon','--tmpfs',PACKAGE,'--tmpfs',BP+'/config',
            '--ro-bind',str(blender),'/opt/blender','--bind',f'/proc/self/fd/{out_fd}','/work','--tmpfs','/probe',
            '--tmpfs','/input','--chdir','/work','--clearenv','--setenv','PATH','/usr/bin',
            '--setenv','HOME','/home/toon','--setenv','BLENDER_USER_RESOURCES',BP,
            '--setenv','PYTHONDONTWRITEBYTECODE','1','--setenv','LC_ALL','C.UTF-8']


def accept_author(inside, args, receipt):
    source = {'file': str(canonical(args.source)), 'expected_sha256': args.sha256}
    if (receipt.get('operation') != 'inspect-author' or receipt.get('source_sha256') != args.sha256
            or receipt.get('source_saved') is not False):
        raise RuntimeError('Author receipt does not match the requested source')

    def read_output(name, expected):
        with os.fdopen(inside(name, os.O_RDONLY), 'rb') as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise RuntimeError('Expected a regular author-inspection output')
            raw = stream.read()
        if digest(raw) != expected:
            raise RuntimeError('Author-inspection output SHA differs: ' + name)
        return json.loads(raw)

    author = read_output('toon-author.json', receipt['author_file_sha256'])
    canonical_author = json.dumps(author['author'], sort_keys=True, ensure_ascii=False,
                                  separators=(',', ':'), allow_nan=False).encode('utf-8')
    fingerprint = digest(canonical_author)
    if (author['schema'] != 'toon-workflow-author-snapshot.v1' or author['source'] != source
            or author['author_sha256'] != fingerprint or receipt['author_sha256'] != fingerprint):
        raise RuntimeError('Author snapshot has a different fingerprint or source')

    report = read_output('toon-workflow-report.json', receipt['report_sha256'])
    descriptor = {'file': str(args.output / 'toon-author.json'), 'expected_sha256': receipt['author_file_sha256']}
    if (report['schema'] != 'toon-workflow-report.v1' or report['operation'] != 'inspect'
            or report['status'] != 'passed' or report['source'] != source
            or report['implementation'] != {'bundle.json': receipt['payload_sha256']}
            or report['result']['author'] != descriptor or report['result']['author_sha256'] != fingerprint
            or report['result']['source_saved'] is not False):
        raise RuntimeError('Report does not describe the verified author snapshot')
    read_source(args.source, args.sha256, 128 * _MIB)
    receipt.update(source_unchanged=True, report=str(args.output / 'toon-workflow-report.json'), author=descriptor, outputs=[
        descriptor, {'file': str(args.output / 'toon-workflow-report.json'), 'expected_sha256': receipt['report_sha256']}])

def execute(args):
    if sys.platform!='linux' or not Path('/usr/bin/bwrap').is_file():
        raise ValueError('Protected workbench requires a qualified Linux bubblewrap installation')
    blender=canonical(args.blender,True)
    if not (blender/'blender').is_file():
        raise ValueError('Select the directory containing the pinned Blender executable')
    raw=read_source(args.stage,STAGES,12*_MIB)
    payload=manifest_payload(raw)
    args.output=Path(os.path.abspath(args.output))
    if canonical(args.output.parent,True)!=args.output.parent:
        raise ValueError('Output parent must already exist')
    source=None
    if args.operation == 'inspect-author' and not (args.scene and args.view_layer):
        raise ValueError('Author inspection needs explicit --scene and --view-layer names')
    if args.operation!='check':
        if not args.source or not args.sha256:
            raise ValueError('This operation needs --source and --sha256')
        if args.operation in ('apply','inspect') and not args.object:
            raise ValueError('Material operations also need --object')
        source=read_source(args.source,args.sha256,128*_MIB)
    if args.operation=='apply' and not args.template:
        raise ValueError('apply requires one built-in --template UUID')
    args.output.mkdir(mode=0o700,exist_ok=False)
    request={'operation':args.operation,'object':args.object,'slot':args.slot,
             'template':args.template,'source_sha256':args.sha256,
             'payload_sha256':digest(payload['bundle.json']), 'edition':STAGES[digest(raw)][0]}
    if args.operation == 'inspect-author':
        request.update(scene=args.scene, view_layer=args.view_layer,
                       source_file=str(canonical(args.source)), output_dir=str(args.output),
                       stock_brush=str(blender / '5.3/datafiles/assets/brushes/essentials_brushes-gp_draw.blend'))
    with ExitStack() as stack:
        job_fd=os.open(args.output,os.O_RDONLY|os.O_CLOEXEC|os.O_DIRECTORY|os.O_NOFOLLOW)
        stack.callback(os.close,job_fd)
        identity=os.fstat(job_fd)
        if not stat.S_ISDIR(identity.st_mode) or identity.st_mode&0o077 or identity.st_uid!=os.getuid():
            raise ValueError('Output must remain a private job directory')

        def inside(name,flags):
            return os.open(name,flags|os.O_NOFOLLOW|os.O_CLOEXEC,0o600,dir_fd=job_fd)

        blobs={PACKAGE+'/'+name:data for name,data in payload.items()}
        blobs['/probe/workbench.py']=(HERE/'workbench/worker.py').read_bytes()
        blobs['/input/request.json']=json.dumps(request,ensure_ascii=False).encode()
        if source is not None:
            blobs['/input/source.blend']=source
        fds=[job_fd]
        prefix=base_command(blender,job_fd)
        for name,data in blobs.items():
            fd=sealed_fd(data,stack)
            fds.append(fd)
            prefix.extend(['--file',str(fd),name])
        prefix += ['--remount-ro',PACKAGE,'--remount-ro','/home/toon',
                   '--remount-ro','/probe','--remount-ro','/input']
        cmd=[*prefix,'--','/opt/blender/blender','--background','-noaudio','--factory-startup',
             '--disable-autoexec','--offline-mode','--python-exit-code','11','--python','/probe/workbench.py']
        new_flags=os.O_WRONLY|os.O_CREAT|os.O_EXCL
        with os.fdopen(inside('blender.stdout',new_flags),'wb') as stdout, os.fdopen(inside('blender.stderr',new_flags),'wb') as stderr:
            p=subprocess.run(cmd,pass_fds=fds,stdout=stdout,stderr=stderr,timeout=60)
        if p.returncode:
            raise RuntimeError(f'Blender workbench failed ({p.returncode}); inspect the two job logs')
        receipt_name = 'worker-result.json' if args.operation == 'inspect-author' else 'workbench.json'
        with os.fdopen(inside(receipt_name,os.O_RDONLY),'r',encoding='utf-8') as stream:
            receipt=json.load(stream)
        if receipt.get('payload_sha256')!=request['payload_sha256'] or receipt.get('status')!='passed':
            raise RuntimeError('Missing validated workbench response')
        outputs={'apply':('candidate.blend','candidate_sha256'),
                 'outline-apply':('candidate.blend','candidate_sha256'),
                 'vector-export':('outline.eps','vector_sha256')}
        if args.operation == 'inspect-author':
            accept_author(inside, args, receipt)
        if args.operation in outputs:
            filename,key=outputs[args.operation]
            with os.fdopen(inside(filename,os.O_RDONLY),'rb') as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode) or hashlib.file_digest(stream,'sha256').hexdigest()!=receipt.get(key):
                    raise RuntimeError('Candidate SHA changed or was not committed')
        if not os.path.samestat(identity,args.output.stat(follow_symlinks=False)):
            raise RuntimeError('Job directory identity changed before acceptance')
        if args.operation == 'inspect-author':
            pending = 'accepted-result.tmp'
            with os.fdopen(inside(pending, new_flags), 'w', encoding='utf-8') as stream:
                json.dump(receipt, stream, indent=2)
                stream.write('\n')
            os.link(pending, 'workbench.json', src_dir_fd=job_fd, dst_dir_fd=job_fd, follow_symlinks=False)
            os.unlink(pending, dir_fd=job_fd)
    print(json.dumps(receipt,ensure_ascii=True))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('operation',choices=('check','apply','inspect','outline-apply','vector-export','inspect-author'))
    p.add_argument('--blender',type=Path,required=True,help='absolute path to Blender executable directory')
    p.add_argument('--stage',type=Path,required=True,help='exact reviewed Linux staging ZIP')
    p.add_argument('--output',type=Path,required=True,help='new private job directory')
    p.add_argument('--source',type=Path)
    p.add_argument('--sha256')
    p.add_argument('--object')
    p.add_argument('--scene', help='saved scene for inspect-author')
    p.add_argument('--view-layer', help='saved view layer for inspect-author')
    p.add_argument('--slot',type=int,default=0)
    p.add_argument('--template')
    try:
        execute(p.parse_args())
    except (OSError,ValueError,RuntimeError,subprocess.TimeoutExpired) as exc:
        p.exit(1,f'{exc}\n')
