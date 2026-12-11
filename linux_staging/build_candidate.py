# SPDX-License-Identifier: GPL-3.0-or-later
"""Build a separate Linux x64 qualification archive. Never install or enable it."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import tomllib
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


STOCK = '2054fa86c8d0d3271c334261ca76386d23fd729fffe5a80482c03238fe06fe62'
ELF = 'a895f2351d18f3f0f5897c354f019401c0bb56515962369cc45655750a9c1cfc'
STAGE = 'dd14ddf5819c00ad8fed5ddc5673421ac1c029551b4f6ce2b817a9f2380cd8b4'
RUNTIME = 'toon_viewport_preview/_native_runtime/'
PROFILE = 'toon_viewport_preview/_candidate_runtime.json'
DLL = 'bin/toon_outline_core.dll'
SO = 'bin/libtoon_outline_core.so'
OVERLAYS = ('lifecycle/native_scope.py', 'object_job/frame_projection/borrow.py',
            'trial_build.py', 'lifecycle/platform_loader.py')


def digest(data):
    return sha256(data).hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def emit(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=2) + '\n').encode()


def assemble(stock_bytes, elf, overlay_root):
    # Do not accept caller-declared file identities. Requalify rather than silently
    # packaging another upstream release, altered guard, compiler output or overlay.
    check(digest(stock_bytes) == STOCK, 'Unqualified input Windows ZIP')
    check(digest(elf) == ELF, 'Unqualified Linux core binary')
    with ZipFile(BytesIO(stock_bytes)) as archive:
        payload = {n: archive.read(n) for n in archive.namelist()}
        check(len(archive.namelist()) == len(payload) == 460, 'Unexpected stock members')
    outer = json.loads(payload['bundle.json'])
    check(outer['files'] == {n: digest(b) for n, b in payload.items() if n != 'bundle.json'},
          'Invalid source member closure')
    inner = json.loads(payload[PROFILE])
    check(inner['bundle_guard'] is True and inner['files'].pop(DLL) == digest(payload.pop(RUNTIME + DLL)),
          'Unexpected native profile or missing guarded source image')
    payload[RUNTIME + SO] = elf
    for name in OVERLAYS:
        payload[RUNTIME + name] = (overlay_root / name).read_bytes()
    for name in (*OVERLAYS, SO):
        inner['files'][name] = digest(payload[RUNTIME + name])
    # source_dll_sha256 is provenance, not the identity of the loaded ELF.
    inner['platform_candidate'] = {'platform': 'linux-x64', 'binary': SO,
                                   'sha256': ELF, 'ready_for_activation': False}
    payload[PROFILE] = emit(inner)
    manifest = payload['blender_manifest.toml'].decode('utf-8-sig')
    manifest, count = re.subn(r'^(\[permissions\])', r'platforms = ["linux-x64"]\n\n\1',
                              manifest, flags=re.M)
    check(count == 1 and tomllib.loads(manifest)['platforms'] == ['linux-x64'], 'Invalid platform manifest')
    payload['blender_manifest.toml'] = manifest.encode()
    outer['files'] = {n: digest(b) for n, b in sorted(payload.items()) if n != 'bundle.json'}
    payload['bundle.json'] = emit(outer)
    check(all(outer['files'][RUNTIME + n] == sha for n, sha in inner['files'].items()),
          'Native and package manifests disagree')
    output = BytesIO()
    with ZipFile(output, 'w') as archive:
        for name, data in sorted(payload.items()):
            archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
    result = output.getvalue()
    check(digest(result) == STAGE, 'Unqualified output identity; no artifact written')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stock-zip', type=Path, required=True)
    parser.add_argument('--native', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New, nonexistent staging ZIP')
    args = parser.parse_args()
    result = assemble(args.stock_zip.read_bytes(), args.native.read_bytes(),
                      Path(__file__).resolve().with_name('overlays'))
    with args.output.open('xb') as stream:
        stream.write(result)
    check(digest(args.output.read_bytes()) == STAGE, 'Output file readback failed')
    print(f'{STAGE}  {args.output} (staging only; activation blocked)')


if __name__ == '__main__':
    main()
