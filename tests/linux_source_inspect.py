"""Exercise protected author inspection on a disposable Linux Blender source."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / 'linux_staging' / 'launch_workbench.py'
FIXTURE = """
import bpy, sys
from pathlib import Path
root = Path(sys.argv[sys.argv.index('--') + 1])
scene = bpy.context.scene
scene.name = 'Author Scene'
scene.view_layers[0].name = 'Ink'
bpy.context.preferences.filepaths.save_version = 0
hair = scene.objects['Cube']
hair.name = 'Hair_block'
hair.data.materials.clear()
hair.data.materials.append(bpy.data.materials.new('Front_Hair'))
cloth = bpy.data.objects.new('Cloth_block', hair.data.copy())
scene.collection.objects.link(cloth)
cloth.location.x = 3
cloth.data.materials.clear()
cloth.data.materials.append(bpy.data.materials.new('Cloth_Shirt'))
bpy.ops.wm.save_as_mainfile(filepath=str(root / 'default.blend'))
scene['_toon_state'] = 'legacy fixture'
bpy.ops.wm.save_as_mainfile(filepath=str(root / 'legacy.blend'))
del scene['_toon_state']
image = bpy.data.images.new('ExternalImage', 8, 8)
image.source = 'FILE'
image.filepath = '//external.png'
image.use_fake_user = True
bpy.ops.wm.save_as_mainfile(filepath=str(root / 'external.blend'))
"""


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(blender, stage, root):
    root.mkdir(mode=0o700)
    profile = root / 'profile'
    profile.mkdir()
    fixture = root / 'fixture.py'
    fixture.write_text(FIXTURE, encoding='utf-8')
    subprocess.run([str(blender / 'blender'), '-b', '-t', '2', '--factory-startup', '--offline-mode',
                    '--disable-autoexec', '--python-exit-code', '17', '--python', str(fixture), '--', str(root)],
                   env={**os.environ, 'BLENDER_USER_RESOURCES': str(profile)}, check=True, timeout=60)

    def inspect(source, job, expected_sha, layer='Ink'):
        return subprocess.run([sys.executable, '-B', str(LAUNCHER), 'inspect-author', '--blender', str(blender),
                               '--stage', str(stage), '--source', str(source), '--sha256', expected_sha,
                               '--scene', 'Author Scene', '--view-layer', layer, '--output', str(job)],
                              capture_output=True, text=True, timeout=90)

    plain = root / 'default.blend'
    original = sha(plain)
    applied = subprocess.run([sys.executable, '-B', str(LAUNCHER), 'outline-apply', '--blender', str(blender),
                              '--stage', str(stage), '--source', str(plain), '--sha256', original,
                              '--output', str(root / 'styled')], capture_output=True, text=True, timeout=90)
    assert applied.returncode == 0, applied.stderr
    styled = root / 'styled' / 'candidate.blend'
    assert sha(plain) == original and sha(styled) == json.loads(applied.stdout)['candidate_sha256']

    values = []
    for source, name in ((plain, 'default'), (styled, 'styled')):
        job = root / (name + '-inspection')
        original = sha(source)
        res = inspect(source, job, original)
        assert res.returncode == 0, res.stderr
        receipt = json.loads(res.stdout)
        assert receipt == json.loads((job / 'workbench.json').read_bytes())
        assert receipt['source_unchanged'] and receipt['source_saved'] is False and receipt['rendered'] is False
        assert receipt['source_sha256'] == original == sha(source)
        assert {row['file'] for row in receipt['outputs']} == {
            str(job / 'toon-author.json'), str(job / 'toon-workflow-report.json')}
        for row in receipt['outputs']:
            assert sha(Path(row['file'])) == row['expected_sha256']
        author = json.loads((job / 'toon-author.json').read_bytes())
        report = json.loads((job / 'toon-workflow-report.json').read_bytes())
        assert report['source'] == author['source'] == {'file': str(source), 'expected_sha256': original}
        assert report['implementation'] == {'bundle.json': receipt['payload_sha256']}
        assert not report['source_text_executed'] and not (job / 'candidate.blend').exists()
        encoded = json.dumps(author['author'], sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()
        assert hashlib.sha256(encoded).hexdigest() == author['author_sha256'] == receipt['author_sha256']
        assert report['result']['author_sha256'] == receipt['author_sha256']
        values.append((author['author']['mode'], bool(author['author']['document'])))
    assert values == [('BASIC', False), ('PRESET', True)], values

    source = styled
    original = sha(source)
    wrong = root / 'wrong-sha'
    res = inspect(source, wrong, '0' * 64)
    assert res.returncode and 'SHA-256 differs' in res.stderr and not wrong.exists()
    failures = [(source, 'missing-layer', 'missing', 'missing'),
                (root / 'legacy.blend', 'legacy-check', 'Ink', 'Legacy geometry toon'),
                (root / 'external.blend', 'external-check', 'Ink', 'self-contained author sources')]
    for file, job_name, layer, expected_error in failures:
        job = root / job_name
        res = inspect(file, job, sha(file), layer=layer)
        assert res.returncode and not (job / 'workbench.json').exists() and not (job / 'toon-author.json').exists()
        assert expected_error in (job / 'blender.stderr').read_text()
    assert sha(source) == original
    print('PASS saved author setting, fingerprints, immutable source, and wrong SHA/layer/legacy/external refusals')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('blender', 'stage', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    run(args.blender.resolve(strict=True), args.stage.resolve(strict=True), args.output.resolve())
