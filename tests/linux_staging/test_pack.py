# SPDX-License-Identifier: GPL-3.0-or-later
import importlib.util
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import os
import tempfile
import unittest
from zipfile import ZipFile

tool = Path(__file__).resolve().parents[2] / 'linux_staging' / 'build_candidate.py'
spec = importlib.util.spec_from_file_location('toon_linux_staging_build', tool)
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)


class StageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stock = Path(os.environ['TOON_TEST_STOCK']).read_bytes()
        cls.elf = Path(os.environ['TOON_TEST_ELF']).read_bytes()
        cls.overlay = tool.with_name('overlays')

    def test_guard_and_inventory(self):
        output = build.assemble(self.stock, self.elf, self.overlay)
        with ZipFile(BytesIO(output)) as z, ZipFile(BytesIO(self.stock)) as original:
            for n in ['__init__.py', '_bundle_closure.py', '_bundle_fileguard.py',
                      'toon_viewport_preview/_candidate_runtime.py']:
                self.assertEqual(z.read(n), original.read(n))
            manifest = json.loads(z.read('bundle.json'))['files']
            self.assertEqual(manifest, {n: sha256(z.read(n)).hexdigest() for n in z.namelist() if n != 'bundle.json'})
            self.assertEqual([n for n in z.namelist() if n.endswith(('.so', '.dll', '.whl'))],
                             [build.RUNTIME + build.SO])
            self.assertFalse(json.loads(z.read(build.PROFILE))['platform_candidate']['ready_for_activation'])

    def test_reject_wrong_source(self):
        with self.assertRaisesRegex(ValueError, 'input Windows'):
            build.assemble(self.stock + b'!', self.elf, self.overlay)

    def test_reject_wrong_core(self):
        with self.assertRaisesRegex(ValueError, 'core binary'):
            build.assemble(self.stock, self.elf + b'!', self.overlay)

    def test_reject_wrong_overlay(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in build.OVERLAYS:
                dest = root / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes((self.overlay / name).read_bytes() + b'\n')
            with self.assertRaisesRegex(ValueError, 'output identity'):
                build.assemble(self.stock, self.elf, root)


if __name__ == '__main__':
    unittest.main()
