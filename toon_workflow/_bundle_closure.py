# SPDX-License-Identifier: GPL-3.0-or-later
"""Expand the existing bundle pin into the real files to verify and hold."""

import hashlib
import json
from contextlib import ExitStack
from pathlib import Path, PurePosixPath
import re
import stat


MANIFEST = 'bundle.json'
_MAX_BYTES = 2*1024*1024
_MAX_MEMBERS = 1024
_SHA = re.compile('[0-9a-f]{64}')


def _ordinary(path, *, directory=False):
    info = path.lstat()
    if (stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0)&0x400
            or not (stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode))):
        raise ValueError(f'Invalid ordinary bundle path: {path}')


def _checked_root(root):
    root = Path(root).absolute()
    for path in (*reversed(root.parents), root):
        _ordinary(path, directory=True)
    return root


def _ordinary_members(root, name, known_dirs):
    relative = PurePosixPath(name)
    if (not relative.parts or relative.is_absolute() or relative.as_posix() != name or '..' in relative.parts
            or '\\' in name or ':' in name or any(part.endswith(('.', ' ')) for part in relative.parts)):
        raise ValueError(f'Invalid relative bundle member: {name}')
    directory = root
    for node in relative.parts[:-1]:
        directory /= node
        if directory not in known_dirs:
            _ordinary(directory, directory=True)
            known_dirs.add(directory)
    path = directory/relative.name
    _ordinary(path)
    return path


def _unique(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError('Duplicate bundle manifest key')
    return value


def _manifest(raw):
    value = json.loads(raw, object_pairs_hook=_unique)
    if type(value) is not dict or value.get('schema') != 'toon-unified-bundle.v1':
        raise ValueError('Invalid Toon bundle schema')
    members = value.get('files')
    if type(members) is not dict or not 1 <= len(members) <= _MAX_MEMBERS:
        raise ValueError('Invalid Toon bundle file inventory')
    keys = {name.casefold() for name in members}
    if (MANIFEST in keys or len(keys) != len(members)
            or any(type(sha) is not str or not _SHA.fullmatch(sha) for sha in members.values())
            or not {'__init__.py', '_bundle_closure.py', '_bundle_fileguard.py'}.issubset(members)):
        raise ValueError('Invalid Toon bundle member bindings')
    return value


def _check(root, manifest_bytes, read_hash, expected=None):
    if len(manifest_bytes) > _MAX_BYTES:
        raise ValueError('Toon bundle manifest exceeds its file budget')
    pinned = hashlib.sha256(manifest_bytes).hexdigest()
    if expected is not None and expected != pinned:
        raise ValueError('Toon workflow implementation inventory changed')
    manifest = _manifest(manifest_bytes)
    members = {MANIFEST: pinned}
    known_dirs = {root}
    for name, sha in manifest['files'].items():
        path = _ordinary_members(root, name, known_dirs)
        if read_hash(path) != sha:
            raise ValueError(f'Toon bundle member changed: {name}')
        members[name] = sha
    return members


def bundle_members(root, expected=None):
    """Return a checked member inventory for CPU discovery and runner admission."""
    root = _checked_root(root)
    manifest = root/MANIFEST
    _ordinary(manifest)
    with manifest.open('rb') as stream:
        raw = stream.read(_MAX_BYTES+1)

    def digest(path):
        with path.open('rb') as stream:
            return hashlib.file_digest(stream, 'sha256').hexdigest()

    return _check(root, raw, digest, expected)


def hold_bundle(root, stack, expected=None, *, file_guard=None):
    """Pin all verified package files for the lifetime of the supplied scope."""
    if file_guard is None:
        from ._bundle_fileguard import FileGuard as file_guard
    root = _checked_root(root)
    manifest = root/MANIFEST
    _ordinary(manifest)
    with ExitStack() as provisional:
        guard = provisional.enter_context(file_guard(manifest))
        if guard.size > _MAX_BYTES:
            raise ValueError('Toon bundle manifest exceeds its file budget')
        raw = b''.join(guard.chunks())

        def digest(path):
            return provisional.enter_context(file_guard(path)).sha256()

        members = _check(root, raw, digest, expected)
        stack.enter_context(provisional.pop_all())
        return members
