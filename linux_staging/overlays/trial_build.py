from pathlib import Path

from .lifecycle.platform_loader import platform_tag


def native_library():
    name = {
        'windows-x64': 'toon_outline_core.dll',
        'linux-x64': 'libtoon_outline_core.so',
    }[platform_tag()]
    return Path(__file__).parent / 'bin' / name
