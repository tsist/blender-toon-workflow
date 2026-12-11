from pathlib import Path


def native_library():
    return Path(__file__).parent/'bin/toon_outline_core.dll'
