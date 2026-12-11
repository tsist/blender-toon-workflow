"""Linux packaging overlay: keep the original distribution byte-identical."""
import hashlib
TARGET = 'toon_viewport_preview/vector_output.py'
BEFORE = 'f100aab81828b480290077bda28b56c6b8d283333b5462f1cc90ef156734c32a'
AFTER = '7d6a81febd51e5e336907e3327b59b7d74a0d85bd6f5668980d5219b97607acc'


def qualify(data):
    if hashlib.sha256(data).hexdigest() != BEFORE:
        raise ValueError('Vector source differs from the qualified baseline')
    before = b'            current_min = float(np.min(offsets))'
    newline = b'\r\n' if b'\r\n' in data else b'\n'
    after = newline.join((b'            # A legal empty source layer contributes no extrema.',
                          b'            if not offsets.size:', b'                continue', before))
    result = data.replace(before, after, 1)
    if hashlib.sha256(result).hexdigest() != AFTER:
        raise ValueError('Unexpected Linux vector transform')
    return result
