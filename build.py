"""Build a deterministic Blender 5.3 Extension ZIP from the public manifest."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent / "toon_workflow"
    manifest = (root / "bundle.json").read_bytes()
    payload = {"bundle.json": manifest}
    for name, expected in json.loads(manifest)["files"].items():
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts or relative.as_posix() != name or "\\" in name:
            raise ValueError(f"Invalid source path: {name}")
        data = (root / relative).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Source SHA-256 differs: {name}")
        payload[name] = data
    with ZipFile(args.output, "x") as archive:
        for name, data in sorted(payload.items()):
            archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
    with ZipFile(args.output) as archive:
        if archive.testzip() or any(archive.read(name) != data for name, data in payload.items()):
            raise RuntimeError("Archive readback failed")
    print(hashlib.sha256(args.output.read_bytes()).hexdigest(), args.output)


if __name__ == "__main__":
    main()
