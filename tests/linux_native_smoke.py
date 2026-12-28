# SPDX-License-Identifier: GPL-3.0-or-later
"""Check the source-built ELF's public exports and a real two-segment chain; use the frozen Linux ABI."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import subprocess

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("so", type=Path)
    args = ap.parse_args()
    so = args.so.resolve(strict=True)
    root = Path(__file__).resolve().parents[1]
    # Frozen public names from the 1.5.1 Windows library. Subsequent
    # Windows-only additions do not change the standalone Linux target.
    expected = set((root / "tests/linux_native_exports.txt").read_text("ascii").splitlines())
    if len(expected) != 129 or not {"walk_boundary", "core_cancel_create"} <= expected:
        raise RuntimeError("Invalid Linux export baseline")
    nm = subprocess.check_output(["nm", "-D", "--defined-only", str(so)], text=True)
    actual = {line.split()[-1] for line in nm.splitlines() if line.strip()}
    if expected - actual:
        raise RuntimeError("Missing native exports: " + ", ".join(sorted(expected-actual)))
    lib = ct.CDLL(str(so))
    index = ct.c_int32
    ptr = ct.POINTER(index)
    callback = ct.CFUNCTYPE(ct.c_int)
    lib.native_chain_abi.argtypes, lib.native_chain_abi.restype = [], ct.c_uint32
    if lib.native_chain_abi() != 1:
        raise RuntimeError("Unexpected chain ABI")
    walk = lib.walk_boundary
    walk.argtypes = [ptr, ptr, index, index, ptr, ptr, ptr, ptr, callback]
    walk.restype = index
    ends, rank = (index*4)(0, 1, 1, 2), (index*2)(0, 1)
    steps, offsets, terminals, degrees = (index*2)(), (index*3)(), (index*4)(), (index*3)()
    args = [ends, rank, 2, 3, steps, offsets, terminals, degrees]
    chains = walk(*args, callback(lambda: 0))
    result = (chains, steps[:], offsets[:chains+1], terminals[:2*chains], degrees[:])
    if result != (1, [0, 2], [0, 2], [0, 2], [1, 2, 1]):
        raise RuntimeError(f"Wrong chain result: {result!r}")
    if walk(*args, callback(lambda: 1)) != -1:
        raise RuntimeError("Cancelled walk did not report cancellation")
    print(json.dumps({"public_export_count":len(expected), "chain":result, "cancelled":True}))

if __name__ == "__main__":
    main()
