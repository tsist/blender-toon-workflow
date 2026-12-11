# SPDX-License-Identifier: GPL-3.0-or-later
"""Check the source-built ELF's public exports and a real two-segment chain; never open the Windows DLL."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import re
import subprocess

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("so", type=Path)
    args = ap.parse_args()
    so = args.so.resolve(strict=True)
    root = Path(__file__).resolve().parents[1]
    dll = root / "toon_workflow/toon_viewport_preview/_native_runtime/bin/toon_outline_core.dll"
    pe = subprocess.check_output(["objdump", "-p", str(dll)], text=True)
    # GNU binutils has two export-table text layouts. Both list public names
    # after a bracketed ordinal. Restrict parsing to the named export table.
    table = pe.split("[Ordinal/Name Pointer] Table", 1)[1].split("\n\n", 1)[0]
    expected = set(re.findall(r"^\s*\[\s*\d+\]\s+(?:\+base\[\s*\d+\]\s+[0-9a-fA-F]+\s+)?([A-Za-z_]\w*)\s*$", table, re.M))
    if "walk_boundary" not in expected or "core_cancel_create" not in expected:
        raise RuntimeError("Could not read the bundled Windows public export table")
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
