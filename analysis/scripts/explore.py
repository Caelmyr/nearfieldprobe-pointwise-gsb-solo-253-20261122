#!/usr/bin/env python3
"""Explore guarded-spectrum captures through the workbench parser."""
import sys, json
from pathlib import Path
import numpy as np

sys.path.insert(0, "/workspace")
from nearfieldprobe.native import parse_capture  # noqa: E402

ROOT = Path("/workspace/data/guarded-spectrum-inputs")


def load(name):
    raw = (ROOT / f"{name}.zip").read_bytes()
    cap = parse_capture(raw)
    return cap


def show(name):
    cap = load(name)
    f = cap.fields
    print("=" * 78)
    print(name, "| shape H,W =", cap.shape, "| freqs", cap.frequencies,
          "| sweeps", cap.sweeps)
    for key in ("raw", "support", "lift", "height", "height_support",
                "scan_times", "sweep_height", "trace_coupon",
                "standard_known", "standard_raw", "standard_support",
                "coupling_known", "coupling_raw", "coupling_support",
                "coupling_gap_um", "landmark", "landmark_support"):
        a = f.get(key)
        if a is None:
            continue
        if a.dtype.kind == "b":
            print(f"  {key:20s} bool {a.shape} support={int(a.sum())}/{a.size}")
        elif a.dtype.kind == "c":
            print(f"  {key:20s} cplx {a.shape} abs[{np.abs(a).min():.4g},"
                  f"{np.abs(a).max():.4g}] mean|.|={np.abs(a).mean():.4g}")
        else:
            print(f"  {key:20s} {a.dtype} {a.shape} min={np.nanmin(a):.5g} "
                  f"max={np.nanmax(a):.5g} median={np.nanmedian(a):.5g}")
    gap = cap.gap(0)
    print("  gap(sweep0) median:", float(np.median(gap[cap.array('height_support')])),
          "range", float(np.nanmin(gap)), float(np.nanmax(gap)))
    print("  sweep_height nominal:", f["sweep_height"])
    print("  coupling_gap_um:", f["coupling_gap_um"])
    print("  standard labels:", cap.standards.names, "held:", cap.standards.held)
    # per-sweep support counts at freq index 2 (5 GHz)
    sup = f["support"][2]
    print("  support @5GHz per sweep:", [int(sup[s].sum()) for s in range(cap.count)])
    sup0 = f["support"][0]
    print("  support @2.5GHz per sweep:", [int(sup0[s].sum()) for s in range(cap.count)])
    return cap


if __name__ == "__main__":
    for name in sys.argv[1:] or ["run-11"]:
        show(name)
