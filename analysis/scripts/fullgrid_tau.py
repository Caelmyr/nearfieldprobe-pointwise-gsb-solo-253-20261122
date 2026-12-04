#!/usr/bin/env python3
"""Full-grid dispersion tau maps and spatial structure."""
import sys
sys.path.insert(0, "/workspace")
sys.path.insert(0, "/workspace/analysis/scripts")
import numpy as np
from nearfieldprobe import operations
import guarded_core as gc

for name in ["run-11", "run-12"]:
    cap = gc.load_capture(name)
    res = operations.measure("dispersion", cap, {"witness_frequency_ghz": 5.0})
    print("=" * 100)
    print(name, "theta", gc.angle_deg(cap))
    for layer in res.layers:
        if layer.identity in ("selected-relaxation-time", "dispersive-support",
                             "observed-g-change", "held-dispersive-residual",
                             "held-simple-residual"):
            v = layer.values
            valid = layer.valid
            print(f" layer {layer.identity:32s} unit={layer.unit:10s} valid={int(valid.sum())}")
            if layer.identity == "selected-relaxation-time":
                vals = v[valid]
                # cluster unique rounded grid values
                uniq, cnt = np.unique(np.round(vals, 5), return_counts=True)
                order = np.argsort(-cnt)
                print("   tau clusters (tau_ns: count):",
                      [(float(u), int(c)) for u, c in zip(uniq[order][:12], cnt[order][:12])])
                # print coarse ascii map of tau clusters on grid
                tau_map = np.where(valid, np.round(v, 3), np.nan)
                # zone boxes markers
                for r0, r1, c0, c1, zname in [(16, 22, 19, 24, "L"), (24, 29, 41, 47, "R")]:
                    sub = tau_map[r0:r1, c0:c1]
                    print(f"   zone {zname} tau values: {np.unique(sub[np.isfinite(sub)])}")
            if layer.identity == "observed-g-change":
                g = v[valid]
                print(f"   observed G change 2.5->8: median={np.median(g):.2f} "
                      f"q05={np.quantile(g,.05):.2f} q95={np.quantile(g,.95):.2f}")
    # ascii tau map downsampled
    tau_layer = [l for l in res.layers if l.identity == "selected-relaxation-time"][0]
    tm = tau_layer.values; ok = tau_layer.valid
    grid = np.full(tm.shape, " .", dtype=object)
    vals = tm[ok]
    lo, hi = np.quantile(vals, [.05, .95]) if len(vals) else (0, 1)
    bins = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]
    idx = np.clip(((tm - lo) / max(hi - lo, 1e-9) * 9).astype(int), 0, 9)
    for r in range(tm.shape[0]):
        row = "".join(bins[idx[r, c]] if ok[r, c] else " ." for c in range(tm.shape[1]))
        if r % 2 == 0:
            print(f"  r{r:02d} {row}")
    print(f"  tau color scale lo={lo:.4f} hi={hi:.4f} (digits 0..9)")
    print("  zone L rows16-21 cols19-23; zone R rows24-28 cols41-46")
