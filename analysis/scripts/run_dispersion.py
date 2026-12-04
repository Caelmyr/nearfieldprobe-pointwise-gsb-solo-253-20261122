#!/usr/bin/env python3
"""Run the original workbench dispersion entry on the guarded zones."""
import sys, json
sys.path.insert(0, "/workspace")
sys.path.insert(0, "/workspace/analysis/scripts")
import numpy as np
from nearfieldprobe import operations
import guarded_core as gc

ROIS = {"left": {"roi": [19, 16, 24, 22], "point": [21, 19]},
        "right": {"roi": [41, 24, 47, 29], "point": [44, 26]}}

for name in ["run-11", "run-12", "bridge-21", "bridge-22", "bridge-61", "bridge-62"]:
    cap = gc.load_capture(name)
    print("=" * 100)
    print(name, "theta", gc.angle_deg(cap))
    for z, cfg in ROIS.items():
        try:
            res = operations.measure("dispersion", cap, {"roi": cfg["roi"],
                                                         "point": cfg["point"],
                                                         "witness_frequency_ghz": 5.0})
        except Exception as e:
            print(f"  {z}: OPERATION FAILED: {type(e).__name__}: {e}")
            continue
        s = res.summary
        pub = {k: v for k, v in s.items() if k not in ("original_frequency_profile",
                                                        "acquisition_provenance",
                                                        "native_roi")}
        print(f"  --- zone {z} roi={cfg['roi']} point={cfg['point']}")
        print("  ", json.dumps(pub, ensure_ascii=False, default=str)[:1400])
        # layer statistics for selected-relaxation-time
        for layer in res.layers:
            if layer.identity == "selected-relaxation-time":
                vals = layer.values[layer.valid]
                if len(vals):
                    q = np.quantile(vals, [0, .25, .5, .75, 1])
                    print(f"      tau layer valid={len(vals)} quantiles={np.round(q,5)}")
            if layer.identity == "dispersive-support":
                print(f"      dispersive-support pixels={int(layer.valid.sum())} "
                      f"values unique={np.unique(layer.values[layer.valid])[:5]}")
        prof = s.get("original_frequency_profile", [])
        if prof:
            # point at zone centre
            print("      profile point:", json.dumps(prof, ensure_ascii=False, default=str)[:600])
