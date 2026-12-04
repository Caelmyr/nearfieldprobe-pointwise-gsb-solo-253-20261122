#!/usr/bin/env python3
"""Rated package pairing results for all six packages, with mask diagnostics."""
import sys, json
sys.path.insert(0, "/workspace/analysis/scripts")
import numpy as np
import guarded_core as gc

names = ["rated-21", "rated-22", "rated-23", "rated-61", "rated-62", "rated-63"]
out = {}
for name in names:
    cap = gc.load_capture(name)
    out[name] = {}
    print("=" * 90)
    print(name, "k=", cap.info.get("bridge_register", {}).get("coefficient"),
          "rated_control=", cap.info.get("rated_control", {}).get("readings"))
    # raw support / valid mask diagnostics at 5 GHz for sweeps 0,1
    from nearfieldprobe import materials as M
    stack = M.open_stack(cap, {}, frequency=5.0)
    fi = stack.frequency_index
    raw_sup = cap.array("support")[fi]
    for z in ("left", "right"):
        r = gc.rated_bias_check(cap, zone=z)
        d = r.get("signed_delta_conductance_uS", {})
        med = d.get("median")
        print(f"  {z:5s} status={r['status']:8s} pairs={r['paired_origins']:2d} "
              f"med={med if med is None else round(med,3)} "
              f"mad={d.get('mad') if d.get('mad') is None else round(d['mad'],3)} "
              f"calonly={r.get('calibrated_admittance_only_delta_median_uS') and round(r['calibrated_admittance_only_delta_median_uS'],3)} "
              f"gapdmax={r.get('gap_diff_max_um')} bias_ok={r['bias_verified_against_card']}")
        if r["status"] == "pending":
            print("    reason:", r.get("reason"))
        # mask component counts inside zone
        zm = gc.zone_mask(cap.shape, z)
        s0, s1 = raw_sup[0], raw_sup[1]
        v0, v1 = stack.valid[0], stack.valid[1]
        g0, g1 = stack.gap_um[0], stack.gap_um[1]
        print(f"    zone cells={int(zm.sum())} rawSup0={int((zm&s0).sum())} rawSup1={int((zm&s1).sum())} "
              f"valid0={int((zm&v0).sum())} valid1={int((zm&v1).sum())} "
              f"gap0 range=({np.nanmin(g0[zm]):.4f},{np.nanmax(g0[zm]):.4f}) "
              f"gap1 range=({np.nanmin(g1[zm]):.4f},{np.nanmax(g1[zm]):.4f}) "
              f"|dg|max={np.nanmax(np.abs(g0[zm]-g1[zm])):.6f}")
        out[name][z] = r
Path = __import__("pathlib").Path
Path("/workspace/analysis/out_rated.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str))
print("\nsaved /workspace/analysis/out_rated.json")
