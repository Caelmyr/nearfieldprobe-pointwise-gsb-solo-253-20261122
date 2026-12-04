#!/usr/bin/env python3
"""Dump per-capture per-frequency end-load + approach calibration receipts."""
import csv, json, sys
from pathlib import Path
sys.path.insert(0, "/workspace/analysis/scripts")
import guarded_core as gc  # exploration core with calibration_diagnostics

OUT = Path("/workspace/analysis/out")
names = ["run-11", "run-12", "bridge-21", "bridge-22", "bridge-61", "bridge-62",
         "rated-21", "rated-22", "rated-23", "rated-61", "rated-62", "rated-63"]
rows = []
all_diag = {}
for name in names:
    cap = gc.load_capture(name)
    diag = gc.calibration_diagnostics(cap)
    all_diag[name] = diag
    for d in diag:
        rows.append({
            "capture": name, "angle_deg": cap.info["guard_angle"]["reading_deg"],
            "frequency_ghz": d["frequency_ghz"],
            "port_witness_max_abs_gamma_error": d["witness_max_abs_gamma_error"],
            "port_witness_pass": d["witness_pass"],
            "port_condition_number": d["condition_number"],
            "port_training_rms": d["reference_rms"],
            "approach_scale": d["approach_scale"],
            "approach_decay_um": d["approach_decay_um"],
            "approach_stray_re_uS": d["approach_stray_uS"][0],
            "approach_stray_im_uS": d["approach_stray_uS"][1],
            "approach_rms_uS": d["approach_rms_uS"],
            "approach_witness_max_error_uS": d["approach_witness_max_error_uS"],
            "approach_witness_pass": d["approach_witness_pass"],
            "approach_training_points": d["approach_training_points"],
        })
with (OUT / "calibration_receipts.csv").open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
(OUT / "calibration_receipts.json").write_text(json.dumps(all_diag, ensure_ascii=False, indent=1))
n_port_fail = sum(1 for r in rows if not r["port_witness_pass"])
n_app_fail = sum(1 for r in rows if not r["approach_witness_pass"])
print(f"calibration rows={len(rows)} port_witness_fail={n_port_fail} approach_witness_fail={n_app_fail}")
print("worst port witness error:", max(r["port_witness_max_abs_gamma_error"] for r in rows))
print("worst approach witness error uS:", max(r["approach_witness_max_error_uS"] for r in rows))
