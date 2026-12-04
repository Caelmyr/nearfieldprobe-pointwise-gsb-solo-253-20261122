#!/usr/bin/env python3
"""Master replayable pipeline for the guarded-spectrum work order.

Reads the 11 original ZIPs + work card from data/guarded-spectrum-inputs,
runs the canonical guarded analysis (nearfieldprobe.guarded), and writes all
data-supported receipts, grid domains and the Chinese master report into
/workspace/analysis/out. Deterministic; rerun with:

    python3 /workspace/analysis/scripts/master_pipeline.py
"""
import csv
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, "/workspace")
from nearfieldprobe import guarded  # noqa: E402
from nearfieldprobe.operations import _jsonable  # noqa: E402

DATA = Path("/workspace/data/guarded-spectrum-inputs")
OUT = Path("/workspace/analysis/out")
(OUT / "domains").mkdir(parents=True, exist_ok=True)

PAIRS = [
    ("run-calibration", "run-11", "run-12", {"signed_zone": "left", "selected_k": [1.67, -1.01]}),
    ("bridge-install-2x", "bridge-21", "bridge-22", {"signed_zone": "left", "selected_k": [1.67, -1.01]}),
    ("bridge-install-6x", "bridge-61", "bridge-62", {"signed_zone": "right", "selected_k": [2.21, -1.09]}),
]
RATED = ["rated-21", "rated-22", "rated-23", "rated-61", "rated-62", "rated-63"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_domain_csv(path, domain):
    rg_l = np.asarray(domain["per_zone"]["left"]["guard_residual_fraction"])
    rm_l = np.asarray(domain["per_zone"]["left"]["material_retention_fraction"])
    ok_l = np.asarray(domain["per_zone"]["left"]["deliverable"])
    rg_r = np.asarray(domain["per_zone"]["right"]["guard_residual_fraction"])
    rm_r = np.asarray(domain["per_zone"]["right"]["material_retention_fraction"])
    ok_r = np.asarray(domain["per_zone"]["right"]["deliverable"])
    allp = np.asarray(domain["all_zones_deliverable"])
    re = domain["grid_real"]
    im = domain["grid_imag"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["k_real", "k_imag",
                    "left_guard_residual_fraction", "left_material_retention_fraction", "left_deliverable",
                    "right_guard_residual_fraction", "right_material_retention_fraction", "right_deliverable",
                    "shared_all_zones_deliverable"])
        for ii, kv in enumerate(im):
            for jj, kr in enumerate(re):
                w.writerow([f"{kr:.2f}", f"{kv:.2f}",
                            f"{rg_l[ii, jj]:.6f}", f"{rm_l[ii, jj]:.6f}", int(bool(ok_l[ii, jj])),
                            f"{rg_r[ii, jj]:.6f}", f"{rm_r[ii, jj]:.6f}", int(bool(ok_r[ii, jj])),
                            int(bool(allp[ii, jj]))])


def main():
    t0 = time.time()
    card = guarded.load_card(DATA / "work-card.json")
    input_hashes = {p.name: sha256_file(p) for p in sorted(DATA.glob("*.zip"))}
    input_hashes["work-card.json"] = sha256_file(DATA / "work-card.json")

    pair_results = {}
    param_rows = []
    for label, na, nb, sign in PAIRS:
        print(f"[pair] {label}: {na} + {nb}", flush=True)
        ca, cb = guarded.load_capture(DATA / f"{na}.zip"), guarded.load_capture(DATA / f"{nb}.zip")
        receipt, domain, zone_fits = guarded.analyze_guard_pair(
            ca, cb, card=card, bootstrap=0,
            signed_zone=sign["signed_zone"], selected_k=sign["selected_k"],
            pair_label=label)
        # Bootstrap uncertainty for the run calibration pair only (polish refits).
        if label == "run-calibration":
            boot = {}
            for z in guarded.ZONE_ORDER:
                _, cell_a = guarded.zone_cell_spectra(ca, z)
                _, cell_b = guarded.zone_cell_spectra(cb, z)
                base, ci, n_ok = guarded.bootstrap_zone_fit(
                    cell_a, cell_b, guarded.angle_deg(ca), guarded.angle_deg(cb), z, n_boot=48)
                boot[z] = {"ci": ci, "replicates_ok": n_ok}
            receipt["bootstrap"] = boot
        pair_results[label] = receipt
        write_domain_csv(OUT / "domains" / f"k_domain_{label}.csv", domain)
        for z in guarded.ZONE_ORDER:
            f = zone_fits[z]
            p = f["params"]; se = f["params_se"]
            param_rows.append({
                "pair": label, "zone": z,
                "G_uS": round(p["G_uS"], 4), "G_se": round(se["G_uS"], 4),
                "Cinf_fF": round(p["Cinf_fF"], 4), "Cinf_se": round(se["Cinf_fF"], 4),
                "Cm_material_fF": round(p["Cm_fF"], 4), "Cm_se": round(se["Cm_fF"], 4),
                "tau_material_ns": round(p["tau_m_ns"], 5), "tau_m_se": round(se["tau_m_ns"], 5),
                "Cf_guard_fF": round(p["Cf_fF"], 4), "Cf_se": round(se["Cf_fF"], 4),
                "tau_f_guard_ns": round(p["tau_f_ns"], 5), "tau_f_se": round(se["tau_f_ns"], 5),
                "fit_rms_uS": round(f["rms_component_uS"], 4),
                "pass_angles_deg": ";".join(str(x) for x in f["pass_angles_deg"]),
                "couplings": ";".join(f"{x:.4f}" for x in f["couplings"]),
            })

    print("[rated] six independent packages x two zones", flush=True)
    rated_results = {}
    for name in RATED:
        cap = guarded.load_capture(DATA / f"{name}.zip")
        rated_results[name] = {z: guarded.rated_bias_check(cap, zone=z, card=card)
                               for z in guarded.ZONE_ORDER}

    master = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "engine": guarded.ENGINE,
        "work_card": card,
        "input_sha256": input_hashes,
        "pairs": _jsonable(pair_results),
        "rated": _jsonable(rated_results),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT / "master_results.json").write_text(
        json.dumps(master, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")

    with (OUT / "branch_parameters.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(param_rows[0].keys()))
        writer.writeheader()
        writer.writerows(param_rows)

    with (OUT / "rated_bias_results.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["package", "registered_k", "zone", "status", "decision",
                         "bias_verified", "paired_origins", "gap_diff_max_um",
                         "median_delta_G_5ghz_uS", "mad_uS",
                         "cal_only_median_uS", "limit_uS",
                         "rising_actual_V", "rising_prior_V",
                         "falling_actual_V", "falling_prior_V"])
        for name in RATED:
            reg_k = rated_results[name]["left"].get("coefficient_register")
            rc = rated_results[name]["left"].get("rated_control_readings", [])
            rb = {r.get("sweep"): r for r in rc}
            rr = rb.get("rated-rising", {}); rf = rb.get("rated-falling", {})
            for z in guarded.ZONE_ORDER:
                r = rated_results[name][z]
                writer.writerow([name, json.dumps(reg_k) if reg_k else "", z,
                                 r["status"], r["decision"], r["bias_verified_against_card"],
                                 r["paired_origins"], r.get("gap_diff_max_um"),
                                 r.get("signed_delta_median_uS"), r.get("signed_delta_mad_uS"),
                                 r.get("calibrated_admittance_only_delta_median_uS"),
                                 r["median_limit_uS"],
                                 rr.get("actual_bias_V"), rr.get("prior_bias_V"),
                                 rf.get("actual_bias_V"), rf.get("prior_bias_V")])

    manifest = {
        "pipeline": "analysis/scripts/master_pipeline.py",
        "core_module": "nearfieldprobe/guarded.py",
        "python": sys.version.split()[0],
        "generated_at_utc": master["generated_at_utc"],
        "inputs_sha256": input_hashes,
        "outputs": {},
        "rerun": "python3 /workspace/analysis/scripts/master_pipeline.py",
    }
    for out_name in ["master_results.json", "branch_parameters.csv", "rated_bias_results.csv",
                     "MASTER-REPORT.md"] + [f"domains/{p.name}" for p in sorted((OUT / "domains").glob("*.csv"))]:
        p = OUT / out_name
        if p.exists():
            manifest["outputs"][out_name] = sha256_file(p)
    (OUT / "replay_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[done] {time.time()-t0:.1f}s; outputs in {OUT}", flush=True)


if __name__ == "__main__":
    main()
