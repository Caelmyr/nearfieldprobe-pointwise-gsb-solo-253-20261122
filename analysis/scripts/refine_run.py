#!/usr/bin/env python3
"""Refined per-zone two-pass fits for the run calibration pair."""
import sys, json
sys.path.insert(0, "/workspace/analysis/scripts")
import numpy as np
import guarded_core as gc

card = gc.load_card()
c11 = gc.load_capture("run-11"); c12 = gc.load_capture("run-12")
a11, a12 = gc.angle_deg(c11), gc.angle_deg(c12)
print("angles", a11, a12)
zone_fits = {}
for z in ("left", "right"):
    coords11, cell11 = gc.zone_cell_spectra(c11, z)
    coords12, cell12 = gc.zone_cell_spectra(c12, z)
    print(f"\n=== zone {z}: cells run11={cell11.shape[0]} run12={cell12.shape[0]} "
          f"coords equal={coords11 == coords12}")
    base, ci, nb = gc.bootstrap_zone_pair(cell11, cell12, a11, a12, z, n_boot=60)
    zone_fits[z] = base
    print(f" point: G={base.G_uS:.4f} Cinf={base.Cinf_fF:.4f} "
          f"Cm={base.Cm_fF:.4f} tau_m={base.tau_m_ns:.5f} "
          f"Cf={base.Cf_fF:.4f} tau_f={base.tau_f_ns:.5f} RMS={base.rms_uS:.4f}")
    print(" SE(J):", dict(zip(["G","Cinf","Cm","tau_m","Cf","tau_f"],
                             [round(v,5) if v else None for v in base.params_se])))
    print(" bootstrap CI:", json.dumps(ci, indent=0))
    _, Dm, Df = base.branches()
    k0f = Df[4]/Df[0]; k0m = Dm[4]/Dm[0]
    kg = gc.snap_writable_k(k0f, card)
    print(f" guard zero continuous k=({k0f.real:.5f},{k0f.imag:.5f}) grid={[kg.real,kg.imag]}")
    print(f" material shape k=({k0m.real:.5f},{k0m.imag:.5f})")
    for kk in ([kg.real, kg.imag], [1.67,-1.01], [2.21,-1.09]):
        rg, rm = gc.kernel_metrics(complex(*kk), base)
        print(f"   k={kk}: rg={rg:.5f} rm={rm:.5f}")

dom = gc.combined_domain(zone_fits, card)
print("\n=== combined domain counts:", dom["counts"])
print(" candidates:", json.dumps(dom["zone_guard_zero_candidates"], indent=1))
# intersection check
ap = np.array(dom["all_zones_deliverable"])
print(" shared all-zone pass grid points:", int(ap.sum()))
# At k=[1.67,-1.01] and [2.21,-1.09] full per-zone fractions from combined surfaces
for kk in ([1.67,-1.01],[2.21,-1.09]):
    ir = dom["grid_imag"].index(kk[1]); ic = dom["grid_real"].index(kk[0])
    for z in ("left","right"):
        pz = dom["per_zone"][z]
        print(f" k={kk} {z}: rg={pz['guard_residual_fraction'][ir][ic]:.4f} "
              f"rm={pz['material_retention_fraction'][ir][ic]:.4f} "
              f"deliv={pz['deliverable'][ir][ic]}")
