#!/usr/bin/env python3
"""Explore all guarded pairs / passes / rated packages with guarded_core."""
import sys, json
sys.path.insert(0, "/workspace/analysis/scripts")
import numpy as np
import guarded_core as gc


def fit_pair(n1, n2, n_tau=61):
    c1, c2 = gc.load_capture(n1), gc.load_capture(n2)
    a1, a2 = gc.angle_deg(c1), gc.angle_deg(c2)
    s1, s2 = gc.zone_spectra(c1), gc.zone_spectra(c2)
    fit = gc.fit_branches([(n1, a1, s1), (n2, a2, s2)], n_tau=n_tau)
    rep = gc.identifiability_report(fit)
    dom = gc.kernel_domain(fit)
    print(f"\n##### PAIR {n1}@{a1} + {n2}@{a2}")
    print(f"  G={fit.G_uS:.3f} Cinf={fit.Cinf_fF:.3f} Cm={fit.Cm_fF:.3f}@{fit.tau_m_ns:.5f} "
          f"Cf={fit.Cf_fF:.3f}@{fit.tau_f_ns:.5f}  RMS={fit.rms_uS:.3f} uS")
    print(f"  SE: " + " ".join(f"{n}={v:.4g}" for n, v in zip(
        ["G", "Cinf", "Cm", "tau_m", "Cf", "tau_f"], fit.params_se)))
    print(f"  shape ratios km={rep['shape_ratio_material_8_over_2p5']} "
          f"kf={rep['shape_ratio_guard_8_over_2p5']} dist={rep['shape_ratio_distance']:.3f} "
          f"swap_risk={rep['branch_swap_risk']}")
    print(f"  domain counts: {dom['counts']} chosen={dom['chosen_k']} mode={dom['chosen_mode']} "
          f"rg={dom['chosen_rg']:.4f} rm={dom['chosen_rm']:.4f}")
    reg = c1.info.get("bridge_register")
    if reg:
        kreg = complex(*reg["coefficient"])
        rg, rm = gc.kernel_metrics(kreg, fit)
        print(f"  REGISTERED k={reg['coefficient']}: rg={rg:.4f} (lim .04) rm={rm:.4f} (lim .10) "
              f"-> guard_pass={rg<=.04} mat_pass={rm>=.10}")
    rows = gc.zone_kernel_sheet(fit, complex(*(reg["coefficient"])) if reg else complex(*dom["chosen_k"]),
                               {n1: a1, n2: a2})
    for r in rows:
        print(f"    sheet {r['pass']} {r['zone']:5s} eta={r['eta_guard']:.3f} "
              f"g8={r['guard_8ghz_amplitude_uS']:7.2f} resid={r['guard_T_residual_abs_uS']:6.3f} "
              f"rg={r['guard_residual_fraction']:.4f} m8={r['material_8ghz_relaxation_amplitude_uS']:7.2f} "
              f"mret={r['material_T_retained_abs_uS']:7.2f} rm={r['material_retention_fraction']:.4f} "
              f"deliv={r['deliverable']}")
    return fit, rep, dom


def fit_single(name, n_tau=61):
    c = gc.load_capture(name)
    a = gc.angle_deg(c)
    s = gc.zone_spectra(c)
    fit = gc.fit_one_pass(name, a, s, n_tau=n_tau)
    rep = gc.identifiability_report(fit)
    print(f"\n##### SINGLE {name}@{a}")
    print(f"  G={fit.G_uS:.3f} Cinf={fit.Cinf_fF:.3f} Cm={fit.Cm_fF:.3f}@{fit.tau_m_ns:.5f} "
          f"Cf={fit.Cf_fF:.3f}@{fit.tau_f_ns:.5f}  RMS={fit.rms_uS:.3f}")
    print(f"  km={rep['shape_ratio_material_8_over_2p5']} kf={rep['shape_ratio_guard_8_over_2p5']} "
          f"dist={rep['shape_ratio_distance']:.3f} swap_risk={rep['branch_swap_risk']}")
    return fit


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("all", "runs"):
        fit_pair("run-11", "run-12", n_tau=81)
        fit_single("run-11")
        fit_single("run-12")
    if what in ("all", "bridges"):
        fit_pair("bridge-21", "bridge-22", n_tau=81)
        fit_pair("bridge-61", "bridge-62", n_tau=81)
    if what in ("all", "rated"):
        for name in ["rated-21", "rated-22", "rated-23", "rated-61", "rated-62", "rated-63"]:
            for z in ("left", "right"):
                r = gc.rated_bias_check(gc.load_capture(name), zone=z)
                d = r["signed_delta_conductance_uS"]
                print(f"RATED {name} {z:5s} status={r['status']:8s} pairs={r['paired_origins']:2d} "
                      f"med_dG={d['median']:8.3f} uS mad={d['mad']:6.3f} "
                      f"calonly={r['calibrated_admittance_only_delta_median_uS']:8.3f} "
                      f"gapdmax={r['gap_diff_max_um']} bias_ok={r['bias_verified_against_card']} "
                      f"k={r['coefficient_register']}")
                print(f"   -> {r['decision']}")
