#!/usr/bin/env python3
"""Bridge kernel domain for candidate branch tau landmarks and per-zone fits."""
import sys
sys.path.insert(0, "/workspace/analysis/scripts")
import numpy as np
import guarded_core as gc


def domain_summary(tag, tau_m, tau_f, Cm=5.0, Cf=13.0, G=9.0, Cinf=4.2):
    fit = gc.BranchFit(G, Cinf, Cm, tau_m, Cf, tau_f, rms_uS=0, rss=0, n_complex=20)
    dom = gc.kernel_domain(fit)
    c = dom["counts"]
    print(f"\n### {tag}: tau_m(material common)={tau_m} tau_f(guard weighted)={tau_f}")
    print(f"  grid counts: {c}")
    print(f"  continuous guard-zero k = {dom['guard_zero_kernel_continuous']}")
    print(f"  writable grid guard-zero = {dom['guard_zero_kernel_writable_grid']}")
    print(f"  chosen = {dom['chosen_k']} mode={dom['chosen_mode']} rg={dom['chosen_rg']:.5f} rm={dom['chosen_rm']:.5f}")
    # evaluate the two registered k's
    for kreg in ([1.67, -1.01], [2.21, -1.09],
                 dom["guard_zero_kernel_writable_grid"], dom["chosen_k"]):
        k = complex(*kreg)
        rg, rm = gc.kernel_metrics(k, fit)
        print(f"   k={kreg!s:16s} rg_guard={rg:7.4f}({'P' if rg<=.04 else 'F'}) "
              f"rm_material={rm:7.4f}({'P' if rm>=.10 else 'F'}) both={rg<=.04 and rm>=.10}")
    # best feasible grid k by max margins if any
    re = np.array(dom["grid_real"]); im = np.array(dom["grid_imag"])
    rg = np.array(dom["guard_residual_fraction"]); rm = np.array(dom["material_retention_fraction"])
    both = np.array(dom["both_ok"])
    if both.any():
        idx = np.argwhere(both)
        # choose point with largest min margin normalized
        best = None
        for ii, jj in idx:
            margin = min(0.04 - rg[ii, jj], rm[ii, jj] - 0.10)
            if best is None or margin > best[0]:
                best = (margin, re[jj], im[ii], rg[ii, jj], rm[ii, jj])
        print(f"  BEST feasible grid k=[{best[1]:.2f},{best[2]:.2f}] minmargin={best[0]:.4f} "
              f"rg={best[3]:.4f} rm={best[4]:.4f}")
    # frontier: among guard_ok points, max rm
    gok = np.array(dom["guard_ok_4pct"])
    if gok.any():
        ii, jj = np.unravel_index(np.argmax(np.where(gok, rm, -1)), rm.shape)
        print(f"  guard-ok point with max material retention: k=[{re[jj]:.2f},{im[ii]:.2f}] "
              f"rg={rg[ii,jj]:.4f} rm={rm[ii,jj]:.4f}")
    return fit, dom


# canonical landmarks inferred from registered registers + clean run-12 separation
domain_summary("canonical A: material fast 0.018 / guard slow 0.030", 0.018, 0.030)
domain_summary("canonical B swapped: material 0.030 / guard 0.018", 0.030, 0.018)
# fitted values from clean run-12 single-pass
domain_summary("run-12 within-pass fit: m=.01803 g=.03242", 0.01803, 0.03242, Cm=4.97, Cf=13.20)
# per-zone two-pass fits
domain_summary("zone LEFT two-pass: common/m=.02291 weighted/g=.02985", 0.02291, 0.02985, Cm=6.48, Cf=6.72)
domain_summary("zone RIGHT two-pass: common/m=.03483 weighted/g=.01785", 0.03483, 0.01785, Cm=8.37, Cf=8.73)
# collapsed joint
domain_summary("collapsed global joint: m=.02725 g=.02463", 0.02725, 0.02463, Cm=6.46, Cf=8.75)
