#!/usr/bin/env python3
"""Diagnose recovery consistency across all guarded captures."""
import sys
sys.path.insert(0, "/workspace/analysis/scripts")
import numpy as np
import guarded_core as gc

NAMES6 = ["run-11", "run-12", "bridge-21", "bridge-22", "bridge-61", "bridge-62"]

print("########## calibration / approach diagnostics at 5 GHz and worst freq")
for name in NAMES6 + ["rated-21"]:
    cap = gc.load_capture(name)
    diag = gc.calibration_diagnostics(cap)
    line = [f"{name:10s} ang={gc.angle_deg(cap):5.1f}"]
    for d in diag:
        line.append(
            f"f={d['frequency_ghz']:4.1f} witErr={d['witness_max_abs_gamma_error']:.2e}"
            f"({'P' if d['witness_pass'] else 'F'}) appRMS={d['approach_rms_uS']:.3f}"
            f" appWit={d['approach_witness_max_error_uS']:.2f}"
            f"({'P' if d['approach_witness_pass'] else 'F'}) scale={d['approach_scale']:.3f}"
            f" dec={d['approach_decay_um']:.3f} stray=({d['approach_stray_uS'][0]:.2f},"
            f"{d['approach_stray_uS'][1]:.2f})")
    print("\n".join(line[1:]) if False else print("\n".join(line)))

print("\n########## zone spectra compact (G/B uS)")
specs = {}
for name in NAMES6:
    cap = gc.load_capture(name)
    specs[name] = gc.zone_spectra(cap)
    a = gc.angle_deg(cap)
    print(f"\n{name} theta={a}")
    for z in ("left", "right"):
        y = specs[name][z]["y"]
        g = " ".join(f"{v.real:7.2f}" for v in y)
        b = " ".join(f"{v.imag:7.2f}" for v in y)
        print(f"  {z:5s} G[{g}]")
        print(f"  {z:5s} B[{b}]")

print("\n########## single-pass fits (card angle assignment)")
for name in NAMES6:
    a = gc.angle_deg(gc.load_capture(name))
    f = gc.fit_one_pass(name, a, specs[name], n_tau=71)
    print(f"{name:10s} th={a:5.1f} G={f.G_uS:7.3f} Cinf={f.Cinf_fF:6.3f} "
          f"Cm={f.Cm_fF:6.3f}@{f.tau_m_ns:.5f} Cf={f.Cf_fF:6.3f}@{f.tau_f_ns:.5f} RMS={f.rms_uS:6.3f}")

print("\n########## cross-pass transfer: fit on run-12, predict run-11")
f12 = gc.fit_one_pass("run-12", 59.0, specs["run-12"], n_tau=81)
print("run-12 solution:", f12.as_dict() if False else
      f"G={f12.G_uS:.4f} Cinf={f12.Cinf_fF:.4f} Cm={f12.Cm_fF:.4f} tm={f12.tau_m_ns:.5f} "
      f"Cf={f12.Cf_fF:.4f} tf={f12.tau_f_ns:.5f}")


def predict(sol, theta, swap=False):
    G, Ci, Cm, tm, Cf, tf = sol.G_uS, sol.Cinf_fF, sol.Cm_fF, sol.tau_m_ns, sol.Cf_fF, sol.tau_f_ns
    Dm = gc.debaye(Cm, tm)
    Df = gc.debaye(Cf, tf)
    base = G + 1j * gc.W * Ci + Dm
    th = np.deg2rad(theta)
    eL, eR = (np.sin(th) ** 2, np.cos(th) ** 2) if swap else (np.cos(th) ** 2, np.sin(th) ** 2)
    return {"left": base + eL * Df, "right": base + eR * Df}


for swap in (False, True):
    pred = predict(f12, 36.0, swap=swap)
    for z in ("left", "right"):
        obs = specs["run-11"][z]["y"]
        d = np.abs(pred[z] - obs)
        print(f"  swap={swap} run-11 {z}: RMS={np.sqrt(np.mean(d**2)):6.3f} "
              f"max={d.max():6.2f}  predG8={pred[z][4].real:8.2f} obsG8={obs[4].real:8.2f} "
              f"predB8={pred[z][4].imag:8.2f} obsB8={obs[4].imag:8.2f}")

print("\n########## fit run-11 with fixed taus from run-12 solution, linear coeffs")
meta, y = gc._meta([("run-11", 36.0, specs["run-11"])])
for tm, tf in [(f12.tau_m_ns, f12.tau_f_ns), (0.018, 0.0324), (0.027, 0.0246)]:
    D = gc._design(tm, tf, meta)
    A = np.vstack([D.real, D.imag]); yv = np.r_[y.real, y.imag]
    from scipy.optimize import lsq_linear
    r = lsq_linear(A, yv, bounds=(gc.CB_LO, gc.CB_HI))
    rms = np.sqrt(np.sum(r.fun**2)/(2*len(y)))
    print(f"  tm={tm:.4f} tf={tf:.4f} c={np.round(r.x,4)} RMS={rms:.3f}")
