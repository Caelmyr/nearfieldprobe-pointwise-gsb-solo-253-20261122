#!/usr/bin/env python3
"""Model-free branch extraction from the two-angle zone mixtures."""
import sys
sys.path.insert(0, "/workspace/analysis/scripts")
import numpy as np
from scipy.optimize import lsq_linear
import guarded_core as gc

F = gc.FREQS
specs = {n: gc.zone_spectra(gc.load_capture(n)) for n in ("run-11", "run-12")}
y36 = {z: specs["run-11"][z]["y"] for z in ("left", "right")}
y59 = {z: specs["run-12"][z]["y"] for z in ("left", "right")}

for theta, y in ((36.0, y36), (59.0, y59)):
    th = np.deg2rad(theta)
    eL, eR = np.cos(th)**2, np.sin(th)**2
    c = eL - eR
    Df_hat = (y["left"] - y["right"]) / c
    B_hat = y["left"] - eL * Df_hat
    print(f"\n=== theta={theta}  etaL={eL:.4f} etaR={eR:.4f} c=cos2theta={c:.4f}")
    print(" inferred Df (guard, card-weighted column):")
    for i, f in enumerate(F):
        print(f"   f={f:4.1f} Df=({Df_hat[i].real:8.2f},{Df_hat[i].imag:8.2f}) "
              f"|Df|={abs(Df_hat[i]):7.2f}")
    print(" inferred B (common = G+iwCinf+Dm):")
    for i, f in enumerate(F):
        print(f"   f={f:4.1f} B =({B_hat[i].real:8.2f},{B_hat[i].imag:8.2f})")

# Compare B across angles
th36, th59 = np.deg2rad(36), np.deg2rad(59)
Df36 = (y36["left"] - y36["right"]) / (np.cos(th36)**2 - np.sin(th36)**2)
Df59 = (y59["left"] - y59["right"]) / (np.cos(th59)**2 - np.sin(th59)**2)
B36 = y36["left"] - np.cos(th36)**2 * Df36
B59 = y59["left"] - np.cos(th59)**2 * Df59
print("\n=== branch cross-angle differences")
print(" Df36-Df59 RMS per f:", np.round(np.abs(Df36 - Df59), 2))
print(" B36-B59  RMS per f:", np.round(np.abs(B36 - B59), 2))

# Fit Debye to each inferred branch spectrum (single relaxation + baseline)
def fit_single_debye(y, with_baseline=True):
    taus = np.geomspace(0.004, 0.1, 81)
    best = None
    w = gc.W
    for tau in taus:
        cols = [np.ones_like(w, dtype=complex), 1j*w, gc.debaye(1.0, tau, w)] if with_baseline \
            else [gc.debaye(1.0, tau, w)]
        D = np.column_stack(cols)
        A = np.vstack([D.real, D.imag]); yv = np.r_[y.real, y.imag]
        lo = [0, 0, 0.01] if with_baseline else [0.01]
        hi = [40, 20, 24] if with_baseline else [24]
        r = lsq_linear(A, yv, bounds=(lo, hi))
        if best is None or np.sum(r.fun**2) < best[0]:
            best = (np.sum(r.fun**2), tau, r.x)
    return best

for name, y in (("Df36", Df36), ("Df59", Df59), ("B36", B36), ("B59", B59),
                ("Bcommon_mean", 0.5*(B36+B59))):
    rss, tau, c = fit_single_debye(y, with_baseline=(name.startswith("B")))
    rms = np.sqrt(rss/(2*len(y)))
    print(f"\n fit {name}: tau={tau:.5f} coeffs={np.round(c,4)} RMS={rms:.3f}")

# Per-zone two-pass joint fits (shared 6 params within a zone across angles)
print("\n=== per-zone two-pass joint fits")
def fit_zone_two_passes(z):
    blocks = [(36.0, y36[z]), (59.0, y59[z])]
    meta, ys = [], []
    for theta, y in blocks:
        eta = gc._eta(z, theta)
        for i in range(5):
            meta.append({"fi": i, "eta": eta})
        ys.append(y)
    yall = np.concatenate(ys)
    taus = np.geomspace(0.004, 0.1, 71)
    best = None
    for tm in taus:
        for tf in taus:
            D = gc._design(tm, tf, meta)
            A = np.vstack([D.real, D.imag]); yv = np.r_[yall.real, yall.imag]
            r = lsq_linear(A, yv, bounds=(gc.CB_LO, gc.CB_HI))
            rss = float(np.sum(r.fun**2))
            if best is None or rss < best[0]:
                best = (rss, tm, tf, r.x)
    rss, tm, tf, c = best
    from scipy.optimize import least_squares
    def resid(x):
        D = gc._design(x[4], x[5], meta)
        d = D @ x[:4] - yall
        return np.r_[d.real, d.imag]
    rr = least_squares(resid, np.r_[c, tm, tf], bounds=(gc.P_LO, gc.P_HI), max_nfev=8000)
    x = rr.x
    return x, math.sqrt(float(np.sum(rr.fun**2))/(2*len(yall)))
import math
for z in ("left", "right"):
    x, rms = fit_zone_two_passes(z)
    print(f" {z}: G={x[0]:.3f} Cinf={x[1]:.3f} Cm={x[2]:.3f}@{x[4]:.5f} "
          f"Cf={x[3]:.3f}@{x[5]:.5f} RMS={rms:.3f}")

# Free effective eta: fit shared branches to all four spectra with eta per (pass,zone)
# represented as eta_L36, eta_R36, eta_L59, eta_R59 and check card values.
print("\n=== free-eta fit of shared two branches to 4 spectra")
meta = [{"pass": "p36", "zone": "left", "fi": i, "freq": F[i], "eta": 1.0} for i in range(5)]
meta += [{"pass": "p36", "zone": "right", "fi": i, "freq": F[i], "eta": 1.0} for i in range(5)]
meta += [{"pass": "p59", "zone": "left", "fi": i, "freq": F[i], "eta": 1.0} for i in range(5)]
meta += [{"pass": "p59", "zone": "right", "fi": i, "freq": F[i], "eta": 1.0} for i in range(5)]
yall = np.concatenate([y36["left"], y36["right"], y59["left"], y59["right"]])
# params: G,Cinf,Cm,tm,Cf,tf, eL36,eR36,eL59,eR59
from scipy.optimize import least_squares
def resid_free(x):
    G, Ci, Cm, tm, Cf, tf = x[:6]
    etas = x[6:]
    w = gc.W
    Dm = gc.debaye(Cm, tm, w); Df = gc.debaye(Cf, tf, w)
    base = G + 1j*w*Ci + Dm
    blocks = [(y36["left"], etas[0]), (y36["right"], etas[1]),
              (y59["left"], etas[2]), (y59["right"], etas[3])]
    rv = []
    for yobs, e in blocks:
        yh = base + e*Df
        d = yh - yobs
        rv += [d.real, d.imag]
    return np.concatenate(rv)
x0 = [9, 4.2, 5, 0.018, 13, 0.032, 0.65, 0.35, 0.27, 0.73]
lo = [0,0,0.01,0.004,0.01,0.004, 0,0,0,0]
hi = [40,20,24,0.1,24,0.1, 2,2,2,2]
r = least_squares(resid_free, x0, bounds=(lo,hi), max_nfev=20000, x_scale="jac")
print(" free-eta result:", np.round(r.x, 4), "RMS=", np.sqrt(np.mean(r.fun**2)))
print(" card etas:      [0.6545, 0.3455, 0.2653, 0.7347]")
