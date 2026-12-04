#!/usr/bin/env python3
"""Global grid-linear two-branch fit for the guarded pair and per-pass checks."""
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import lsq_linear, least_squares

sys.path.insert(0, "/workspace/analysis/scripts")
from explore_fit import load, zone_spectra, ZONES, FREQS, W, debaye  # noqa: E402

DATA_NAMES = ["run-11", "run-12"]
ANGLES = {"run-11": 36.0, "run-12": 59.0}

# linear coefficient bounds: G uS, Cinf fF, Cm fF, Cf fF
CB_LO = np.array([0.0, 0.0, 0.01, 0.01])
CB_HI = np.array([40.0, 20.0, 24.0, 24.0])


def build_observations(spectra, passes):
    """Concatenate zone spectra for given passes; return y complex, meta list."""
    ys, meta = [], []
    for p in passes:
        theta = np.deg2rad(ANGLES[p])
        eta = {"left": np.cos(theta) ** 2, "right": np.sin(theta) ** 2}
        for z in ZONES:
            ys.append(spectra[p][z]["y"])
            for fi, f in enumerate(FREQS):
                meta.append((p, z, f, eta[z], fi))
    return np.concatenate(ys), meta


def design_matrix(tm, tf, meta):
    """Complex design columns [1, iw, d_m, eta*d_f]."""
    D = np.zeros((len(meta), 4), dtype=complex)
    for i, (p, z, f, eta, fi) in enumerate(meta):
        w = W[fi]
        D[i, 0] = 1.0
        D[i, 1] = 1j * w
        D[i, 2] = debaye(1.0, tm, w)      # unit C amplitude basis
        D[i, 3] = eta * debaye(1.0, tf, w)
    return D


def solve_linear(D, y):
    A = np.vstack([D.real, D.imag])
    yv = np.r_[y.real, y.imag]
    res = lsq_linear(A, yv, bounds=(CB_LO, CB_HI), method="trf",
                     lsmr_tol="auto", max_iter=2000)
    return res.x, float(np.sum(res.fun ** 2))


def grid_fit(spectra, passes, n_tau=71, refine=True):
    y, meta = build_observations(spectra, passes)
    taus = np.geomspace(0.004, 0.1, n_tau)
    best = None
    for tm in taus:
        for tf in taus:
            D = design_matrix(tm, tf, meta)
            c, rss = solve_linear(D, y)
            if best is None or rss < best[0]:
                best = (rss, tm, tf, c)
    rss0, tm0, tf0, c0 = best
    if refine:
        x0 = np.r_[c0, tm0, tf0]

        def resid(x):
            c = x[:4]; tm, tf = x[4], x[5]
            D = design_matrix(tm, tf, meta)
            yh = D @ c
            d = yh - y
            return np.r_[d.real, d.imag]

        lo = np.r_[CB_LO, 0.004, 0.004]
        hi = np.r_[CB_HI, 0.1, 0.1]
        r = least_squares(resid, x0, bounds=(lo, hi), max_nfev=8000, x_scale="jac")
        c = r.x[:4]; tm, tf = r.x[4], r.x[5]
        rss = float(np.sum(r.fun ** 2))
    else:
        c, tm, tf = c0, tm0, tf0
        rss = rss0
    rms = float(np.sqrt(rss / (2 * len(y))))
    return {"G": c[0], "Cinf": c[1], "Cm": c[2], "taum": tm,
            "Cf": c[3], "tauf": tf, "rss": rss, "rms_uS": rms,
            "n_obs_complex": len(y), "meta": meta, "y": y}


def show_fit(tag, fit, spectra, passes):
    print("=" * 95)
    print(f"[{tag}] G={fit['G']:8.4f} uS  Cinf={fit['Cinf']:7.4f} fF  "
          f"Cm={fit['Cm']:7.4f} fF @ tau_m={fit['taum']:.5f} ns | "
          f"Cf={fit['Cf']:7.4f} fF @ tau_f={fit['tauf']:.5f} ns")
    print(f"   RSS={fit['rss']:.3f}  RMS(component)={fit['rms_uS']:.3f} uS "
          f"over {fit['n_obs_complex']} complex spectra")
    p = [fit["G"], fit["Cinf"], fit["Cm"], fit["taum"], fit["Cf"], fit["tauf"]]
    from explore_fit import model
    ang = {p_: ANGLES[p_] for p_ in passes}
    pred, Dm, Df = model(p, ang, W)
    for (p_, z, f, eta, fi), yobs in zip(fit["meta"], fit["y"]):
        yhat = pred[(p_, z)][fi]
        flag = "" if abs(yhat - yobs) < 3 else "  <<<"
        print(f"   {p_} {z:5s} f={f:4.1f} eta={eta:.4f} obs="
              f"({yobs.real:8.2f},{yobs.imag:8.2f}) hat=({yhat.real:8.2f},"
              f"{yhat.imag:8.2f}) d={abs(yhat-yobs):6.2f}{flag}")
    print(f"   Dm@8 = {Dm[4]:.3f}  Dm@2.5 = {Dm[0]:.3f}")
    print(f"   Df@8 = {Df[4]:.3f}  Df@2.5 = {Df[0]:.3f}")
    print(f"   k_guard_zero = {Df[4]/Df[0]:.4f}   k_mat_shape = {Dm[4]/Dm[0]:.4f}")
    return Dm, Df


if __name__ == "__main__":
    spectra = {}
    for name in DATA_NAMES:
        cap = load(name)
        spectra[name] = zone_spectra(cap)
    joint = grid_fit(spectra, DATA_NAMES)
    show_fit("JOINT run-11+run-12 (two passes, shared branches)", joint, spectra, DATA_NAMES)
    for p in DATA_NAMES:
        fit = grid_fit(spectra, [p], n_tau=61)
        show_fit(f"SINGLE PASS {p} only", fit, spectra, [p])
