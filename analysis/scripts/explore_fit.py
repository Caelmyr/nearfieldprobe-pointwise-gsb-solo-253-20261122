#!/usr/bin/env python3
"""Exploratory spectral recovery + two-branch fit for guarded inputs."""
import sys, json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, "/workspace")
from nearfieldprobe.native import parse_capture  # noqa: E402
from nearfieldprobe import materials  # noqa: E402

DATA = Path("/workspace/data/guarded-spectrum-inputs")
ZONES = {
    "left": {"rows": [16, 22], "columns": [19, 24]},
    "right": {"rows": [24, 29], "columns": [41, 47]},
}
FREQS = [2.5, 3.5, 5.0, 6.5, 8.0]
W = 2 * np.pi * np.array(FREQS)  # rad/ns numerically (f_GHz * tau_ns dimensionless)


def load(name):
    return parse_capture((DATA / f"{name}.zip").read_bytes())


def zone_mask(cap, zone):
    r = zone["rows"]; c = zone["columns"]
    m = np.zeros(cap.shape, dtype=bool)
    m[r[0]:r[1], c[0]:c[1]] = True
    return m


def zone_spectra(cap, opts=None, agg="median"):
    """Return dict zone -> complex uS spectrum (5 freqs) and per-cell data."""
    opts = opts or {}
    out = {}
    for zname, zdef in ZONES.items():
        zm = zone_mask(cap, zdef)
        specs = []
        details = []
        for fi, f in enumerate(cap.frequencies):
            mat = materials.recover(cap, opts, frequency=f)
            cells = zm & mat.support & mat.physical_passive & mat.consistency
            vals = mat.estimated_si[cells] * 1e6  # uS
            if agg == "median":
                y = np.median(vals) if len(vals) else np.nan + 1j * np.nan
            else:
                y = np.mean(vals) if len(vals) else np.nan + 1j * np.nan
            specs.append(y)
            details.append({"f": f, "n": int(cells.sum()),
                            "g_med": float(np.median(vals.real)) if len(vals) else None,
                            "b_med": float(np.median(vals.imag)) if len(vals) else None,
                            "g_mad": float(1.4826 * np.median(np.abs(vals.real - np.median(vals.real)))) if len(vals) else None,
                            "b_mad": float(1.4826 * np.median(np.abs(vals.imag - np.median(vals.imag)))) if len(vals) else None})
        out[zname] = {"y": np.array(specs, dtype=complex), "details": details}
    return out


def debaye(C_fF, tau_ns, w):
    return 1j * w * C_fF / (1 + 1j * w * tau_ns)


def model(params, angles, w, zone_order=("left", "right")):
    """params: G, Cinf, Cm, taum, Cf, tauf. angles: dict pass->deg.
    Returns dict[(pass,zone)] -> complex spectrum."""
    G, Cinf, Cm, tm, Cf, tf = params
    Dm = debaye(Cm, tm, w)
    Df = debaye(Cf, tf, w)
    base = G + 1j * w * Cinf + Dm
    res = {}
    for pname, theta in angles.items():
        th = np.deg2rad(theta)
        eta = {"left": np.cos(th) ** 2, "right": np.sin(th) ** 2}
        for z in zone_order:
            res[(pname, z)] = base + eta[z] * Df
    return res, Dm, Df


BOUNDS = ([0, 0, 0.01, 0.004, 0.01, 0.004],
          [40, 20, 24, 0.1, 24, 0.1])


def fit_joint(spectra_by_pass, angles, starts=24, seed=0):
    """spectra_by_pass: {pass: {zone: complex[5]}}."""
    keys = [(p, z) for p in spectra_by_pass for z in spectra_by_pass[p]]
    yobs = np.concatenate([spectra_by_pass[p][z] for p, z in keys])

    def residuals(p):
        pred, _, _ = model(p, angles, W)
        yhat = np.concatenate([pred[k] for k in keys])
        d = yhat - yobs
        return np.r_[d.real, d.imag]

    rng = np.random.default_rng(seed)
    best = None
    # deterministic + random starts
    taus = np.geomspace(0.004, 0.1, 9)
    starts_list = []
    for tm in taus:
        for tf in taus:
            starts_list.append([rng.uniform(1, 20), rng.uniform(1, 12),
                                rng.uniform(1, 18), tm, rng.uniform(1, 18), tf])
    for x0 in starts_list:
        try:
            r = least_squares(residuals, x0, bounds=BOUNDS, max_nfev=4000,
                              x_scale="jac", method="trf")
        except Exception as e:
            continue
        if best is None or r.cost < best.cost:
            best = r
    return best, keys, yobs


def print_spectra(name, spec):
    print(f"--- zone spectra {name} (uS, median of qualified cells) ---")
    for z in ("left", "right"):
        y = spec[z]["y"]
        print(f"  {z:5s} " + "  ".join(
            f"f={f:4.1f} G={v.real:8.3f} B={v.imag:8.3f} |Y|={abs(v):8.3f}"
            for f, v in zip(FREQS, y)))
        for d in spec[z]["details"]:
            print(f"        f={d['f']:4.1f} n={d['n']:3d} "
                  f"Gmed={d['g_med']:8.3f} Gmad={d['g_mad']:6.3f} "
                  f"Bmed={d['b_med']:8.3f} Bmad={d['b_mad']:6.3f}")


if __name__ == "__main__":
    names = sys.argv[1:] or ["run-11", "run-12"]
    allspec = {}
    for name in names:
        cap = load(name)
        print("=" * 90)
        print(name, "angle =", cap.info.get("guard_angle"))
        spec = zone_spectra(cap)
        allspec[name] = spec
        print_spectra(name, spec)
    if len(names) == 2 and names[0].startswith("run"):
        angles = {names[0]: load(names[0]).info["guard_angle"]["reading_deg"],
                  names[1]: load(names[1]).info["guard_angle"]["reading_deg"]}
        sp = {p: allspec[p] for p in names}
        spectra_by_pass = {p: {z: sp[p][z]["y"] for z in ZONES} for p in names}
        print("=" * 90)
        print("JOINT FIT angles:", angles)
        r, keys, yobs = fit_joint(spectra_by_pass, angles)
        p = r.x
        print("params G=%.4f Cinf=%.4f Cm=%.4f taum=%.5f Cf=%.4f tauf=%.5f" % tuple(p))
        print("cost=%.6g rms_realimag=%.4f uS" % (r.cost, np.sqrt(2 * r.cost / len(yobs) * 2)))
        pred, Dm, Df = model(p, angles, W)
        for k in keys:
            y = spectra_by_pass[k[0]][k[1]]
            yhat = pred[k]
            print(f"  {k}: obs  " + " ".join(f"({v.real:7.3f},{v.imag:7.3f})" for v in y))
            print(f"  {k}: pred " + " ".join(f"({v.real:7.3f},{v.imag:7.3f})" for v in yhat))
        print("Dm(8),Dm(2.5) =", Dm[4], Dm[0])
        print("Df(8),Df(2.5) =", Df[4], Df[0])
        kg = Df[4] / Df[0]
        km = Dm[4] / Dm[0]
        print("k_guard_zero =", complex(kg), " k_mat_shape =", complex(km))
