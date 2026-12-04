#!/usr/bin/env python3
"""Replayable core for the guarded-spectrum assessment (work-card driven).

Pipeline for every native ZIP:
  1. parse with the NearFieldProbe original entry (nearfieldprobe.native);
  2. per original frequency: own end-load one-port calibration + withheld
     terminal witness, own approach/lift coupling calibration;
  3. recover per-cell intrinsic complex admittance in microSiemens through
     the recorded lifts and support masks (nearfieldprobe.materials);
  4. aggregate the work-card half-open zones and jointly fit the card law
     Y = G + i*w*Cinf + Dm + eta(theta)*Df,
     D(C,tau) = i*w*C/(1+i*w*tau), with a global tau grid + bounded linear
     coefficient solve and a nonlinear polish;
  5. map the shared complex-k bridge domain on the writable 0.01 grid and
     evaluate guard residual / material retention per zone;
  6. rated packages: pair the rising/falling bias sweeps on matched measured
     gaps inside the signed zone and read the 5 GHz conductance change.

Everything here is deterministic given the ZIP bytes and the work card.
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear, least_squares

sys.path.insert(0, "/workspace")
from nearfieldprobe.native import parse_capture  # noqa: E402
from nearfieldprobe import materials  # noqa: E402

DATA_DIR = Path("/workspace/data/guarded-spectrum-inputs")
CARD_PATH = DATA_DIR / "work-card.json"
FREQS = [2.5, 3.5, 5.0, 6.5, 8.0]
W = 2.0 * np.pi * np.asarray(FREQS, dtype=float)  # rad/ns numerical scale
ZONE_BOX = {  # name -> (row_lo, row_hi_excl, col_lo, col_hi_excl)
    "left": (16, 22, 19, 24),
    "right": (24, 29, 41, 47),
}


def load_card(path: Path | str = CARD_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_capture(name_or_path):
    path = Path(name_or_path)
    if path.suffix != ".zip":
        path = DATA_DIR / f"{name_or_path}.zip"
    return parse_capture(path.read_bytes())


def angle_deg(cap) -> float:
    return float(cap.info["guard_angle"]["reading_deg"])


def zone_mask(shape, zone: str) -> np.ndarray:
    r0, r1, c0, c1 = ZONE_BOX[zone]
    m = np.zeros(shape, dtype=bool)
    m[r0:r1, c0:c1] = True
    return m


def debaye(C_fF, tau_ns, w=None):
    w = W if w is None else np.asarray(w, dtype=float)
    return 1j * w * C_fF / (1.0 + 1j * w * tau_ns)


# ---------------------------------------------------------------- spectra

def zone_spectra(cap, options=None, zones=("left", "right")):
    """Recover zone complex admittance spectra (uS) via the workbench entry."""
    options = dict(options or {})
    result = {}
    stacks = {}
    for z in zones:
        zm = zone_mask(cap.shape, z)
        ys, cell_rows = [], []
        for fi, f in enumerate(cap.frequencies):
            mat = materials.recover(cap, options, frequency=f)
            cells = zm & mat.support & mat.physical_passive & mat.consistency
            vals = mat.estimated_si[cells] * 1e6
            y = complex(np.median(vals)) if len(vals) else np.nan + 1j * np.nan
            ys.append(y)
            cell_rows.append({
                "frequency_ghz": float(f), "qualified_cells": int(cells.sum()),
                "conductance_median_uS": float(np.median(vals.real)) if len(vals) else None,
                "susceptance_median_uS": float(np.median(vals.imag)) if len(vals) else None,
                "conductance_mad_uS": float(1.4826 * np.median(np.abs(vals.real - np.median(vals.real)))) if len(vals) else None,
                "susceptance_mad_uS": float(1.4826 * np.median(np.abs(vals.imag - np.median(vals.imag)))) if len(vals) else None,
                "residual_median_uS": float(np.median(mat.residual_us[cells])) if len(cells) else None,
            })
            stacks[(z, fi)] = mat
        result[z] = {"y": np.asarray(ys, dtype=complex), "rows": cell_rows}
    return result


def calibration_diagnostics(cap, options=None):
    """Per-frequency own calibration + approach quality receipts."""
    from nearfieldprobe import calibration, approach
    options = dict(options or {})
    rows = []
    for fi, f in enumerate(cap.frequencies):
        port = calibration.fit(cap, fi, options)
        witnesses = port.witness_rows(calibration.witness_limit(options))
        tip = approach.fit(cap, fi, port, options)
        rows.append({
            "frequency_ghz": float(f),
            "directivity_uS?": None,
            "port_terms": {"directivity": [port.direction.real, port.direction.imag],
                           "source_match": [port.source_match.real, port.source_match.imag],
                           "tracking": [port.tracking.real, port.tracking.imag]},
            "reference_rms": port.reference_rms,
            "condition_number": port.condition_number,
            "witness_max_abs_gamma_error": max(w["absolute_gamma_error"] for w in witnesses),
            "witness_pass": all(w["within_declared_witness_limit"] for w in witnesses),
            "approach_scale": tip.scale, "approach_decay_um": tip.decay_um,
            "approach_stray_uS": [tip.stray_si.real * 1e6, tip.stray_si.imag * 1e6],
            "approach_rms_uS": tip.rms_uS,
            "approach_witness_max_error_uS": max(w["correction_error_uS"] for w in tip.independent),
            "approach_witness_pass": all(w["passes"] for w in tip.independent),
            "approach_training_points": tip.supported_fit_points,
        })
    return rows


# ---------------------------------------------------------------- joint fit

@dataclass
class BranchFit:
    G_uS: float
    Cinf_fF: float
    Cm_fF: float
    tau_m_ns: float
    Cf_fF: float
    tau_f_ns: float
    rms_uS: float
    rss: float
    n_complex: int
    params_se: list = field(default_factory=list)
    corr: list = field(default_factory=list)
    tau_grid_best: tuple = (0.0, 0.0)
    identifiability: dict = field(default_factory=dict)

    def as_dict(self):
        d = dict(self.__dict__)
        return d

    def branches(self):
        Dm = debaye(self.Cm_fF, self.tau_m_ns)
        Df = debaye(self.Cf_fF, self.tau_f_ns)
        base = self.G_uS + 1j * W * self.Cinf_fF + Dm
        return base, Dm, Df


def _eta(zone: str, theta_deg: float) -> float:
    th = math.radians(theta_deg)
    return float(math.cos(th) ** 2 if zone == "left" else math.sin(th) ** 2)


def _meta(passes_angles):
    """passes_angles: list of (pass_key, angle_deg, spectra_dict)."""
    meta, ys = [], []
    for pkey, theta, spec in passes_angles:
        for z in ZONE_BOX:
            y = spec[z]["y"]
            eta = _eta(z, theta)
            for fi, f in enumerate(FREQS):
                meta.append({"pass": pkey, "zone": z, "freq": f, "fi": fi, "eta": eta})
            ys.append(y)
    return meta, np.concatenate(ys)


def _design(tm, tf, meta):
    D = np.zeros((len(meta), 4), dtype=complex)
    for i, m in enumerate(meta):
        w = W[m["fi"]]
        D[i, 0] = 1.0
        D[i, 1] = 1j * w
        D[i, 2] = debaye(1.0, tm, w)
        D[i, 3] = m["eta"] * debaye(1.0, tf, w)
    return D


CB_LO = np.array([0.0, 0.0, 0.01, 0.01])
CB_HI = np.array([40.0, 20.0, 24.0, 24.0])
P_LO = np.r_[CB_LO, 0.004, 0.004]
P_HI = np.r_[CB_HI, 0.1, 0.1]


def fit_branches(passes_angles, n_tau=61, polish=True, weights=None):
    """Joint fit of shared material + guard branches.

    passes_angles: iterable of (key, angle_deg, zone_spectra dict).
    """
    meta, y = _meta(passes_angles)
    taus = np.geomspace(0.004, 0.1, n_tau)
    best = None
    for tm in taus:
        for tf in taus:
            D = _design(tm, tf, meta)
            A = np.vstack([D.real, D.imag])
            yv = np.r_[y.real, y.imag]
            if weights is not None:
                wv = np.r_[weights.real, weights.imag]
                A = A * wv[:, None]
                yv = yv * wv
            r = lsq_linear(A, yv, bounds=(CB_LO, CB_HI), method="trf",
                           lsmr_tol="auto", max_iter=1000)
            rss = float(np.sum(r.fun ** 2))
            if best is None or rss < best[0]:
                best = (rss, tm, tf, r.x)
    rss0, tm0, tf0, c0 = best

    def resid(x):
        c = x[:4]
        D = _design(x[4], x[5], meta)
        yh = D @ c
        d = yh - y
        rv = np.r_[d.real, d.imag]
        if weights is not None:
            wv = np.r_[weights.real, weights.imag]
            rv = rv * wv
        return rv

    if polish:
        r = least_squares(resid, np.r_[c0, tm0, tf0], bounds=(P_LO, P_HI),
                          max_nfev=12000, x_scale="jac")
        x = r.x
        rss = float(np.sum(r.fun ** 2))
        jac = r.jac
        dof = max(len(r.fun) - len(x), 1)
        cov = np.linalg.pinv(jac.T @ jac) * (rss / dof)
        se = np.sqrt(np.maximum(np.diag(cov), 0))
        corr = cov / np.maximum(np.outer(se, se), 1e-30)
    else:
        x = np.r_[c0, tm0, tf0]
        rss = rss0
        se = [None] * 6
        corr = np.eye(6).tolist()
    fit = BranchFit(G_uS=float(x[0]), Cinf_fF=float(x[1]), Cm_fF=float(x[2]),
                    tau_m_ns=float(x[4]), Cf_fF=float(x[3]), tau_f_ns=float(x[5]),
                    rms_uS=float(math.sqrt(rss / (2 * len(y)))), rss=rss,
                    n_complex=int(len(y)), params_se=[float(v) if v is not None else None for v in se],
                    corr=[[float(v) for v in row] for row in corr],
                    tau_grid_best=(float(tm0), float(tf0)))
    # residual per spectrum
    D = _design(fit.tau_m_ns, fit.tau_f_ns, meta)
    fit._residuals = (D @ x[:4] - y).reshape(len(passes_angles) * 2, len(FREQS))  # type: ignore
    fit._meta = meta  # type: ignore
    return fit


def fit_one_pass(key, angle, spec, n_tau=61):
    return fit_branches([(key, angle, spec)], n_tau=n_tau)


def identifiability_report(fit: BranchFit):
    """Heuristic source-separation diagnostics from covariance + shape ratios."""
    se = fit.params_se
    corr = fit.corr
    names = ["G", "Cinf", "Cm", "tau_m", "Cf", "tau_f"]
    out = {"parameter_standard_errors": dict(zip(names, se))}
    # largest absolute correlation between distinct params
    pairs = []
    for i in range(6):
        for j in range(i + 1, 6):
            pairs.append((names[i], names[j], abs(corr[i][j]), corr[i][j]))
    pairs.sort(key=lambda t: -t[2])
    out["strongest_correlations"] = [
        {"a": a, "b": b, "abs_corr": abs(c), "corr": c} for a, b, _, c in pairs[:6]]
    Dm = debaye(fit.Cm_fF, fit.tau_m_ns)
    Df = debaye(fit.Cf_fF, fit.tau_f_ns)
    km = Dm[4] / Dm[0]
    kf = Df[4] / Df[0]
    out["shape_ratio_material_8_over_2p5"] = [km.real, km.imag]
    out["shape_ratio_guard_8_over_2p5"] = [kf.real, kf.imag]
    out["shape_ratio_distance"] = abs(km - kf)
    # amplitude share at 8 GHz in the two zone mixtures at the calibration angles
    out["tau_separation_ns"] = abs(fit.tau_m_ns - fit.tau_f_ns)
    out["tau_ratio"] = max(fit.tau_m_ns, fit.tau_f_ns) / max(min(fit.tau_m_ns, fit.tau_f_ns), 1e-9)
    # Branch swap test: refit with labels exchanged? The angle column fixes labels
    # (guard is the eta-weighted column). Degeneracy if shape ratios close and
    # correlations between (Cm,tau_m) and (Cf,tau_f) high.
    swap_risk = bool(out["shape_ratio_distance"] < 0.25 or out["tau_ratio"] < 1.35)
    out["branch_swap_risk"] = swap_risk
    out["interpretation"] = (
        "Guard branch is the angle-weighted column eta(theta)*Df; the material "
        "branch is angle-common. Distinct tau/shape ratios and bounded covariance "
        "support source separation; near-equal shapes leave an exchangeable pair.")
    return out


# ---------------------------------------------------------------- bridge kernel

def kernel_metrics(k, fit: BranchFit):
    """Return guard residual fraction and material retention fraction for k."""
    _, Dm, Df = fit.branches()
    g8, g25 = Df[4], Df[0]
    m8, m25 = Dm[4], Dm[0]
    rg = abs(g8 - k * g25) / abs(g8)
    rm = abs(m8 - k * m25) / abs(m8)
    return float(rg), float(rm)


def kernel_domain(fit: BranchFit, card: dict | None = None, step: float | None = None):
    card = card or load_card()
    b = card["bridge"]["writable_gain"]
    step = step or b["component_step"]
    re_vals = np.round(np.arange(b["real"][0], b["real"][1] + step / 2, step), 2)
    im_vals = np.round(np.arange(b["imaginary"][0], b["imaginary"][1] + step / 2, step), 2)
    _, Dm, Df = fit.branches()
    g8, g25 = Df[4], Df[0]
    m8, m25 = Dm[4], Dm[0]
    K_re, K_im = np.meshgrid(re_vals, im_vals)
    K = K_re + 1j * K_im
    rg = np.abs(g8 - K * g25) / np.abs(g8)
    rm = np.abs(m8 - K * m25) / np.abs(m8)
    rg_max = card["bridge"]["maximum_fraction_of_raw_fixture_branch_remaining"]
    rm_min = card["bridge"]["minimum_fraction_of_raw_material_relaxation_remaining"]
    guard_ok = rg <= rg_max
    mat_ok = rm >= rm_min
    both = guard_ok & mat_ok
    guard_only = guard_ok & ~mat_ok
    # continuous guard-zero kernel and grid-nearest writable point
    k_zero = g8 / g25
    k_zero_grid = complex(round(float(np.clip(k_zero.real, *b["real"])) / step) * step,
                         round(float(np.clip(k_zero.imag, *b["imaginary"])) / step) * step)
    # choose writable k: prefer feasible (both); among them maximise material
    # retention margin then guard margin; if none feasible, choose the grid
    # point minimising guard violation while keeping material as high as possible
    # (documented compromise), and mark deliverable zones by per-zone pass.
    def score(kidx):
        r_g = rg[kidx]; r_m = rm[kidx]
        return (r_g - rg_max) + 0.5 * max(0.0, rm_min - r_m)
    if np.any(both):
        idx = np.unravel_index(np.argmin(np.where(both, -(rm * 10 + (rg_max - rg)), np.inf)), rg.shape)
        chosen = complex(K[idx])
        mode = "shared-feasible"
    else:
        # minimise a lexicographic-ish penalty: guard excess weighted heavily
        pen = np.maximum(rg - rg_max, 0) * 10 + np.maximum(rm_min - rm, 0)
        idx = np.unravel_index(np.argmin(pen), rg.shape)
        chosen = complex(K[idx])
        mode = "no-shared-feasible-compromise"
    return {
        "grid_real": re_vals.tolist(), "grid_imag": im_vals.tolist(),
        "guard_residual_fraction": rg.tolist(),
        "material_retention_fraction": rm.tolist(),
        "guard_ok_4pct": guard_ok.tolist(),
        "material_ok_10pct": mat_ok.tolist(),
        "both_ok": both.tolist(),
        "guard_only_suppresses_material": guard_only.tolist(),
        "counts": {"grid_points": int(rg.size), "guard_ok": int(guard_ok.sum()),
                   "material_ok": int(mat_ok.sum()), "both_ok": int(both.sum()),
                   "guard_only": int(guard_only.sum())},
        "guard_zero_kernel_continuous": [k_zero.real, k_zero.imag],
        "guard_zero_kernel_writable_grid": [k_zero_grid.real, k_zero_grid.imag],
        "chosen_k": [chosen.real, chosen.imag], "chosen_mode": mode,
        "chosen_rg": kernel_metrics(chosen, fit)[0],
        "chosen_rm": kernel_metrics(chosen, fit)[1],
        "limits": {"guard_max_fraction": rg_max, "material_min_fraction": rm_min,
                   "writable_real": b["real"], "writable_imag": b["imaginary"], "step": step},
    }


def snap_writable_k(k, card=None):
    """Snap a complex k to the writable 0.01 grid, clipped to the gain box."""
    card = card or load_card()
    b = card["bridge"]["writable_gain"]
    step = b["component_step"]
    re = float(np.clip(round(k.real / step) * step, b["real"][0], b["real"][1]))
    im = float(np.clip(round(k.imag / step) * step, b["imaginary"][0], b["imaginary"][1]))
    return complex(round(re, 2), round(im, 2))


def combined_domain(zone_fits, card=None, step=None):
    """Exhaustive shared-k domain evaluated against EVERY zone's own branches.

    zone_fits: {"left": BranchFit, "right": BranchFit}. For every writable grid
    k the four fractions are computed and each zone is classified deliverable.
    The shared feasible set requires all zones to pass both thresholds.
    """
    card = card or load_card()
    b = card["bridge"]["writable_gain"]
    step = step or b["component_step"]
    rg_lim = card["bridge"]["maximum_fraction_of_raw_fixture_branch_remaining"]
    rm_lim = card["bridge"]["minimum_fraction_of_raw_material_relaxation_remaining"]
    re_vals = np.round(np.arange(b["real"][0], b["real"][1] + step / 2, step), 2)
    im_vals = np.round(np.arange(b["imaginary"][0], b["imaginary"][1] + step / 2, step), 2)
    K_re, K_im = np.meshgrid(re_vals, im_vals)
    K = K_re + 1j * K_im
    surfaces = {"k_real_grid": re_vals.tolist(), "k_imag_grid": im_vals.tolist()}
    per_zone = {}
    all_pass = np.ones(K.shape, dtype=bool)
    for z, fit in zone_fits.items():
        _, Dm, Df = fit.branches()
        g8, g25 = Df[4], Df[0]
        m8, m25 = Dm[4], Dm[0]
        rg = np.abs(g8 - K * g25) / np.abs(g8)
        rm = np.abs(m8 - K * m25) / np.abs(m8)
        gok = rg <= rg_lim + 1e-12
        mok = rm >= rm_lim - 1e-12
        zpass = gok & mok
        k_guard_zero = g8 / g25
        k_mat_shape = m8 / m25
        per_zone[z] = {"guard_residual_fraction": rg,
                       "material_retention_fraction": rm,
                       "guard_ok": gok, "material_ok": mok, "deliverable": zpass,
                       "guard_zero_kernel": [k_guard_zero.real, k_guard_zero.imag],
                       "material_shape_kernel": [k_mat_shape.real, k_mat_shape.imag]}
        all_pass &= zpass
    # candidate signed-zone kernels (grid-snapped guard zeros)
    candidates = {}
    for z, fit in zone_fits.items():
        k0 = complex(*per_zone[z]["guard_zero_kernel"])
        kg = snap_writable_k(k0, card)
        rg, rm = kernel_metrics(kg, fit)
        candidates[z] = {"k": [kg.real, kg.imag], "rg": rg, "rm": rm,
                         "zone_pass": bool(rg <= rg_lim + 1e-12 and rm >= rm_lim - 1e-12)}
    return {
        "grid_real": re_vals.tolist(), "grid_imag": im_vals.tolist(),
        "grid_shape": list(K.shape),
        "per_zone": {z: {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                         for k, v in pz.items()} for z, pz in per_zone.items()},
        "all_zones_deliverable": all_pass.tolist(),
        "counts": {"grid_points": int(K.size),
                  "shared_all_zones_pass": int(all_pass.sum()),
                  **{f"{z}_deliverable": int(per_zone[z]["deliverable"].sum()) for z in zone_fits}},
        "zone_guard_zero_candidates": candidates,
        "limits": {"guard_max_fraction": rg_lim, "material_min_fraction": rm_lim,
                  "writable_real": b["real"], "writable_imaginary": b["imaginary"], "step": step},
    }


def zone_kernel_sheet(fit: BranchFit, k, angles_deg, card=None):
    """Per-zone absolute branch amplitudes/residuals at given pass angles."""
    card = card or load_card()
    _, Dm, Df = fit.branches()
    g8z_base = Df[4]
    m8 = Dm[4]
    rows = []
    for pkey, theta in angles_deg.items():
        for z in ZONE_BOX:
            eta = _eta(z, theta)
            g8_z = eta * g8z_base
            g25_z = eta * Df[0]
            tg = g8_z - k * g25_z
            tm = m8 - k * Dm[0]
            rg = abs(tg) / abs(g8_z)
            rm = abs(tm) / abs(m8)
            rows.append({
                "pass": pkey, "angle_deg": theta, "zone": z, "eta_guard": eta,
                "guard_8ghz_amplitude_uS": float(abs(g8_z)),
                "guard_T_residual_abs_uS": float(abs(tg)),
                "guard_residual_fraction": float(rg),
                "material_8ghz_relaxation_amplitude_uS": float(abs(m8)),
                "material_T_retained_abs_uS": float(abs(tm)),
                "material_retention_fraction": float(rm),
                "guard_within_4pct": bool(rg <= card["bridge"]["maximum_fraction_of_raw_fixture_branch_remaining"] + 1e-12),
                "material_above_10pct": bool(rm >= card["bridge"]["minimum_fraction_of_raw_material_relaxation_remaining"] - 1e-12),
                "deliverable": bool(rg <= 0.04 + 1e-12 and rm >= 0.10 - 1e-12),
            })
    return rows


def zone_cell_spectra(cap, zone: str, options=None):
    """Per-cell recovered complex admittance spectra (uS) inside a zone.

    Returns coordinates (col,row) and array shape (n_cells, n_freq) of the
    qualified cells (same qualification as zone_spectra medians).
    """
    options = dict(options or {})
    zm = zone_mask(cap.shape, zone)
    per_freq = []
    coords = None
    for fi, f in enumerate(cap.frequencies):
        mat = materials.recover(cap, options, frequency=f)
        cells = zm & mat.support & mat.physical_passive & mat.consistency
        if coords is None:
            coords = [(int(c), int(r)) for r, c in np.argwhere(cells)]
        vals = mat.estimated_si[cells] * 1e6
        per_freq.append(vals)
    arr = np.stack(per_freq, axis=1)  # (n_cells, n_freq)
    return coords or [], arr


def fit_zone_two_passes(y_a, y_b, theta_a, theta_b, zone, n_tau=91, x0=None):
    """Joint two-pass two-branch fit for ONE zone.

    Model for pass p with recorded angle theta_p and this zone's card coupling
    eta_p = guard_coupling(theta_p, zone):
        Y_p(f) = G + i*w*Cinf + D(Cm,tm)(f) + eta_p * D(Cf,tf)(f)
    The material branch is common to both passes; the guard branch is the
    angle-weighted column (same Cf,tf across the two passes).
    """
    blocks = [(theta_a, y_a), (theta_b, y_b)]
    meta, ys = [], []
    for theta, y in blocks:
        eta = _eta(zone, theta)
        for i in range(len(FREQS)):
            meta.append({"fi": i, "eta": eta})
        ys.append(np.asarray(y, dtype=complex))
    yall = np.concatenate(ys)
    taus = np.geomspace(0.004, 0.1, n_tau)
    best = None
    for tm in taus:
        for tf in taus:
            D = _design(tm, tf, meta)
            A = np.vstack([D.real, D.imag])
            yv = np.r_[yall.real, yall.imag]
            r = lsq_linear(A, yv, bounds=(CB_LO, CB_HI), method="trf",
                           lsmr_tol="auto", max_iter=1000)
            rss = float(np.sum(r.fun ** 2))
            if best is None or rss < best[0]:
                best = (rss, tm, tf, r.x)
    rss0, tm0, tf0, c0 = best

    def resid(x):
        D = _design(x[4], x[5], meta)
        d = D @ x[:4] - yall
        return np.r_[d.real, d.imag]

    start = np.r_[c0, tm0, tf0] if x0 is None else np.asarray(x0, float)
    r = least_squares(resid, start, bounds=(P_LO, P_HI), max_nfev=12000, x_scale="jac")
    x = r.x
    rss = float(np.sum(r.fun ** 2))
    dof = max(len(r.fun) - len(x), 1)
    cov = np.linalg.pinv(r.jac.T @ r.jac) * (rss / dof)
    se = np.sqrt(np.maximum(np.diag(cov), 0))
    fit = BranchFit(float(x[0]), float(x[1]), float(x[2]), float(x[4]),
                    float(x[3]), float(x[5]),
                    rms_uS=float(math.sqrt(rss / (2 * len(yall)))), rss=rss,
                    n_complex=int(len(yall)),
                    params_se=[float(v) for v in se],
                    corr=[[float(v) for v in row]
                          for row in cov / np.maximum(np.outer(se, se), 1e-30)],
                    tau_grid_best=(float(tm0), float(tf0)))
    fit._meta = meta  # type: ignore
    return fit


def bootstrap_zone_pair(cell_a, cell_b, theta_a, theta_b, zone,
                        n_boot=60, seed=253):
    """Resample zone cells jointly across frequencies; refit near optimum."""
    rng = np.random.default_rng(seed)
    n_a = cell_a.shape[0]
    n_b = cell_b.shape[0]
    base_a = np.median(cell_a, axis=0)
    base_b = np.median(cell_b, axis=0)
    base = fit_zone_two_passes(base_a, base_b, theta_a, theta_b, zone, n_tau=91)
    x0 = np.r_[base.G_uS, base.Cinf_fF, base.Cm_fF, base.tau_m_ns,
               base.Cf_fF, base.tau_f_ns]
    rows = []
    for _ in range(n_boot):
        ia = rng.integers(0, n_a, n_a)
        ib = rng.integers(0, n_b, n_b)
        ya = np.median(cell_a[ia], axis=0)
        yb = np.median(cell_b[ib], axis=0)
        try:
            f = fit_zone_two_passes(ya, yb, theta_a, theta_b, zone,
                                     n_tau=25, x0=x0)
            rows.append([f.G_uS, f.Cinf_fF, f.Cm_fF, f.tau_m_ns,
                         f.Cf_fF, f.tau_f_ns, f.rms_uS])
        except Exception:
            continue
    arr = np.asarray(rows) if rows else np.zeros((0, 7))
    ci = {}
    names = ["G_uS", "Cinf_fF", "Cm_fF", "tau_m_ns", "Cf_fF", "tau_f_ns", "rms_uS"]
    for j, nm in enumerate(names):
        if arr.size:
            ci[nm] = {"median": float(np.median(arr[:, j])),
                      "p05": float(np.quantile(arr[:, j], .05)),
                      "p95": float(np.quantile(arr[:, j], .95))}
    return base, ci, int(arr.shape[0])


# ---------------------------------------------------------------- rated bias

def rated_bias_check(cap, zone="left", frequency_ghz=5.0, gap_tol_um=0.001,
                     med_limit_uS=6.0, min_pairs=4):
    """Pair rated-rising vs rated-falling origins on matched gaps.

    Reads the 5 GHz conductance real-part change with this package's own
    end-load calibration and lift/approach correction.
    """
    from nearfieldprobe import materials as M
    header = cap.info
    rc = header.get("rated_control")
    reg = header.get("bridge_register")
    sweep_names = list(cap.sweeps)
    try:
        i_rise = sweep_names.index("rated-rising")
        i_fall = sweep_names.index("rated-falling")
    except ValueError:
        return {"status": "pending", "reason": "rated sweep labels missing",
                "sweeps": sweep_names}
    readings = (rc or {}).get("readings", [])
    bias_by_sweep = {r.get("sweep"): r for r in readings}
    stack = M.open_stack(cap, {}, frequency=frequency_ghz)
    fi = stack.frequency_index
    zm = zone_mask(cap.shape, zone)
    gap0 = stack.gap_um[i_rise]
    gap1 = stack.gap_um[i_fall]
    raw_sup = cap.array("support")[fi]
    cover = cap.array("height_support")
    pair = (zm
            & stack.valid[i_rise] & stack.valid[i_fall]
            & raw_sup[i_rise] & raw_sup[i_fall]
            & cover
            & np.isfinite(gap0) & np.isfinite(gap1)
            & (np.abs(gap0 - gap1) <= gap_tol_um))
    # per-sweep intrinsic material conductance through own lift/approach chain
    stray = stack.tip.stray_si
    f0 = stack.factor[i_rise]
    f1 = stack.factor[i_fall]
    ymat0 = (stack.converted[i_rise] - stray) / np.maximum(f0, 1e-9)
    ymat1 = (stack.converted[i_fall] - stray) / np.maximum(f1, 1e-9)
    g0 = ymat0.real * 1e6
    g1 = ymat1.real * 1e6
    delta = g1 - g0  # falling (prior high 1.4 V -> rated 1.0) minus rising (0.6 -> 1.0)
    d_cal_only = (stack.converted[i_fall].real - stack.converted[i_rise].real) * 1e6
    cells = np.argwhere(pair)
    n_pairs = int(pair.sum())
    out = {
        "package_title": header.get("title"),
        "zone": zone,
        "frequency_ghz": frequency_ghz,
        "coefficient_register": reg["coefficient"] if reg else None,
        "coefficient_source": reg.get("source") if reg else None,
        "rated_control_readings": readings,
        "workcard_rated_bias_V": load_card()["receipt"]["bias_V"],
        "bias_verified_against_card": bool(
            readings and all(abs(float(r["actual_bias_V"]) - load_card()["receipt"]["bias_V"]) < 1e-9
                             for r in readings)),
        "sweep_rising_index": i_rise, "sweep_falling_index": i_fall,
        "gap_tolerance_um": gap_tol_um,
        "paired_origins": n_pairs,
        "min_pairs_required": min_pairs,
        "pair_coordinates_zero_based": [[int(c), int(r)] for r, c in cells],
        "gap_diff_max_um": float(np.max(np.abs(gap0[pair] - gap1[pair]))) if n_pairs else None,
        "gap_rising_median_um": float(np.median(gap0[pair])) if n_pairs else None,
        "gap_falling_median_um": float(np.median(gap1[pair])) if n_pairs else None,
        "signed_delta_conductance_uS": {
            "orientation": "rated-falling minus rated-rising (high-prior approach minus low-prior approach)",
            "per_pair": [float(v) for v in delta[pair]],
            "median": float(np.median(delta[pair])) if n_pairs else None,
            "mean": float(np.mean(delta[pair])) if n_pairs else None,
            "mad": float(1.4826 * np.median(np.abs(delta[pair] - np.median(delta[pair])))) if n_pairs else None,
            "min": float(np.min(delta[pair])) if n_pairs else None,
            "max": float(np.max(delta[pair])) if n_pairs else None,
        },
        "calibrated_admittance_only_delta_median_uS": float(np.median(d_cal_only[pair])) if n_pairs else None,
        "median_limit_uS": med_limit_uS,
    }
    if n_pairs < min_pairs or not readings:
        out["status"] = "pending"
        out["reason"] = ("insufficient paired supported origins or missing bias ledger; "
                         "necessary state/pairing support missing -> supplement")
        out["decision"] = "待补 (pending)"
    else:
        med = out["signed_delta_conductance_uS"]["median"]
        if abs(med) > med_limit_uS:
            out["status"] = "reject"
            out["decision"] = f"退回: |median signed delta|={abs(med):.3f} µS > {med_limit_uS}"
        else:
            out["status"] = "confirm"
            out["decision"] = f"确认: |median signed delta|={abs(med):.3f} µS <= {med_limit_uS}"
    return out
