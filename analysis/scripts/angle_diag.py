#!/usr/bin/env python3
"""Diagnose the angle-coupling mapping that the generated spectra obey."""
import sys, math
sys.path.insert(0, "/workspace/analysis/scripts")
import numpy as np
from scipy.optimize import lsq_linear, least_squares
import guarded_core as gc

specs = {n: gc.zone_spectra(gc.load_capture(n)) for n in ("run-11", "run-12")}
y = {"36": {z: specs["run-11"][z]["y"] for z in ("left", "right")},
     "59": {z: specs["run-12"][z]["y"] for z in ("left", "right")}}
W = gc.W


def global_rss(tm, tf, eta_map):
    """eta_map: dict[(passkey,zone)] -> eta. Build design + bounded linear LS."""
    meta, yall = [], []
    for pk in ("36", "59"):
        for z in ("left", "right"):
            for i in range(5):
                meta.append({"fi": i, "eta": eta_map[(pk, z)]})
            yall.append(y[pk][z])
    yall = np.concatenate(yall)
    D = gc._design(tm, tf, meta)
    A = np.vstack([D.real, D.imag]); yv = np.r_[yall.real, yall.imag]
    r = lsq_linear(A, yv, bounds=(gc.CB_LO, gc.CB_HI))
    return float(np.sum(r.fun**2)), r.x, yall


def best_tau_for_eta(eta_map, n=41):
    taus = np.geomspace(0.004, 0.1, n)
    best = (np.inf, None, None, None)
    for tm in taus:
        for tf in taus:
            rss, c, _ = global_rss(tm, tf, eta_map)
            if rss < best[0]:
                best = (rss, tm, tf, c)
    return best


# 1) card mapping baseline
card_eta = {}
for pk, th in (("36", 36.0), ("59", 59.0)):
    card_eta[(pk, "left")] = math.cos(math.radians(th))**2
    card_eta[(pk, "right")] = math.sin(math.radians(th))**2
rss, tm, tf, c = best_tau_for_eta(card_eta)
print(f"card eta: RSS={rss:.1f} RMS={math.sqrt(rss/40):.3f} taus=({tm:.4f},{tf:.4f}) c={np.round(c,3)}")

# 2) global angle offset delta (same offset applied to both readings)
best_delta = None
for delta in np.arange(-89, 90, 1.0):
    em = {}
    for pk, th in (("36", 36.0 + delta), ("59", 59.0 + delta)):
        em[(pk, "left")] = math.cos(math.radians(th))**2
        em[(pk, "right")] = math.sin(math.radians(th))**2
    rss_d, tm_d, tf_d, c_d = best_tau_for_eta(em, n=21)
    if best_delta is None or rss_d < best_delta[0]:
        best_delta = (rss_d, delta, tm_d, tf_d, c_d)
print(f"best global offset delta={best_delta[1]:.1f} RSS={best_delta[0]:.1f} "
      f"RMS={math.sqrt(best_delta[0]/40):.3f} taus=({best_delta[2]:.4f},"
      f"{best_delta[3]:.4f}) c={np.round(best_delta[4],3)}")

# 3) independent effective angle per pass (complementary etas), coarse grid
best_p = None
for th36 in np.arange(0, 90, 5.0):
    for th59 in np.arange(0, 90, 5.0):
        em = {("36", "left"): math.cos(math.radians(th36))**2,
              ("36", "right"): math.sin(math.radians(th36))**2,
              ("59", "left"): math.cos(math.radians(th59))**2,
              ("59", "right"): math.sin(math.radians(th59))**2}
        rss_d, tm_d, tf_d, c_d = best_tau_for_eta(em, n=15)
        if best_p is None or rss_d < best_p[0]:
            best_p = (rss_d, th36, th59, tm_d, tf_d, c_d)
print(f"best independent angles: th36={best_p[1]:.1f} th59={best_p[2]:.1f} "
      f"RSS={best_p[0]:.1f} RMS={math.sqrt(best_p[0]/40):.3f} "
      f"taus=({best_p[3]:.4f},{best_p[4]:.4f}) c={np.round(best_p[5],3)}")

# 4) zone-specific tau shared across zones but zone amplitudes (Model G2)
print("\nModel G2: shared tau pair, per-zone linear amplitudes over both passes")
for tm, tf in [(0.018, 0.030), (0.030, 0.018), (0.0229, 0.0299), (0.018, 0.0324)]:
    tot = 0
    for z in ("left", "right"):
        meta = []; yall = []
        for pk, th in (("36", 36.0), ("59", 59.0)):
            eta = gc._eta(z, th)
            for i in range(5):
                meta.append({"fi": i, "eta": eta})
            yall.append(y[pk][z])
        yall = np.concatenate(yall)
        D = gc._design(tm, tf, meta)
        A = np.vstack([D.real, D.imag]); yv = np.r_[yall.real, yall.imag]
        r = lsq_linear(A, yv, bounds=(gc.CB_LO, gc.CB_HI))
        tot += np.sum(r.fun**2)
        print(f"  tau=({tm},{tf}) zone={z}: c={np.round(r.x,3)} RMS={math.sqrt(np.sum(r.fun**2)/20):.3f}")
    print(f"  TOTAL RSS={tot:.2f}")
