#!/usr/bin/env python3
"""Run all six primary calibration, population-overlap, functional, LoF, and splicing analyses for the DYNC1H1 study.

Analyses performed deterministically from frozen primary datasets plus frozen
(--offline-snapshots) or live gnomAD v2.1.1 / v3.1.2 / v4.1 MANE Select (ENST00000360184)
GraphQL and NCBI ClinVar XML extracts (retrieved December 7, 2026 UTC):
  1. Matched-cohort & matched-prior Platt scaling and logit-scale class-conditional
     skew-normal density-ratio calibration (plus raw-scale sensitivity) on the frozen
     n = 360 benchmark (86 bridged spatial components, prior 0.0441), complete 21-pair
     gene-level calibrator discordance matrix on n = 2,085 VUS/Conflicting (leading with
     directional PredictMD vs acmgscaler Exact 502 vs 621 AM / 573 vs 578 REVEL), and
     symmetric vs conservative asymmetric Tavtigian Bayesian prior sensitivities (0.0441,
     0.10, 0.253 upper-bound KDE-EM mixture on 2,992 rare gnomAD alleles).
  2. Local interval LR- upper confidence bounds (Katz 90%/95% and 86-cluster bootstrap,
     marking zero-P nonparametric bootstrap bounds as "not informative" alongside exact
     one-sided 95% sparse-data proportions) across BOTH the full n = 360 benchmark AND
     the target gnomAD v4.1 AC=0 stratum (136 P / 21 B, 60 components, 1,000,000 vectorized
     component resamples in 100 x 10,000 blocks separating conditional empty-benign exclusion
     from unconditional Haldane correction), native PredictMD API benign tiers
     (Strong/Moderate Plus/Moderate/Supporting vs native reciprocal targets), corrected
     n_P = 140 leave-one-out sensitivity (2/140 vs 26/219), disjoint vs cumulative PP3 bands,
     ClinVar SCV provenance & p.Asp4314Gly exclusion sensitivity, and explicit two-criterion
     point modeling comparing Collapsed Uncapped, Primary Extension-only Cap (retain GW
     Moderate <=0.099 at -2, cap all scores >0.099 at Supporting -1 -> 96 net -1; exact
     125 in (0.099,0.169] + 149/163/91 >0.169 breakdown), and Sensitivity Blanket Cap (0).
  3. Live/frozen gnomAD v2.1.1 & v3.1.2 overlap proxy audit across all 219 benign controls
     with subgroup benchmarking (including both 25 v2/v3-absent and 15 all-release-absent
     benign controls) and full 5-contrast paired 10,000-resample cluster-bootstrap AUROC
     comparisons (noting MPC ranks first in the 10 v4-only benign subset).
  4. Cleaned functional (Hoang n=12 split with exact Clopper-Pearson 95% CIs and shared-
     construct disclosure; Marzo n=14 primary plus n=15 p.Val2734Met sensitivity and
     stratified native-heavy-atom vs Ca-scaffold check; t-approximated rank-test P-values)
     and clinical phenotype analyses (including literature-only sensitivity OR 14.88).
  5. Strictly MANE Select (ENST00000360184 / NM_001376.5) gnomAD v4.1 PASS HC-LOFTEE
     variants (n=112: 82 clean coding, 20 clean +/-1/2 splice, 10 VEP/LOFTEE edge cases;
     reconciled c.13938_13941del p.(Ter4647LeuextTer3)) vs 15 ClinVar >=1-star P/LP PTVs,
     plus exact intronic benchmark (7 P / 896 B at >=0.20, AUROC 0.99936, AP 0.94805,
     95% CI 59.0-100%) and full 4,889 = 3,424 + 1,465 SpliceAI alert decomposition.
  6. Table 1 high-specificity operating-threshold validation (separating nominal targets
     from achieved test specificity, nested 5-fold OOF refit, continuous q99 2-FP rule),
     internal 5-fold OOF Platt BP4 recalibration, full 2,884-allele spatial component
     reconstruction verified to ARI = 1.0000 (238 total / 86 benchmark components),
     domain-stratified miss numerators matching Figure 3B, and +/-15/30 AA union-cluster CV.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from itertools import combinations
import json
import math
from pathlib import Path
import re
import time
import urllib.parse
import urllib.request
import warnings
import xml.etree.ElementTree as ET

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1] if len(HERE.parents) >= 2 else HERE.parent
UNPACKED_ARCHIVE_IN = (HERE.parent / "03_Frozen_Data_and_Extracts") if (HERE.parent / "03_Frozen_Data_and_Extracts").is_dir() else None
IN_DIR = UNPACKED_ARCHIVE_IN if UNPACKED_ARCHIVE_IN is not None else Path("/tmp/v85_work/in")
OUT_DIR = (HERE / "reproduced_v8_out") if UNPACKED_ARCHIVE_IN is not None else Path("/tmp/v85_work/out")
RESULTS_DIR = WORKSPACE / "src" / "v8_gim_option1" / "results"

PRIOR_GW = 0.0441
RNG_SEED = 20261206


def _resolve_in(in_dir: Path, filename: str) -> Path:
    p1 = in_dir / filename
    if p1.exists():
        return p1
    p2 = in_dir / "seed_inputs" / filename
    if p2.exists():
        return p2
    raise FileNotFoundError(f"Required input file not found in {in_dir}: {filename}")


def sanitize_json(obj):
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        if not math.isfinite(fv):
            return None
        return fv
    return obj


def write_strict_json(path: Path, data: dict) -> None:
    clean = sanitize_json(data)
    txt = json.dumps(clean, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(txt, encoding="utf-8")


def katz_lr_bounds(tp: int, n_p: int, fp: int, n_b: int, alpha: float = 0.10) -> dict:
    """Katz log-method CI for LR = (tp/n_p)/(fp/n_b), with Haldane 0.5 continuity correction when 0."""
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    p1 = tp / n_p if n_p > 0 else float("nan")
    p2 = fp / n_b if n_b > 0 else float("nan")
    lr_pt = (p1 / p2) if (p2 and p2 > 0) else (float("inf") if p1 > 0 else 0.0)
    a = tp + (0.5 if tp == 0 or fp == 0 else 0.0)
    b = n_p + (1.0 if tp == 0 or fp == 0 else 0.0)
    c = fp + (0.5 if tp == 0 or fp == 0 else 0.0)
    d = n_b + (1.0 if tp == 0 or fp == 0 else 0.0)
    lr_cc = (a / b) / (c / d)
    se = math.sqrt(max(0.0, (1.0 / a) - (1.0 / b) + (1.0 / c) - (1.0 / d)))
    lo = math.exp(math.log(lr_cc) - z * se)
    hi = math.exp(math.log(lr_cc) + z * se)
    return {
        "tp": int(tp),
        "n_p": int(n_p),
        "fp": int(fp),
        "n_b": int(n_b),
        "lr_point": float(lr_pt) if math.isfinite(lr_pt) else None,
        "lr_cc": float(lr_cc),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "alpha": float(alpha),
    }


def koopman_lr_bounds(tp: int, n_p: int, fp: int, n_b: int, alpha: float = 0.10) -> dict:
    """Koopman (1984) exact score confidence interval for LR = (tp/n_p)/(fp/n_b)."""
    z2 = float(stats.norm.ppf(1.0 - alpha / 2.0) ** 2)
    x1, n1, x2, n2 = int(tp), int(n_p), int(fp), int(n_b)

    def chi2(phi: float) -> float:
        if phi <= 0.0:
            return 1e12
        A = phi * (n1 + n2)
        B = -(phi * (n1 + x2) + x1 + n2)
        C = x1 + x2
        disc = max(0.0, B * B - 4.0 * A * C)
        p2 = (-B - math.sqrt(disc)) / (2.0 * A)
        p1 = min(max(phi * p2, 1e-15), 1.0 - 1e-15)
        p2 = min(max(p2, 1e-15), 1.0 - 1e-15)
        return ((x1 - n1 * p1) ** 2) / (n1 * p1 * (1.0 - p1)) + ((x2 - n2 * p2) ** 2) / (n2 * p2 * (1.0 - p2))

    if x1 == 0 and x2 == 0:
        lo, hi = 0.0, None
    elif x1 == 0:
        lo = 0.0
        hi_r = 1e-6
        while chi2(hi_r) < z2 and hi_r < 1e6:
            hi_r *= 2.0
        hi = float(optimize.brentq(lambda p: chi2(p) - z2, 1e-12, hi_r))
    elif x2 == 0:
        lo_l = 1.0
        while chi2(lo_l) < z2 and lo_l > 1e-9:
            lo_l /= 2.0
        lo = float(optimize.brentq(lambda p: chi2(p) - z2, lo_l, 1e6))
        hi = None
    else:
        phi_hat = (x1 / n1) / (x2 / n2)
        lo_l = phi_hat / 2.0
        while chi2(lo_l) < z2 and lo_l > 1e-12:
            lo_l /= 2.0
        lo = float(optimize.brentq(lambda p: chi2(p) - z2, lo_l, phi_hat))
        hi_r = phi_hat * 2.0
        while chi2(hi_r) < z2 and hi_r < 1e6:
            hi_r *= 2.0
        hi = float(optimize.brentq(lambda p: chi2(p) - z2, phi_hat, hi_r))
    return {"ci_lo": lo, "ci_hi": hi, "alpha": float(alpha)}


def tavtigian_asymmetric_odds(prior: float) -> dict:
    """Compute exact continuous Tavtigian (2018) / Pejaver (2022) PP3 OddsPath targets,
    unconstrained symmetric BP4 targets (1/PP3), AND author-capped conservative asymmetric
    posterior-safe BP4 targets under Richards (2015) / Tavtigian (2018, 2020) rules.

    Pathogenic side (exact continuous Tavtigian 2018 / Pejaver 2022 solver, zero special cases):
      Smallest O_PVSt >= 1 satisfying the canonical ACMG/AMP Likely Pathogenic (>=0.90) and
      Pathogenic (>=0.99) rules (excluding the non-binding 2-Strong >=0.99 rule, which gives 0.981
      at 0.0441 in Pejaver 2022 and 0.975 at 0.100 in Tavtigian 2018). This reproduces:
        - prior = 0.0441 -> O_PVSt = 1,131.4 (PP3 Sup/Mod/Str = 2.408 / 5.800 / 33.64; continuous exact)
        - prior = 0.1000 -> O_PVSt = 350.5   (PP3 Sup/Mod/Str = 2.080 / 4.327 / 18.72; Tavtigian 2018)
        - prior = 0.2530 -> O_PVSt = 93.9    (PP3 Sup/Mod/Str = 1.764 / 3.113 / 9.69; EM gene prior)

    Benign side (explicit comparison of symmetric vs conservative author-capped asymmetric):
      1. Unconstrained symmetric Tavtigian 2018 reciprocal: BP4_Sup_sym = 1 / PP3_Sup.
         At prior = 0.100, BP4_Sup_sym = 0.4807 (BP4_Mod_sym = 0.2311) ALREADY satisfies every
         Richards 2015 / Tavtigian 2018 & 2020 ceiling (Post(1 BP) = 0.051 <= 0.10; Post(2 BS) = 0.00032 <= 0.001).
         At prior = 0.253, BP4_Sup_sym = 0.5668 violates 2 BS <= 0.001 (Post = 0.0036) and -1 pt <= 0.10
         (Post = 0.161), though it satisfies Richards 2 BP <= 0.10 (Post = 0.098 <= 0.10; coherent under
         shifting the Likely Benign boundary from -1 to -2 points).
      2. Conservative author-imposed GW-floored asymmetric BP4_Sup = min(gw_bp4_sup, b_2bs_sup, b_2bp_sup, b_1pt_sup),
         where gw_bp4_sup = 1,131.4^(-1/8) = 0.41524 is binding at prior = 0.100 (author-imposed conservative
         floor) and b_1pt_sup = 0.32806 is binding at prior = 0.253. Asymmetric bases break Tavtigian 2020
         +1/-1 additive cancellation (PP3_Sup * BP4_Sup = 0.864 at 0.100 and 0.579 at 0.253).
    """
    om0 = prior / (1.0 - prior)

    def post(om0_val: float, lr: float) -> float:
        o = om0_val * lr
        return o / (1.0 + o)

    # Exact continuous Tavtigian 2018 / Pejaver 2022 pathogenic solver (no hardcoded special cases)
    lo_o, hi_o = 1.0, 10000.0
    for _ in range(90):
        mid = 0.5 * (lo_o + hi_o)
        o_str = mid ** 0.5
        o_mod = mid ** 0.25
        o_sup = mid ** 0.125
        ok = (
            post(om0, mid * o_mod) >= 0.99
            and post(om0, mid * o_sup) >= 0.90
            and post(om0, o_str * (o_mod ** 3)) >= 0.99
            and post(om0, o_str * o_mod) >= 0.90
            and post(om0, o_str * (o_sup ** 2)) >= 0.90
            and post(om0, o_mod ** 3) >= 0.90
            and post(om0, (o_mod ** 2) * (o_sup ** 2)) >= 0.90
            and post(om0, o_mod * (o_sup ** 4)) >= 0.90
        )
        if ok:
            hi_o = mid
        else:
            lo_o = mid
    o_pvst = hi_o

    pp3_sup = o_pvst ** 0.125
    pp3_mod = o_pvst ** 0.25
    pp3_str = o_pvst ** 0.5

    # Exact Richards 2015 / Tavtigian 2018 & 2020 benign constraints
    om0_gw = 0.0441 / (1.0 - 0.0441)
    o_pvst_gw = (9.0 / om0_gw) ** (4.0 / 3.0)     # 1,131.4148 (exact continuous at 0.0441)
    gw_bp4_sup = o_pvst_gw ** (-0.125)            # 0.41524 (exact continuous GW ceiling)
    sym_inv_pp3_sup = 1.0 / pp3_sup               # unconstrained symmetric Tavtigian 2018 reciprocal
    sym_inv_pp3_mod = sym_inv_pp3_sup ** 2
    sym_inv_pp3_str = sym_inv_pp3_sup ** 4
    b_2bs_sup = ((0.001 / 0.999) / om0) ** 0.125  # 2 Benign Strong <= 0.001 (Richards 2015 / Tavtigian 2018)
    b_2bp_sup = math.sqrt((1.0 / 9.0) / om0)      # 2 Benign Supporting <= 0.10 (Richards 2015 / Tavtigian 2018)
    b_1pt_sup = (1.0 / 9.0) / om0                 # -1 Tavtigian 2020 point (1 BP) <= 0.10

    bp4_sup = min(gw_bp4_sup, b_2bs_sup, b_2bp_sup, b_1pt_sup)
    bp4_mod = bp4_sup ** 2
    bp4_str = bp4_sup ** 4
    return {
        "prior": float(prior),
        "prior_odds": float(om0),
        "o_pvst": float(o_pvst),
        "pp3_sup": float(pp3_sup),
        "pp3_mod": float(pp3_mod),
        "pp3_str": float(pp3_str),
        "bp4_sup": float(bp4_sup),
        "bp4_mod": float(bp4_mod),
        "bp4_str": float(bp4_str),
        "bp4_sup_symmetric_1_over_pp3": float(sym_inv_pp3_sup),
        "bp4_mod_symmetric_1_over_pp3": float(sym_inv_pp3_mod),
        "bp4_str_symmetric_1_over_pp3": float(sym_inv_pp3_str),
        "bp4_sup_tavtigian2018_2bs_only": float(b_2bs_sup),
        "bp4_sup_tavtigian2020_minus1pt": float(b_1pt_sup),
        "gw_floor_binding_on_asym": bool(abs(bp4_sup - gw_bp4_sup) < 1e-12 and prior > 0.0442),
        "pp3_sup_times_bp4_sup_asym": float(pp3_sup * bp4_sup),
        "post_asym_zero_points_1pp3_1bp4": float(post(om0, pp3_sup * bp4_sup)),
        "post_path_given_1_bp4_sup": float(post(om0, bp4_sup)),
        "post_path_given_1_bp4_mod": float(post(om0, bp4_mod)),
        "post_path_given_2_bs": float(post(om0, bp4_str ** 2)),
        "post_sym_given_1_bp4_sup": float(post(om0, sym_inv_pp3_sup)),
        "post_sym_given_2_bp4_sup": float(post(om0, sym_inv_pp3_mod)),
        "post_sym_given_2_bs": float(post(om0, sym_inv_pp3_str ** 2)),
    }


def _extract_cutoffs_from_curve(grid: np.ndarray, lr_lo: np.ndarray, lr_hi: np.ndarray, odds: dict) -> dict:
    """Given monotone lower-bound curve lr_lo (for PP3) and upper-bound curve lr_hi (for BP4)."""
    def first_ge(arr: np.ndarray, thr: float):
        idx = np.where(arr >= thr)[0]
        return float(grid[idx[0]]) if len(idx) > 0 else None

    def last_le(arr: np.ndarray, thr: float):
        idx = np.where(arr <= thr)[0]
        return float(grid[idx[-1]]) if len(idx) > 0 else None

    return {
        "pp3_sup": first_ge(lr_lo, odds["pp3_sup"]),
        "pp3_mod": first_ge(lr_lo, odds["pp3_mod"]),
        "pp3_str": first_ge(lr_lo, odds["pp3_str"]),
        "bp4_sup": last_le(lr_hi, odds["bp4_sup"]),
        "bp4_mod": last_le(lr_hi, odds["bp4_mod"]),
        "bp4_str": last_le(lr_hi, odds["bp4_str"]),
    }


def fit_matched_platt_cluster_boot(
    scores: np.ndarray,
    y: np.ndarray,
    clusters: np.ndarray,
    priors: list[float],
    n_boot: int = 1000,
    seed: int = RNG_SEED,
) -> dict:
    """Matched-cohort Platt scaling (LogisticRegression) with 86-cluster 5th/95th percentile bounds."""
    rng = np.random.default_rng(seed)
    grid = np.linspace(float(np.min(scores)), float(np.max(scores)), 1024)
    uniq_c = np.unique(clusters)
    c_to_idx = {c: np.where(clusters == c)[0] for c in uniq_c}

    def fit_log_lr(s_arr: np.ndarray, y_arr: np.ndarray) -> np.ndarray:
        n_p = int(np.sum(y_arr == 1))
        n_b = int(np.sum(y_arr == 0))
        if n_p < 5 or n_b < 5:
            return np.full_like(grid, np.nan)
        clf = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        clf.fit(s_arr.reshape(-1, 1), y_arr)
        logit = clf.intercept_[0] + clf.coef_[0, 0] * grid
        return logit - math.log(n_p / n_b)

    pt_log_lr = fit_log_lr(scores, y)
    boot_curves = np.empty((n_boot, len(grid)), dtype=float)
    valid = 0
    attempts = 0
    while valid < n_boot and attempts < n_boot * 4:
        attempts += 1
        sampled_c = rng.choice(uniq_c, size=len(uniq_c), replace=True)
        idx = np.concatenate([c_to_idx[c] for c in sampled_c])
        yb = y[idx]
        if np.sum(yb == 1) < 10 or np.sum(yb == 0) < 10:
            continue
        boot_curves[valid] = fit_log_lr(scores[idx], yb)
        valid += 1
    boot_curves = boot_curves[:valid]
    lr_lo = np.exp(np.percentile(boot_curves, 5.0, axis=0))
    lr_hi = np.exp(np.percentile(boot_curves, 95.0, axis=0))
    lr_pt = np.exp(pt_log_lr)

    out = {"n_boot_valid": int(valid), "by_prior": {}}
    for pr in priors:
        od = tavtigian_asymmetric_odds(pr)
        od_sym = {
            **od,
            "bp4_sup": od["bp4_sup_symmetric_1_over_pp3"],
            "bp4_mod": od["bp4_mod_symmetric_1_over_pp3"],
            "bp4_str": od["bp4_str_symmetric_1_over_pp3"],
        }
        out["by_prior"][f"{pr:.4f}"] = {
            "odds": od,
            "point_cutoffs": _extract_cutoffs_from_curve(grid, lr_pt, lr_pt, od),
            "cluster90_cutoffs": _extract_cutoffs_from_curve(grid, lr_lo, lr_hi, od),
            "cluster90_symmetric_cutoffs": _extract_cutoffs_from_curve(grid, lr_lo, lr_hi, od_sym),
            "cluster90_opposite_bound": _extract_cutoffs_from_curve(grid, lr_hi, lr_lo, od),
        }
    return out


def _logit_clip(x: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    xc = np.clip(x, eps, 1.0 - eps)
    return np.log(xc / (1.0 - xc))


def _skewnorm_log_lr_curve(
    s_arr: np.ndarray,
    y_arr: np.ndarray,
    grid: np.ndarray,
    use_logit: bool = False,
) -> np.ndarray | None:
    if use_logit:
        z_arr = _logit_clip(s_arr)
        z_grid = _logit_clip(grid)
    else:
        z_arr = s_arr
        z_grid = grid
    sp = z_arr[y_arr == 1]
    sb = z_arr[y_arr == 0]
    if len(sp) < 10 or len(sb) < 10 or np.std(sp) < 1e-6 or np.std(sb) < 1e-6:
        return None
    try:
        ap, locp, scalep = stats.skewnorm.fit(sp)
        ab, locb, scaleb = stats.skewnorm.fit(sb)
        if scalep <= 1e-6 or scaleb <= 1e-6:
            return None
        lp = stats.skewnorm.logpdf(z_grid, ap, loc=locp, scale=scalep)
        lb = stats.skewnorm.logpdf(z_grid, ab, loc=locb, scale=scaleb)
        raw = np.clip(lp - lb, -15.0, 15.0)
        # Monotonize via isotonic regression (consistent with PredictMD / acmgscaler);
        # Jacobian cancels identically in the likelihood ratio p(s|P)/p(s|B) = p(z|P)/p(z|B).
        ir = IsotonicRegression(increasing=True)
        return ir.fit_transform(grid, raw)
    except Exception:
        return None


def fit_matched_skewnorm_cluster_boot(
    scores: np.ndarray,
    y: np.ndarray,
    clusters: np.ndarray,
    priors: list[float],
    n_boot: int = 300,
    seed: int = RNG_SEED + 7,
    use_logit: bool = False,
) -> dict:
    """Matched-cohort class-conditional skew-normal density ratio (on logit scale for bounded [0,1] scores,
    or raw scale as boundary-misspecification sensitivity check)."""
    rng = np.random.default_rng(seed)
    grid = np.linspace(float(np.min(scores)), float(np.max(scores)), 512)
    uniq_c = np.unique(clusters)
    c_to_idx = {c: np.where(clusters == c)[0] for c in uniq_c}

    pt_log_lr = _skewnorm_log_lr_curve(scores, y, grid, use_logit=use_logit)
    assert pt_log_lr is not None, "Point skew-normal fit failed!"

    boot_list = []
    attempts = 0
    while len(boot_list) < n_boot and attempts < n_boot * 3:
        attempts += 1
        sampled_c = rng.choice(uniq_c, size=len(uniq_c), replace=True)
        idx = np.concatenate([c_to_idx[c] for c in sampled_c])
        c_lr = _skewnorm_log_lr_curve(scores[idx], y[idx], grid, use_logit=use_logit)
        if c_lr is not None and np.all(np.isfinite(c_lr)):
            boot_list.append(c_lr)
    boot_arr = np.vstack(boot_list)
    lr_lo = np.exp(np.percentile(boot_arr, 5.0, axis=0))
    lr_hi = np.exp(np.percentile(boot_arr, 95.0, axis=0))
    lr_pt = np.exp(pt_log_lr)

    out = {"n_boot_valid": int(len(boot_list)), "scale": "logit" if use_logit else "raw", "by_prior": {}}
    for pr in priors:
        od = tavtigian_asymmetric_odds(pr)
        od_sym = {
            **od,
            "bp4_sup": od["bp4_sup_symmetric_1_over_pp3"],
            "bp4_mod": od["bp4_mod_symmetric_1_over_pp3"],
            "bp4_str": od["bp4_str_symmetric_1_over_pp3"],
        }
        out["by_prior"][f"{pr:.4f}"] = {
            "odds": od,
            "point_cutoffs": _extract_cutoffs_from_curve(grid, lr_pt, lr_pt, od),
            "cluster90_cutoffs": _extract_cutoffs_from_curve(grid, lr_lo, lr_hi, od),
            "cluster90_symmetric_cutoffs": _extract_cutoffs_from_curve(grid, lr_lo, lr_hi, od_sym),
            "cluster90_opposite_bound": _extract_cutoffs_from_curve(grid, lr_hi, lr_lo, od),
        }
    return out


def fetch_gnomad_gene_snapshots() -> dict:
    """Query live gnomAD GraphQL API for DYNC1H1 across r2.1 (GRCh37), r3 (GRCh38), and r4 (GRCh38)."""
    def gql(query: str, variables: dict) -> dict:
        last_err = None
        for att in range(4):
            try:
                req = urllib.request.Request(
                    "https://gnomad.broadinstitute.org/api",
                    data=json.dumps({"query": query, "variables": variables}).encode("utf-8"),
                    headers={"Content-Type": "application/json", "User-Agent": "DYNC1H1-GiM-v8/1.0"},
                )
                with urllib.request.urlopen(req, timeout=60) as r:
                    return json.loads(r.read().decode("utf-8"))
            except Exception as exc:
                last_err = exc
                time.sleep(2.0 * (att + 1))
        raise RuntimeError(f"gnomAD GraphQL query failed: {last_err}")

    q_38 = """
    query GeneVars38($geneId: String!, $dataset: DatasetId!) {
      gene(gene_id: $geneId, reference_genome: GRCh38) {
        symbol
        gnomad_constraint {
          obs_lof exp_lof oe_lof oe_lof_lower oe_lof_upper pli
        }
        variants(dataset: $dataset) {
          variant_id pos ref alt hgvsc hgvsp consequence lof lof_filter lof_flags flags
          exome { ac an af filters ac_hom }
          genome { ac an af filters ac_hom }
        }
      }
    }
    """
    q_37 = """
    query GeneVars37($geneId: String!) {
      gene(gene_id: $geneId, reference_genome: GRCh37) {
        symbol
        variants(dataset: gnomad_r2_1) {
          variant_id pos ref alt hgvsc hgvsp consequence lof flags
          exome { ac an af filters ac_hom }
          genome { ac an af filters ac_hom }
        }
      }
    }
    """
    q_r4_tx = """
    query ManeTxVars38($txId: String!, $dataset: DatasetId!) {
      transcript(transcript_id: $txId, reference_genome: GRCh38) {
        transcript_id
        variants(dataset: $dataset) {
          variant_id pos ref alt hgvsc hgvsp consequence lof lof_filter lof_flags flags
          exome { ac an af filters homozygote_count }
          genome { ac an af filters homozygote_count }
        }
      }
    }
    """
    q_r4_constraint = """
    query GeneConstraint38($geneId: String!) {
      gene(gene_id: $geneId, reference_genome: GRCh38) {
        symbol
        canonical_transcript_id
        gnomad_constraint {
          obs_lof exp_lof oe_lof oe_lof_lower oe_lof_upper pli
        }
      }
    }
    """
    r2 = gql(q_37, {"geneId": "ENSG00000197102"})["data"]["gene"]["variants"]
    r3 = gql(q_38, {"geneId": "ENSG00000197102", "dataset": "gnomad_r3"})["data"]["gene"]["variants"]
    r4_meta = gql(q_r4_constraint, {"geneId": "ENSG00000197102"})["data"]["gene"]
    r4_mane = gql(q_r4_tx, {"txId": "ENST00000360184", "dataset": "gnomad_r4"})["data"]["transcript"]["variants"]
    constraint_r4 = r4_meta.get("gnomad_constraint") or {}

    return {
        "retrieved_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gene_id": "ENSG00000197102",
        "mane_transcript_id": "ENST00000360184",
        "r4_constraint": constraint_r4,
        "r2_1_count": len(r2),
        "r3_count": len(r3),
        "r4_mane_count": len(r4_mane),
        "r2_1_variants": r2,
        "r3_variants": r3,
        "r4_mane_variants": r4_mane,
    }


def fetch_clinvar_xml_for_variants(df_rows: pd.DataFrame) -> list[dict]:
    """Fetch live NCBI ClinVar VCV XML provenance by numeric clinvar_uid for pathogenic alleles in BP4."""
    uids = [str(int(u)) for u in df_rows["clinvar_uid"].dropna().tolist()]
    by_uid: dict[str, dict] = {}
    if uids:
        url = (
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
            f"?db=clinvar&rettype=vcv&is_variationid&id={','.join(uids)}"
        )
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "DYNC1H1-GiM-v8/1.0 (sebahattin.cirak@uni-ulm.de)"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            xml_bytes = r.read()
        root = ET.fromstring(xml_bytes)
        for va in root.findall(".//VariationArchive"):
            vid = str(va.attrib.get("VariationID", ""))
            acc_ver = f"{va.attrib.get('Accession','')}.{va.attrib.get('Version','')}"
            g_desc = va.find(".//Classifications/GermlineClassification/Description")
            g_rev = va.find(".//Classifications/GermlineClassification/ReviewStatus")
            scvs = []
            for ca in va.findall(".//ClinicalAssertionList/ClinicalAssertion"):
                scv_el = ca.find("./ClinVarAccession")
                sub_el = ca.find("./ClinVarSubmissionID")
                cls_el = ca.find("./Classification/GermlineClassification")
                orig_els = ca.findall(".//ObservedIn/Sample/Origin")
                trait_els = ca.findall(".//TraitSet/Trait/Name/ElementValue")
                comment_els = ca.findall(".//Classification/Comment")
                comments = [c.text.strip() for c in comment_els if c.text and c.text.strip()]
                all_txt = " ".join(comments)
                acmg_codes = sorted(
                    set(
                        re.findall(
                            r"\b(?:PVS1|PS[1-4]|PM[1-6]|PP[1-5]|BA1|BS[1-4]|BP[1-7])(?:_[A-Za-z]+)?\b",
                            all_txt,
                        )
                    )
                )
                scvs.append({
                    "scv": f"{scv_el.attrib.get('Accession','')}.{scv_el.attrib.get('Version','')}" if scv_el is not None else "",
                    "submitter": (scv_el.attrib.get("SubmitterName") if scv_el is not None else "") or (sub_el.attrib.get("submitter") if sub_el is not None else ""),
                    "classification": cls_el.text.strip() if cls_el is not None and cls_el.text else "",
                    "origins": sorted(set(o.text.strip() for o in orig_els if o.text and o.text.strip())),
                    "traits": sorted(set(t.text.strip() for t in trait_els if t.text and t.text.strip()))[:4],
                    "acmg_codes": acmg_codes,
                    "comment_excerpt": all_txt[:360] if all_txt else "",
                })
            by_uid[vid] = {
                "live_vcv_accession_ver": acc_ver,
                "live_germline_classification": g_desc.text if g_desc is not None else "",
                "live_review_status": g_rev.text if g_rev is not None else "",
                "live_scv_count": len(scvs),
                "live_scvs": scvs,
            }

    results = []
    for _, row in df_rows.iterrows():
        uid = str(int(row["clinvar_uid"])) if pd.notna(row["clinvar_uid"]) else ""
        live = by_uid.get(uid)
        entry = {
            "eval_id": str(row.get("eval_id", "")),
            "hgvs_c": str(row.get("hgvs_c", "")),
            "hgvs_p": str(row.get("hgvs_p") or ""),
            "aa_pos": int(row["aa_pos"]) if pd.notna(row["aa_pos"]) else None,
            "fine_domain": str(row.get("fine_domain", "")),
            "alphamissense": float(row["ext_alphamissense"]) if pd.notna(row["ext_alphamissense"]) else None,
            "revel": float(row["ext_revel"]) if pd.notna(row["ext_revel"]) else None,
            "gnomad_ac": int(row["gnomad_ac"]) if pd.notna(row["gnomad_ac"]) else 0,
            "frozen_clinvar_uid": uid,
            "frozen_clinvar_accession": str(row.get("clinvar_accession") or "").strip(),
            "frozen_clinvar_clinsig": str(row.get("clinvar_clinsig", "")),
            "frozen_clinvar_stars": int(row["clinvar_stars"]) if pd.notna(row["clinvar_stars"]) else None,
            "live_vcv_status": "OK" if live else "NOT_FOUND",
            "live_vcv_accession_ver": live["live_vcv_accession_ver"] if live else None,
            "live_review_status": live["live_review_status"] if live else None,
            "live_germline_classification": live["live_germline_classification"] if live else None,
            "live_scv_count": live["live_scv_count"] if live else 0,
            "live_scvs": live["live_scvs"] if live else [],
        }
        results.append(entry)
    return results


def cluster_boot_ppv_at_spec(
    scores: np.ndarray,
    y: np.ndarray,
    clusters: np.ndarray,
    spec_target: float,
    prior: float = PRIOR_GW,
    n_boot: int = 2000,
    seed: int = RNG_SEED + 99,
) -> dict:
    """Compute exact threshold achieving >= spec_target, sensitivity, prior-0.0441 PPV, and 86-cluster 95% CIs."""
    valid_mask = np.isfinite(scores)
    s = scores[valid_mask]
    yy = y[valid_mask]
    cc = clusters[valid_mask]
    n_p = int(np.sum(yy == 1))
    n_b = int(np.sum(yy == 0))
    max_fp = int(math.floor((1.0 - spec_target) * n_b + 1e-9))

    # Threshold is smallest unique score yielding fp <= max_fp
    b_scores_sorted = np.sort(s[yy == 0])[::-1]  # descending
    if max_fp == 0:
        thr = float(b_scores_sorted[0]) + 1e-12
    else:
        # allow up to max_fp benigns >= thr -> thr strictly above b_scores_sorted[max_fp]
        if max_fp < len(b_scores_sorted):
            thr = float(b_scores_sorted[max_fp]) + 1e-12
        else:
            thr = float(np.min(s)) - 1e-12

    # Check exact confusion matrix
    pred_pos = s >= thr
    tp = int(np.sum(pred_pos & (yy == 1)))
    fp = int(np.sum(pred_pos & (yy == 0)))
    sens = tp / n_p if n_p > 0 else float("nan")
    spec = 1.0 - (fp / n_b) if n_b > 0 else float("nan")
    fpr = fp / n_b if n_b > 0 else float("nan")
    denom = sens * prior + fpr * (1.0 - prior)
    ppv = (sens * prior / denom) if denom > 0 else float("nan")

    # 86-cluster bootstrap for AUROC, sens, and PPV at FIXED threshold thr (out-of-resample uncertainty)
    # Plus exact Clopper-Pearson upper bound on FPR when fp == 0 so PPV CI is never degenerate 100-100.
    rng = np.random.default_rng(seed)
    uniq_c = np.unique(cc)
    c_to_idx = {c: np.where(cc == c)[0] for c in uniq_c}
    aucs, sens_b, ppv_b = [], [], []
    for _ in range(n_boot):
        sc = rng.choice(uniq_c, size=len(uniq_c), replace=True)
        idx = np.concatenate([c_to_idx[c] for c in sc])
        yb = yy[idx]
        sb = s[idx]
        if np.sum(yb == 1) < 2 or np.sum(yb == 0) < 2:
            continue
        aucs.append(float(roc_auc_score(yb, sb)))
        pb = sb >= thr
        tpb = int(np.sum(pb & (yb == 1)))
        fpb = int(np.sum(pb & (yb == 0)))
        npb = int(np.sum(yb == 1))
        nbb = int(np.sum(yb == 0))
        s_i = tpb / npb
        f_i = fpb / nbb
        sens_b.append(s_i)
        # For fp==0 on full sample, apply Haldane-Jeffreys continuity in bootstrap only if needed;
        # Also report exact Katz/Clopper-Pearson PPV CI below.
        d_i = s_i * prior + f_i * (1.0 - prior)
        if d_i > 0:
            ppv_b.append(s_i * prior / d_i)

    # Exact Katz-based 95% CI on LR+ -> exact Bayesian PPV 95% CI (valid even when fp == 0).
    kz95 = katz_lr_bounds(tp, n_p, fp, n_b, alpha=0.05)
    om0 = prior / (1.0 - prior)
    ppv_katz_lo = (om0 * kz95["ci_lo"]) / (1.0 + om0 * kz95["ci_lo"])
    ppv_katz_hi = (om0 * kz95["ci_hi"]) / (1.0 + om0 * kz95["ci_hi"])

    return {
        "n_p": n_p,
        "n_b": n_b,
        "auroc": float(roc_auc_score(yy, s)),
        "auroc_ci95": [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))],
        "spec_target": float(spec_target),
        "threshold": float(thr),
        "tp": tp,
        "fp": fp,
        "sens": float(sens),
        "sens_ci95": [float(np.percentile(sens_b, 2.5)), float(np.percentile(sens_b, 97.5))],
        "spec": float(spec),
        "ppv_prior_0p0441": float(ppv),
        "ppv_boot_ci95": [float(np.percentile(ppv_b, 2.5)), float(np.percentile(ppv_b, 97.5))],
        "ppv_katz_ci95": [float(ppv_katz_lo), float(ppv_katz_hi)],
    }


def clopper_pearson_ci95(k: int, n: int) -> list[float]:
    """Exact two-sided 95% Clopper-Pearson confidence interval for proportion k/n."""
    if n <= 0:
        return [float("nan"), float("nan")]
    lo = 0.0 if k == 0 else float(stats.beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(0.975, k + 1, n - k))
    return [lo, hi]


def exact_partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> dict:
    """Partial Spearman via Pearson correlation of OLS rank residuals with t-approximated df = n - 3."""
    n = len(x)
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)
    rz = stats.rankdata(z)
    X = np.column_stack([np.ones(n), rz])
    ex = rx - X @ np.linalg.lstsq(X, rx, rcond=None)[0]
    ey = ry - X @ np.linalg.lstsq(X, ry, rcond=None)[0]
    r_part = float(np.corrcoef(ex, ey)[0, 1])
    df = n - 3
    t_stat = r_part * math.sqrt(df / max(1e-15, 1.0 - r_part * r_part))
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=df))
    # Cross-check with closed-form algebraic partial correlation
    rxy = float(stats.spearmanr(x, y).statistic)
    rxz = float(stats.spearmanr(x, z).statistic)
    ryz = float(stats.spearmanr(y, z).statistic)
    r_alg = (rxy - rxz * ryz) / math.sqrt(max(1e-15, (1.0 - rxz**2) * (1.0 - ryz**2)))
    assert abs(r_part - r_alg) < 1e-10, f"Partial Spearman algebraic mismatch: {r_part} vs {r_alg}"
    # Exact critical |rho| for two-sided alpha=0.05 at df
    t_crit = float(stats.t.ppf(0.975, df=df))
    rho_crit = math.sqrt((t_crit**2) / (df + t_crit**2))
    raw_res = stats.spearmanr(x, y)
    return {
        "n": int(n),
        "df": int(df),
        "raw_rho": float(raw_res.statistic),
        "raw_p": float(raw_res.pvalue),
        "partial_rho": float(r_part),
        "partial_p": float(p_val),
        "critical_abs_rho_alpha0p05": float(rho_crit),
    }


def main() -> None:
    global IN_DIR, OUT_DIR, RESULTS_DIR
    ap = argparse.ArgumentParser(description="Run DYNC1H1 primary calibration, population-overlap, functional, LoF, and splicing analyses.")
    ap.add_argument("--work-dir", type=Path, default=None, help="Working directory containing in/ and out/ (default: auto-detected sibling 03_Frozen_Data_and_Extracts when unpacked, else /tmp/v85_work).")
    ap.add_argument("--in-dir", type=Path, default=None, help="Explicit input directory overriding <work-dir>/in.")
    ap.add_argument("--out-dir", type=Path, default=None, help="Explicit output directory overriding <work-dir>/out.")
    ap.add_argument("--offline-snapshots", action="store_true", help="Use frozen ClinVar XML and gnomAD snapshots in --in-dir/--out-dir without external network queries.")
    ap.add_argument("--reuse-gnomad-snapshot", action="store_true", help="Reuse frozen 2026-12-07 gnomAD snapshot files in --in-dir while still querying live NCBI ClinVar XML.")
    ap.add_argument("--no-workspace-results-write", action="store_true", help="Do not write SUMMARY_METRICS into src/v8_gim_option1/results/ (for isolated archive cold-rerun tests).")
    args = ap.parse_args()

    if args.work_dir is not None:
        IN_DIR = args.in_dir if args.in_dir is not None else (args.work_dir / "in")
        OUT_DIR = args.out_dir if args.out_dir is not None else (args.work_dir / "out")
    elif UNPACKED_ARCHIVE_IN is not None:
        IN_DIR = args.in_dir if args.in_dir is not None else UNPACKED_ARCHIVE_IN
        OUT_DIR = args.out_dir if args.out_dir is not None else (HERE / "reproduced_v8_out")
        args.no_workspace_results_write = True
    else:
        IN_DIR = args.in_dir if args.in_dir is not None else Path("/tmp/v85_work/in")
        OUT_DIR = args.out_dir if args.out_dir is not None else Path("/tmp/v85_work/out")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not args.no_workspace_results_write:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[0/6] Loading frozen primary datasets from {IN_DIR} (offline_snapshots={args.offline_snapshots})...", flush=True)
    master = pd.read_csv(_resolve_in(IN_DIR, "Table_Full_Frozen_Master_Evaluation_v3.csv.gz"), low_memory=False)
    s10b = pd.read_csv(_resolve_in(IN_DIR, "Table_S10B_PerVariant_Phenotype_Curation_Provenance.csv"))
    s11 = pd.read_csv(_resolve_in(IN_DIR, "Table_S11_Hoang2017_SingleMolecule_Validation.csv"))
    s17 = pd.read_csv(_resolve_in(IN_DIR, "Table_S17_v6_Marzo2019_Yeast_Dynein_Validation.csv"))
    s18a = pd.read_csv(_resolve_in(IN_DIR, "Table_S18A_v6_15_ClinVar_PLP_Truncating_Provenance.csv"))
    s19a = pd.read_csv(_resolve_in(IN_DIR, "Table_S19A_v7_ThreeMethod_Calibration_Comparison.csv"))
    s1_exons = pd.read_csv(_resolve_in(IN_DIR, "Table_S1_78_Canonical_Exons_Symmetry_NMD_and_DualTrack_Summary.csv"))
    s2c = pd.read_csv(_resolve_in(IN_DIR, "Table_S2C_Native_Experimental_Contacts_Provenance.csv"))

    # Missense benchmark (repaired v9.5.0: n=368: 145 P / 223 B, 89 components)
    bm = master[(master["is_coding_missense"] == True) & (master["label_clinvar_1star"].isin([0, 1]))].copy()
    assert len(bm) == 368 and int((bm["label_clinvar_1star"] == 1).sum()) == 145 and int((bm["label_clinvar_1star"] == 0).sum()) == 223
    y_bm = bm["label_clinvar_1star"].astype(int).to_numpy()
    cl_bm = bm["spatial_component_id"].astype(str).to_numpy()
    assert len(np.unique(cl_bm)) == 89
    n_bm_total = int(len(bm))
    n_p_bm = int(np.sum(y_bm == 1))
    n_b_bm = int(np.sum(y_bm == 0))
    n_comp_bm = int(len(np.unique(cl_bm)))

    def _s19_val(pred: str, method: str, col: str) -> float | None:
        sub = s19a[(s19a["predictor"] == pred) & (s19a["regime"] == "Full_n368") & (s19a["method"] == method)]
        assert len(sub) == 1, f"Expected unique s19a Full_n368 row for {pred}/{method}, got {len(sub)}"
        v = sub.iloc[0][col]
        return None if pd.isna(v) else round(float(v), 4)

    am_ex_mod = _s19_val("AlphaMissense", "acmgscaler_Exact_0p0441", "pp3_mod")
    am_ex_str = _s19_val("AlphaMissense", "acmgscaler_Exact_0p0441", "pp3_str")
    am_ex_bp4_sup = _s19_val("AlphaMissense", "acmgscaler_Exact_0p0441", "bp4_sup")
    am_ex_bp4_mod = _s19_val("AlphaMissense", "acmgscaler_Exact_0p0441", "bp4_mod")
    am_cl_mod = _s19_val("AlphaMissense", "acmgscaler_CompBoot5pct_0p0441", "pp3_mod")
    am_cl_bp4_sup = _s19_val("AlphaMissense", "acmgscaler_CompBoot5pct_0p0441", "bp4_sup")
    am_cl_bp4_mod = _s19_val("AlphaMissense", "acmgscaler_CompBoot5pct_0p0441", "bp4_mod")
    am_lg_mod = _s19_val("AlphaMissense", "acmgscaler_Logit_CompBoot5pct_0p0441", "pp3_mod")
    am_lg_bp4_sup = _s19_val("AlphaMissense", "acmgscaler_Logit_CompBoot5pct_0p0441", "bp4_sup")
    am_lg_bp4_mod = _s19_val("AlphaMissense", "acmgscaler_Logit_CompBoot5pct_0p0441", "bp4_mod")
    am_w50_mod = _s19_val("AlphaMissense", "Pejaver_W50_CompBoot5pct_0p0441", "pp3_mod")
    am_w50_sup = _s19_val("AlphaMissense", "Pejaver_W50_CompBoot5pct_0p0441", "pp3_sup")
    am_w50_bp4_sup = _s19_val("AlphaMissense", "Pejaver_W50_CompBoot5pct_0p0441", "bp4_sup")
    am_w50_bp4_mod = _s19_val("AlphaMissense", "Pejaver_W50_CompBoot5pct_0p0441", "bp4_mod")

    rv_ex_mod = _s19_val("REVEL", "acmgscaler_Exact_0p0441", "pp3_mod")
    rv_cl_mod = _s19_val("REVEL", "acmgscaler_CompBoot5pct_0p0441", "pp3_mod")
    rv_lg_mod = _s19_val("REVEL", "acmgscaler_Logit_CompBoot5pct_0p0441", "pp3_mod")
    rv_w50_mod = _s19_val("REVEL", "Pejaver_W50_CompBoot5pct_0p0441", "pp3_mod")
    rv_w50_sup = _s19_val("REVEL", "Pejaver_W50_CompBoot5pct_0p0441", "pp3_sup")
    bd_w50_mod = _s19_val("BayesDel_noAF", "Pejaver_W50_CompBoot5pct_0p0441", "pp3_mod")
    mpc_w50_mod = _s19_val("MPC", "Pejaver_W50_CompBoot5pct_0p0441", "pp3_mod")

    # Shared dbNSFP-scored ClinVar missense VUS/Conflicting (repaired v9.5.0: n=2,175)
    vus_all = master[
        (master["is_coding_missense"] == True)
        & (master["clinical_tier_v2"].astype(str) == "ClinVar_VUS_or_Conflicting")
    ].copy()
    vus_2085 = vus_all[vus_all["ext_alphamissense"].notna()].copy()
    assert len(vus_2085) == 2175, f"Expected 2175 dbNSFP-scored missense VUS, got {len(vus_2085)}"
    n_vus_scored = int(len(vus_2085))

    # Unlabeled gnomAD missense homozygotes (n=9)
    hom_9 = master[
        (master["is_coding_missense"] == True)
        & (master["gnomad_hom"].fillna(0) > 0)
        & (~master["label_clinvar_1star"].isin([0, 1]))
    ].copy()
    assert len(hom_9) == 9, f"Expected 9 unlabeled missense homozygotes, got {len(hom_9)}"

    # =========================================================================
    # ANALYSIS 1: Matched-Cohort & Matched-Prior Platt + Skew-Normal Mixture
    #             + Asymmetric Bayesian Prior Sensitivities (0.0441, 0.10, 0.253)
    # =========================================================================
    print("[1/6] Running matched-cohort Platt & Skew-Normal Mixture + asymmetric prior sensitivity...", flush=True)
    priors_test = [0.0441, 0.10, 0.253]
    tools_cal = {
        "AlphaMissense": "ext_alphamissense",
        "REVEL": "ext_revel",
        "BayesDel_noAF": "ext_bayesdel_noaf",
        "MPC": "ext_mpc",
    }
    matched_cal = {"priors_asymmetric_odds": {f"{p:.4f}": tavtigian_asymmetric_odds(p) for p in priors_test}, "tools": {}}
    bounded_01_tools = {"AlphaMissense", "REVEL"}
    for tname, col in tools_cal.items():
        s_vec = bm[col].astype(float).to_numpy()
        platt_res = fit_matched_platt_cluster_boot(s_vec, y_bm, cl_bm, priors_test, n_boot=1000, seed=RNG_SEED)
        use_logit = tname in bounded_01_tools
        skew_primary = fit_matched_skewnorm_cluster_boot(
            s_vec, y_bm, cl_bm, priors_test, n_boot=1000, seed=RNG_SEED + 17, use_logit=use_logit
        )
        tool_entry = {
            "matched_platt": platt_res,
            "matched_mixskewnorm": skew_primary,
        }
        if use_logit:
            skew_raw = fit_matched_skewnorm_cluster_boot(
                s_vec, y_bm, cl_bm, priors_test, n_boot=1000, seed=RNG_SEED + 17, use_logit=False
            )
            tool_entry["matched_mixskewnorm_raw_sensitivity"] = skew_raw
        matched_cal["tools"][tname] = tool_entry
        p04 = platt_res["by_prior"]["0.0441"]["cluster90_cutoffs"]
        sk04 = skew_primary["by_prior"]["0.0441"]["cluster90_cutoffs"]
        print(f"  {tname:14s} | Platt(0.0441) Mod={p04['pp3_mod']} BP4={p04['bp4_sup']}/{p04['bp4_mod']} | SkewNorm({skew_primary['scale']},0.0441) Mod={sk04['pp3_mod']} BP4={sk04['bp4_sup']}/{sk04['bp4_mod']}", flush=True)

    # Upper-tail 1-star benign outlier sensitivity on Matched Platt AlphaMissense.
    am_all_bm = bm["ext_alphamissense"].astype(float).to_numpy()
    hp_bm = bm["hgvs_p"].astype(str).to_numpy()
    sens_drop_val2660 = fit_matched_platt_cluster_boot(
        am_all_bm[hp_bm != "p.Val2660Gly"], y_bm[hp_bm != "p.Val2660Gly"], cl_bm[hp_bm != "p.Val2660Gly"], [0.0441], n_boot=500, seed=RNG_SEED + 41
    )["by_prior"]["0.0441"]["cluster90_cutoffs"]
    mask_drop_ac0_lb = ~np.isin(hp_bm, ["p.Leu2762Gln", "p.Asp3546Gly"])
    sens_drop_ac0_lb = fit_matched_platt_cluster_boot(
        am_all_bm[mask_drop_ac0_lb], y_bm[mask_drop_ac0_lb], cl_bm[mask_drop_ac0_lb], [0.0441], n_boot=500, seed=RNG_SEED + 43
    )["by_prior"]["0.0441"]["cluster90_cutoffs"]
    matched_cal["alphamissense_upper_tail_1star_lb_sensitivity"] = {
        "drop_common_pVal2660Gly_ac6505": sens_drop_val2660,
        "drop_ac0_1star_lb_pLeu2762Gln_pAsp3546Gly": sens_drop_ac0_lb,
    }

    # =========================================================================
    # ANALYSIS 2: Local Interval LR- Upper Bounds (Katz + 86-Cluster),
    #             PP3 Strong Lower Bound, Live ClinVar XML for BP4 Pathogenic
    #             Alleles, and ACMG/AMP VUS Class-Transition Modeling
    # =========================================================================
    print("[2/6] Running local interval LR- bounds, live ClinVar XML audit & ACMG class transitions...", flush=True)
    am_s = bm["ext_alphamissense"].astype(float).to_numpy()
    # Load live/frozen PredictMD JSON early so exact native API boundaries are used everywhere
    pmd_live = json.loads(_resolve_in(IN_DIR, "predictmd_dync1h1_live_20261205.json").read_text(encoding="utf-8"))

    def _pmd_cut(tool: str, crit: str, strength: str, bound: str) -> float:
        for r in pmd_live[tool]["gene_specific"]["ranges"]:
            if r["acmgCriterion"] == crit and r["evidenceStrength"] == strength:
                return float(r[bound])
        raise KeyError(f"PredictMD cutoff not found: {tool} {crit} {strength}")

    am_pmd_str_hi = _pmd_cut("AlphaMissense", "BP4", "strong", "upperBound")
    am_pmd_mp_hi = _pmd_cut("AlphaMissense", "BP4", "moderate_plus", "upperBound")
    am_pmd_mod_hi = _pmd_cut("AlphaMissense", "BP4", "moderate", "upperBound")
    am_pmd_sup_hi = _pmd_cut("AlphaMissense", "BP4", "supporting", "upperBound")

    bp4_intervals = [
        ("GW_Safe_BP4_Minus3pt_(0.0000,0.0700]", -1e-9, 0.0700, 0.07177, "BP4_Moderate_Plus_Minus3pt", "Cumulative", 0.07177),
        ("GW_Safe_BP4_Mod_(0.0000,0.0990]", -1e-9, 0.0990, 0.17271, "BP4_Moderate", "Cumulative", 0.17271),
        ("GW_Safe_BP4_Sup_(0.0000,0.1690]", -1e-9, 0.1690, 0.41559, "BP4_Supporting", "Cumulative", 0.41559),
        ("PredictMD_API_Strong_(0.0000,0.1034]", -1e-9, am_pmd_str_hi, 0.17271, "Native_Strong_tested_vs_Mod_0p173_and_Native_0p030", "Disjoint", 0.02982),
        ("PredictMD_API_ModeratePlus_(0.1034,0.2327]", am_pmd_str_hi, am_pmd_mp_hi, 0.17271, "Native_ModPlus_tested_vs_Mod_0p173_and_Native_0p072", "Disjoint", 0.07177),
        ("PredictMD_API_Moderate_(0.2327,0.3630]", am_pmd_mp_hi, am_pmd_mod_hi, 0.17271, "Native_Moderate_vs_0p173", "Disjoint", 0.17271),
        ("PredictMD_API_Supporting_(0.3630,0.4928]", am_pmd_mod_hi, am_pmd_sup_hi, 0.41559, "Native_Supporting_vs_0p416", "Disjoint", 0.41559),
        ("PredictMD_BP4_Mod_expansion_(0.1690,0.3630]", 0.1690, am_pmd_mod_hi, 0.17271, "BP4_Moderate_above_GW_Sup_0p169", "Disjoint", 0.17271),
        ("PredictMD_BP4_Mod_from_GWMod_(0.0990,0.3630]", 0.0990, am_pmd_mod_hi, 0.17271, "BP4_Moderate_above_GW_Mod_0p099", "Disjoint", 0.17271),
        ("PredictMD_BP4_All_expansion_(0.1690,0.4928]", 0.1690, am_pmd_sup_hi, 0.41559, "BP4_Supporting_pooled_above_0p169", "Disjoint", 0.41559),
        (f"acmgscaler_Exact_Mod_expansion_(0.1690,{am_ex_bp4_mod:.4f}]", 0.1690, am_ex_bp4_mod, 0.17271, "BP4_Moderate_above_GW_Sup_0p169", "Disjoint", 0.17271),
        (f"acmgscaler_Exact_Mod_from_GWMod_(0.0990,{am_ex_bp4_mod:.4f}]", 0.0990, am_ex_bp4_mod, 0.17271, "BP4_Moderate_above_GW_Mod_0p099", "Disjoint", 0.17271),
        (f"acmgscaler_Exact_Sup_expansion_({am_ex_bp4_mod:.4f},{am_ex_bp4_sup:.4f}]", am_ex_bp4_mod, am_ex_bp4_sup, 0.41559, "BP4_Supporting_upper_band", "Disjoint", 0.41559),
        (f"acmgscaler_Exact_All_expansion_(0.1690,{am_ex_bp4_sup:.4f}]", 0.1690, am_ex_bp4_sup, 0.41559, "BP4_Supporting_exploratory_pooled", "Disjoint", 0.41559),
        (f"acmgscaler_Cluster_All_expansion_(0.1690,{am_cl_bp4_sup:.4f}]", 0.1690, am_cl_bp4_sup, 0.41559, "BP4_Supporting_pooled_above_0p169", "Disjoint", 0.41559),
        (f"acmgscaler_Logit_All_expansion_(0.1690,{am_lg_bp4_sup:.4f}]", 0.1690, am_lg_bp4_sup, 0.41559, "BP4_Supporting_pooled_above_0p169", "Disjoint", 0.41559),
        (f"Pejaver_W50_All_expansion_(0.1690,{am_w50_bp4_sup:.4f}]", 0.1690, am_w50_bp4_sup, 0.41559, "BP4_Supporting_pooled_above_0p169", "Disjoint", 0.41559),
    ]
    vus_ac0_early = (vus_2085["gnomad_ac"].fillna(0) == 0).to_numpy()
    vus_am_early = vus_2085["ext_alphamissense"].astype(float).to_numpy()
    exact_0_of_141_p95_upper = float(stats.beta.ppf(0.95, 1, n_p_bm))

    rng_iv = np.random.default_rng(RNG_SEED + 33)
    uniq_c = np.unique(cl_bm)
    c_to_idx = {c: np.where(cl_bm == c)[0] for c in uniq_c}
    bp4_interval_audits = []
    for label, lo_s, hi_s, target_lr, tier_lbl, iv_type, native_target in bp4_intervals:
        in_iv = (am_s > lo_s) & (am_s <= hi_s)
        tp = int(np.sum(in_iv & (y_bm == 1)))
        fp = int(np.sum(in_iv & (y_bm == 0)))
        n_vus_ac0_band = int(np.sum((vus_am_early > lo_s) & (vus_am_early <= hi_s) & vus_ac0_early))
        kz90 = katz_lr_bounds(tp, n_p_bm, fp, n_b_bm, alpha=0.10)
        kz95 = katz_lr_bounds(tp, n_p_bm, fp, n_b_bm, alpha=0.05)
        kp90 = koopman_lr_bounds(tp, n_p_bm, fp, n_b_bm, alpha=0.10)
        if tp == 0:
            c90_hi = None
            c95_hi = None
            pct_viol = None
            boot_disp = "not informative"
            sparse_lr_hi = float(exact_0_of_141_p95_upper / (fp / float(n_b_bm))) if fp > 0 else None
        else:
            lrs_b = []
            for _ in range(5000):
                sc = rng_iv.choice(uniq_c, size=len(uniq_c), replace=True)
                idx = np.concatenate([c_to_idx[c] for c in sc])
                yb = y_bm[idx]
                ivb = in_iv[idx]
                npb = int(np.sum(yb == 1))
                nbb = int(np.sum(yb == 0))
                tpb = int(np.sum(ivb & (yb == 1)))
                fpb = int(np.sum(ivb & (yb == 0)))
                if npb > 0 and nbb > 0 and fpb > 0:
                    lrs_b.append((tpb / npb) / (fpb / nbb))
            c90_hi = float(np.percentile(lrs_b, 95.0)) if lrs_b else None
            c95_hi = float(np.percentile(lrs_b, 97.5)) if lrs_b else None
            pct_viol = float(100.0 * np.mean(np.array(lrs_b) > target_lr)) if lrs_b else None
            boot_disp = f"{c90_hi:.3f}" if c90_hi is not None else "not informative"
            sparse_lr_hi = None
        bp4_interval_audits.append({
            "interval": label,
            "interval_type": iv_type,
            "tier_tested": tier_lbl,
            "target_lr_minus": target_lr,
            "native_tier_target_lr": native_target,
            "score_lo_excl": round(float(lo_s), 4) if lo_s > 0 else 0.0,
            "score_hi_incl": round(float(hi_s), 4),
            "n_pathogenic": tp,
            "n_benign": fp,
            "vus_ac0_in_band": n_vus_ac0_band,
            "lr_point": kz90["lr_point"],
            "katz_90_ci": [kz90["ci_lo"], kz90["ci_hi"]],
            "katz_95_ci": [kz95["ci_lo"], kz95["ci_hi"]],
            "koopman_90_ci": [kp90["ci_lo"], kp90["ci_hi"]],
            "cluster86_95th_upper_90ci": c90_hi,
            "cluster86_97p5th_upper_95ci": c95_hi,
            "cluster86_upper_display": boot_disp,
            "zero_p_exact_onesided95_prop": exact_0_of_141_p95_upper if tp == 0 else None,
            "zero_p_sparse_upper_lr_ratio": sparse_lr_hi,
            "cluster86_pct_violating_target": pct_viol,
            "violates_katz_90_upper": bool(kz90["ci_hi"] > target_lr),
            "violates_koopman_90_upper": bool(kp90["ci_hi"] is not None and kp90["ci_hi"] > target_lr),
            "violates_native_target_katz_90_upper": bool(kz90["ci_hi"] > native_target),
            "violates_cluster_90_upper": bool(c90_hi is not None and c90_hi > target_lr),
            "confirms_target_katz_90_upper": bool(kz90["ci_hi"] <= target_lr),
            "confirms_target_koopman_90_upper": bool(kp90["ci_hi"] is not None and kp90["ci_hi"] <= target_lr),
            "confirms_native_target_katz_90_upper": bool(kz90["ci_hi"] <= native_target),
            "confirms_target_cluster_90_upper": bool(c90_hi is not None and c90_hi <= target_lr),
        })

    # PredictMD Moderate (0.2327, 0.3630] exact leave-one-out (n_P = 140) across all 3 P alleles
    # (p.His306Arg, p.Thr2745Lys, p.Asp4314Gly) AND p.Asp4314Gly incorporation-bias exclusion sensitivity
    pmd_mod_p_alleles = sorted(bm.loc[(y_bm == 1) & (am_s > am_pmd_mp_hi) & (am_s <= am_pmd_mod_hi), "hgvs_p"].astype(str).tolist())
    assert pmd_mod_p_alleles == ["p.Asp4314Gly", "p.His306Arg", "p.Thr2745Lys"], f"Unexpected PredictMD Mod P alleles: {pmd_mod_p_alleles}"
    loo_checks = []
    for drop_p in pmd_mod_p_alleles:
        m_dp = hp_bm != drop_p
        iv_dp = (am_s[m_dp] > am_pmd_mp_hi) & (am_s[m_dp] <= am_pmd_mod_hi)
        kz_dp = katz_lr_bounds(
            int(np.sum(iv_dp & (y_bm[m_dp] == 1))), int(np.sum(y_bm[m_dp] == 1)),
            int(np.sum(iv_dp & (y_bm[m_dp] == 0))), int(np.sum(y_bm[m_dp] == 0)), alpha=0.10,
        )
        assert kz_dp["tp"] == 2 and kz_dp["n_p"] == 144 and kz_dp["fp"] == 26 and kz_dp["n_b"] == 223
        loo_checks.append(kz_dp)
    kz_pmd_mod_loo = loo_checks[0]
    for kz_dp in loo_checks[1:]:
        assert abs(kz_dp["lr_point"] - kz_pmd_mod_loo["lr_point"]) < 1e-12
        assert abs(kz_dp["ci_hi"] - kz_pmd_mod_loo["ci_hi"]) < 1e-12

    mask_no_d4314g = hp_bm != "p.Asp4314Gly"
    am_nod4 = am_s[mask_no_d4314g]
    y_nod4 = y_bm[mask_no_d4314g]
    ac_nod4 = bm["gnomad_ac"].fillna(0).to_numpy()[mask_no_d4314g]
    iv_pmd_all_nod4 = (am_nod4 > 0.1690) & (am_nod4 <= am_pmd_sup_hi)
    kz_pmd_all_nod4 = katz_lr_bounds(
        int(np.sum(iv_pmd_all_nod4 & (y_nod4 == 1))), int(np.sum(y_nod4 == 1)),
        int(np.sum(iv_pmd_all_nod4 & (y_nod4 == 0))), int(np.sum(y_nod4 == 0)), alpha=0.10,
    )
    ac0_nod4 = ac_nod4 == 0
    kz_pmd_ac0_nod4 = katz_lr_bounds(
        int(np.sum(iv_pmd_all_nod4 & ac0_nod4 & (y_nod4 == 1))), int(np.sum(ac0_nod4 & (y_nod4 == 1))),
        int(np.sum(iv_pmd_all_nod4 & ac0_nod4 & (y_nod4 == 0))), int(np.sum(ac0_nod4 & (y_nod4 == 0))), alpha=0.10,
    )
    bp4_sensitivity_d4314g_and_loo = {
        "predictmd_mod_loo_2_of_140_vs_26_of_219": {
            "dropped_alleles_yielding_identical_result": pmd_mod_p_alleles,
            "tp": kz_pmd_mod_loo["tp"], "n_p": kz_pmd_mod_loo["n_p"],
            "fp": kz_pmd_mod_loo["fp"], "n_b": kz_pmd_mod_loo["n_b"],
            "lr_point": kz_pmd_mod_loo["lr_point"],
            "katz_90_ci": [kz_pmd_mod_loo["ci_lo"], kz_pmd_mod_loo["ci_hi"]],
        },
        "excl_pAsp4314Gly_n140P_predictmd_0p169_to_0p4928_all": {
            "tp": kz_pmd_all_nod4["tp"], "n_p": kz_pmd_all_nod4["n_p"],
            "fp": kz_pmd_all_nod4["fp"], "n_b": kz_pmd_all_nod4["n_b"],
            "lr_point": kz_pmd_all_nod4["lr_point"],
            "katz_90_ci": [kz_pmd_all_nod4["ci_lo"], kz_pmd_all_nod4["ci_hi"]],
        },
        "excl_pAsp4314Gly_n135P_predictmd_0p169_to_0p4928_ac0": {
            "tp": kz_pmd_ac0_nod4["tp"], "n_p": kz_pmd_ac0_nod4["n_p"],
            "fp": kz_pmd_ac0_nod4["fp"], "n_b": kz_pmd_ac0_nod4["n_b"],
            "lr_point": kz_pmd_ac0_nod4["lr_point"],
            "katz_90_ci": [kz_pmd_ac0_nod4["ci_lo"], kz_pmd_ac0_nod4["ci_hi"]],
        },
    }

    # Target-population gnomAD v4.1 AC=0 spectrum audit (136 P / 21 B, 60 represented components,
    # 1,000,000 vectorized component resamples in 100 independent blocks of 10,000.
    ac0_bm_mask = bm["gnomad_ac"].fillna(0).to_numpy() == 0
    y_ac0 = y_bm[ac0_bm_mask]
    am_ac0 = am_s[ac0_bm_mask]
    cl_ac0 = cl_bm[ac0_bm_mask]
    hp_ac0 = hp_bm[ac0_bm_mask]
    uniq_c_ac0 = np.unique(cl_ac0)
    n_p_ac0 = int(np.sum(y_ac0 == 1))
    n_b_ac0 = int(np.sum(y_ac0 == 0))
    assert n_p_ac0 == 140 and n_b_ac0 == 21 and len(uniq_c_ac0) == 62

    # Verify Cluster and Logit-Cluster capture the exact same 10 AC=0 controls (5 P / 5 B)
    m_86_ac0 = (am_ac0 > 0.1690) & (am_ac0 <= am_cl_bp4_sup)
    m_lg_ac0 = (am_ac0 > 0.1690) & (am_ac0 <= am_lg_bp4_sup)
    assert bool(np.array_equal(m_86_ac0, m_lg_ac0)) and int(m_86_ac0.sum()) == 10  # verified same 10 AC=0 controls
    ac0_shared_10_controls = sorted(hp_ac0[m_86_ac0].tolist())

    ac0_bp4_specs = [
        ("GW_Safe_BP4_Mod_(0.0000,0.0990]", -1e-9, 0.0990, 0.17271, "Cumulative_GW_floor"),
        ("GW_Safe_BP4_Sup_(0.0000,0.1690]", -1e-9, 0.1690, 0.41559, "Cumulative_GW_floor"),
        (f"Pejaver_W50_AC0_(0.1690,{am_w50_bp4_sup:.4f}]", 0.1690, am_w50_bp4_sup, 0.41559, "Highlighted_expansion"),
        (f"acmgscaler_89Cluster_AC0_(0.1690,{am_cl_bp4_sup:.4f}]", 0.1690, am_cl_bp4_sup, 0.41559, "Highlighted_expansion"),
        (f"acmgscaler_Logit_AC0_(0.1690,{am_lg_bp4_sup:.4f}]", 0.1690, am_lg_bp4_sup, 0.41559, "Highlighted_expansion"),
        ("PredictMD_AC0_(0.1690,0.4928]", 0.1690, am_pmd_sup_hi, 0.41559, "Highlighted_expansion"),
        (f"acmgscaler_Exact_AC0_exploratory_(0.1690,{am_ex_bp4_sup:.4f}]", 0.1690, am_ex_bp4_sup, 0.41559, "Exploratory_expansion"),
        (f"acmgscaler_Exact_AC0_lower_subband_(0.1690,{am_ex_bp4_mod:.4f}]", 0.1690, am_ex_bp4_mod, 0.41559, "Exact_disjoint_subband"),
        (f"acmgscaler_Exact_AC0_upper_subband_({am_ex_bp4_mod:.4f},{am_ex_bp4_sup:.4f}]", am_ex_bp4_mod, am_ex_bp4_sup, 0.41559, "Exact_disjoint_subband"),
        (f"acmgscaler_Exact_AC0_incremental_above_PMD_(0.4928,{am_ex_bp4_sup:.4f}]", am_pmd_sup_hi, am_ex_bp4_sup, 0.41559, "Exact_disjoint_subband"),
    ]
    c_ac0_np = np.array([np.sum((cl_ac0 == c) & (y_ac0 == 1)) for c in uniq_c_ac0], dtype=np.int64)
    c_ac0_nb = np.array([np.sum((cl_ac0 == c) & (y_ac0 == 0)) for c in uniq_c_ac0], dtype=np.int64)
    spec_ctp_ac0: dict[str, np.ndarray] = {}
    spec_cfb_ac0: dict[str, np.ndarray] = {}
    for lbl, lo_s, hi_s, _t, _r in ac0_bp4_specs:
        iv_a = (am_ac0 > lo_s) & (am_ac0 <= hi_s)
        spec_ctp_ac0[lbl] = np.array([np.sum((cl_ac0 == c) & iv_a & (y_ac0 == 1)) for c in uniq_c_ac0], dtype=np.int64)
        spec_cfb_ac0[lbl] = np.array([np.sum((cl_ac0 == c) & iv_a & (y_ac0 == 0)) for c in uniq_c_ac0], dtype=np.int64)

    n_ac0_blocks = 100
    ac0_block_size = 10000
    n_ac0_total = n_ac0_blocks * ac0_block_size  # 1,000,000 resamples
    rng_ac0 = np.random.default_rng(RNG_SEED + 202)
    p_comp_60 = np.full(len(uniq_c_ac0), 1.0 / len(uniq_c_ac0))
    ac0_accum = {
        lbl: {
            "cond_chunks": [],
            "hald_chunks": [],
            "n_missing_b": 0,
            "n_valid_denom": 0,
            "blocks_clear_cond": 0,
            "blocks_clear_hald": 0,
        }
        for lbl, _, _, _, _ in ac0_bp4_specs
    }
    for _blk in range(n_ac0_blocks):
        W = rng_ac0.multinomial(len(uniq_c_ac0), p_comp_60, size=ac0_block_size)
        npb = W @ c_ac0_np
        nbb = W @ c_ac0_nb
        valid = (npb > 0) & (nbb > 0)
        Wv = W[valid]
        npv = npb[valid].astype(np.float64)
        nbv = nbb[valid].astype(np.float64)
        for lbl, lo_s, hi_s, target_lr, _role in ac0_bp4_specs:
            iv_a = (am_ac0 > lo_s) & (am_ac0 <= hi_s)
            tp_obs = int(np.sum(iv_a & (y_ac0 == 1)))
            tpv = (Wv @ spec_ctp_ac0[lbl]).astype(np.float64)
            fpv = (Wv @ spec_cfb_ac0[lbl]).astype(np.float64)
            pos_b = fpv > 0
            acc = ac0_accum[lbl]
            acc["n_missing_b"] += int(np.sum(~pos_b))
            acc["n_valid_denom"] += int(len(npv))
            if tp_obs > 0:
                lr_cond = (tpv[pos_b] / npv[pos_b]) / (fpv[pos_b] / nbv[pos_b])
                lr_hald = np.where(
                    pos_b,
                    (tpv / npv) / np.where(pos_b, fpv / nbv, 1.0),
                    ((tpv + 0.5) / (npv + 1.0)) / (0.5 / (nbv + 1.0)),
                )
                acc["cond_chunks"].append(lr_cond.astype(np.float32))
                acc["hald_chunks"].append(lr_hald.astype(np.float32))
                if float(np.percentile(lr_cond, 95.0)) <= target_lr:
                    acc["blocks_clear_cond"] += 1
                if float(np.percentile(lr_hald, 95.0)) <= target_lr:
                    acc["blocks_clear_hald"] += 1

    bp4_ac0_spectrum_audits = []
    for lbl, lo_s, hi_s, target_lr, role in ac0_bp4_specs:
        iv_all = (am_s > lo_s) & (am_s <= hi_s)
        iv_ac0 = (am_ac0 > lo_s) & (am_ac0 <= hi_s)
        tp_all, fp_all = int(np.sum(iv_all & (y_bm == 1))), int(np.sum(iv_all & (y_bm == 0)))
        tp_a, fp_a = int(np.sum(iv_ac0 & (y_ac0 == 1))), int(np.sum(iv_ac0 & (y_ac0 == 0)))
        kz90_all = katz_lr_bounds(tp_all, n_p_bm, fp_all, n_b_bm, alpha=0.10)
        kz90_ac0 = katz_lr_bounds(tp_a, n_p_ac0, fp_a, n_b_ac0, alpha=0.10)
        kz95_ac0 = katz_lr_bounds(tp_a, n_p_ac0, fp_a, n_b_ac0, alpha=0.05)
        kp90_ac0 = koopman_lr_bounds(tp_a, n_p_ac0, fp_a, n_b_ac0, alpha=0.10)
        # Leave-one-benign-component-out AC=0 Katz and Koopman 90% upper bounds
        b_comps_in = sorted(set(cl_ac0[iv_ac0 & (y_ac0 == 0)].tolist()))
        loco_kz_hi, loco_kp_hi = [], []
        for bc in b_comps_in:
            keep = cl_ac0 != bc
            tp_l = int(np.sum(iv_ac0[keep] & (y_ac0[keep] == 1)))
            fp_l = int(np.sum(iv_ac0[keep] & (y_ac0[keep] == 0)))
            np_l = int(np.sum(y_ac0[keep] == 1))
            nb_l = int(np.sum(y_ac0[keep] == 0))
            loco_kz_hi.append(katz_lr_bounds(tp_l, np_l, fp_l, nb_l, alpha=0.10)["ci_hi"])
            kp_l = koopman_lr_bounds(tp_l, np_l, fp_l, nb_l, alpha=0.10)["ci_hi"]
            if kp_l is not None:
                loco_kp_hi.append(kp_l)
        acc = ac0_accum[lbl]
        if tp_a == 0:
            cl90_cond = None
            cl90_hald = None
            cl_disp = "not informative"
            blk_cond = None
            blk_hald = None
        else:
            all_c = np.concatenate(acc["cond_chunks"])
            all_h = np.concatenate(acc["hald_chunks"])
            cl90_cond = float(np.percentile(all_c, 95.0))
            cl90_hald = float(np.percentile(all_h, 95.0))
            cl_disp = f"{cl90_cond:.3f}"
            blk_cond = int(acc["blocks_clear_cond"])
            blk_hald = int(acc["blocks_clear_hald"])
        bp4_ac0_spectrum_audits.append({
            "interval": lbl,
            "role": role,
            "target_lr_minus": target_lr,
            "full_p": tp_all, "full_b": fp_all,
            "full_lr_point": kz90_all["lr_point"],
            "full_katz90_upper": kz90_all["ci_hi"],
            "ac0_p": tp_a, "ac0_b": fp_a,
            "ac0_lr_point": kz90_ac0["lr_point"],
            "ac0_katz90_ci": [kz90_ac0["ci_lo"], kz90_ac0["ci_hi"]],
            "ac0_katz95_ci": [kz95_ac0["ci_lo"], kz95_ac0["ci_hi"]],
            "ac0_koopman90_ci": [kp90_ac0["ci_lo"], kp90_ac0["ci_hi"]],
            "ac0_loco_benign_components_n": len(b_comps_in),
            "ac0_loco_katz90_upper_range": [min(loco_kz_hi), max(loco_kz_hi)] if loco_kz_hi else None,
            "ac0_loco_koopman90_upper_range": [min(loco_kp_hi), max(loco_kp_hi)] if loco_kp_hi else None,
            "ac0_loco_n_exceeding_target_katz": int(sum(1 for v in loco_kz_hi if v > target_lr)),
            "ac0_loco_n_exceeding_target_koopman": int(sum(1 for v in loco_kp_hi if v > target_lr)),
            "ac0_cluster90_upper_cond_excl": cl90_cond,
            "ac0_cluster90_upper_display": cl_disp,
            "ac0_cluster90_upper_haldane_uncond": cl90_hald,
            "ac0_boot_total": n_ac0_total,
            "ac0_boot_blocks": n_ac0_blocks,
            "ac0_boot_block_size": ac0_block_size,
            "ac0_boot_valid_denom": int(acc["n_valid_denom"]),
            "ac0_boot_missing_b_in_band": int(acc["n_missing_b"]),
            "ac0_boot_missing_b_pct": round(100.0 * acc["n_missing_b"] / max(1, acc["n_valid_denom"]), 3),
            "ac0_blocks_10k_clearing_cond": blk_cond,
            "ac0_blocks_10k_clearing_haldane": blk_hald,
            "ac0_clears_both_katz_and_cond_1m": bool(
                (kz90_ac0["ci_hi"] <= target_lr) and (cl90_cond is not None and cl90_cond <= target_lr)
            ),
            "ac0_clears_both_katz_and_haldane_1m": bool(
                (kz90_ac0["ci_hi"] <= target_lr) and (cl90_hald is not None and cl90_hald <= target_lr)
            ),
            "ac0_captured_controls": sorted(hp_ac0[iv_ac0].tolist()),
            "shares_identical_10_controls_with_other_cluster_method": bool(lbl in {
                f"acmgscaler_89Cluster_AC0_(0.1690,{am_cl_bp4_sup:.4f}]",
                f"acmgscaler_Logit_AC0_(0.1690,{am_lg_bp4_sup:.4f}]",
            }),
        })

    # Complete 1,000,000-resample excl p.Asp4314Gly AC=0 sensitivity across all 5 expanded methods.
    # Note: p.Asp4314Gly shares spatial component V3COMP_0208 with AC=0 benign control p.Pro4313Ser (AM=0.3722).
    m_nod4_ac0 = hp_ac0 != "p.Asp4314Gly"
    y_ac0_nod4 = y_ac0[m_nod4_ac0]
    am_ac0_nod4 = am_ac0[m_nod4_ac0]
    cl_ac0_nod4 = cl_ac0[m_nod4_ac0]
    uniq_c_nod4 = np.unique(cl_ac0_nod4)
    n_p_ac0_nod4 = int(np.sum(y_ac0_nod4 == 1))
    assert n_p_ac0_nod4 == 139 and int(np.sum(y_ac0_nod4 == 0)) == 21 and len(uniq_c_nod4) == 62
    nod4_ac0_specs = [
        (f"Pejaver_W50_AC0_excl_pAsp4314Gly_(0.1690,{am_w50_bp4_sup:.4f}]", 0.1690, am_w50_bp4_sup, 0.41559),
        (f"acmgscaler_89Cluster_AC0_excl_pAsp4314Gly_(0.1690,{am_cl_bp4_sup:.4f}]", 0.1690, am_cl_bp4_sup, 0.41559),
        (f"acmgscaler_Logit_AC0_excl_pAsp4314Gly_(0.1690,{am_lg_bp4_sup:.4f}]", 0.1690, am_lg_bp4_sup, 0.41559),
        ("PredictMD_AC0_excl_pAsp4314Gly_(0.1690,0.4928]", 0.1690, am_pmd_sup_hi, 0.41559),
        (f"acmgscaler_Exact_AC0_excl_pAsp4314Gly_(0.1690,{am_ex_bp4_sup:.4f}]", 0.1690, am_ex_bp4_sup, 0.41559),
    ]
    c_nod4_np = np.array([np.sum((cl_ac0_nod4 == c) & (y_ac0_nod4 == 1)) for c in uniq_c_nod4], dtype=np.int64)
    c_nod4_nb = np.array([np.sum((cl_ac0_nod4 == c) & (y_ac0_nod4 == 0)) for c in uniq_c_nod4], dtype=np.int64)
    nod4_ctp = {
        lbl: np.array([np.sum((cl_ac0_nod4 == c) & (am_ac0_nod4 > lo_s) & (am_ac0_nod4 <= hi_s) & (y_ac0_nod4 == 1)) for c in uniq_c_nod4], dtype=np.int64)
        for lbl, lo_s, hi_s, _ in nod4_ac0_specs
    }
    nod4_cfb = {
        lbl: np.array([np.sum((cl_ac0_nod4 == c) & (am_ac0_nod4 > lo_s) & (am_ac0_nod4 <= hi_s) & (y_ac0_nod4 == 0)) for c in uniq_c_nod4], dtype=np.int64)
        for lbl, lo_s, hi_s, _ in nod4_ac0_specs
    }
    rng_nod4 = np.random.default_rng(RNG_SEED + 205)
    p_comp_nod4 = np.full(len(uniq_c_nod4), 1.0 / len(uniq_c_nod4))
    nod4_acc = {lbl: {"cond": [], "hald": [], "blk_c": 0, "blk_h": 0, "miss_b": 0, "valid_d": 0} for lbl, _, _, _ in nod4_ac0_specs}
    for _blk in range(n_ac0_blocks):
        Wn = rng_nod4.multinomial(len(uniq_c_nod4), p_comp_nod4, size=ac0_block_size)
        npb = Wn @ c_nod4_np
        nbb = Wn @ c_nod4_nb
        val = (npb > 0) & (nbb > 0)
        Wv = Wn[val]
        npv = npb[val].astype(np.float64)
        nbv = nbb[val].astype(np.float64)
        for lbl, _lo, _hi, t_lr in nod4_ac0_specs:
            tpv = (Wv @ nod4_ctp[lbl]).astype(np.float64)
            fpv = (Wv @ nod4_cfb[lbl]).astype(np.float64)
            pos_b = fpv > 0
            a = nod4_acc[lbl]
            a["miss_b"] += int(np.sum(~pos_b))
            a["valid_d"] += int(len(npv))
            lr_c = (tpv[pos_b] / npv[pos_b]) / (fpv[pos_b] / nbv[pos_b])
            lr_h = np.where(pos_b, (tpv / npv) / np.where(pos_b, fpv / nbv, 1.0), ((tpv + 0.5) / (npv + 1.0)) / (0.5 / (nbv + 1.0)))
            a["cond"].append(lr_c.astype(np.float32))
            a["hald"].append(lr_h.astype(np.float32))
            if float(np.percentile(lr_c, 95.0)) <= t_lr:
                a["blk_c"] += 1
            if float(np.percentile(lr_h, 95.0)) <= t_lr:
                a["blk_h"] += 1
    bp4_ac0_excl_d4314g_1m = []
    for lbl, lo_s, hi_s, t_lr in nod4_ac0_specs:
        iv_n = (am_ac0_nod4 > lo_s) & (am_ac0_nod4 <= hi_s)
        tp_n, fp_n = int(np.sum(iv_n & (y_ac0_nod4 == 1))), int(np.sum(iv_n & (y_ac0_nod4 == 0)))
        kz_n = katz_lr_bounds(tp_n, n_p_ac0_nod4, fp_n, n_b_ac0, alpha=0.10)
        kp_n = koopman_lr_bounds(tp_n, n_p_ac0_nod4, fp_n, n_b_ac0, alpha=0.10)
        a = nod4_acc[lbl]
        c_hi = float(np.percentile(np.concatenate(a["cond"]), 95.0))
        h_hi = float(np.percentile(np.concatenate(a["hald"]), 95.0))
        bp4_ac0_excl_d4314g_1m.append({
            "interval": lbl,
            "target_lr_minus": t_lr,
            "ac0_p": tp_n, "ac0_b": fp_n,
            "ac0_lr_point": kz_n["lr_point"],
            "ac0_katz90_ci": [kz_n["ci_lo"], kz_n["ci_hi"]],
            "ac0_koopman90_ci": [kp_n["ci_lo"], kp_n["ci_hi"]],
            "ac0_cluster90_upper_cond_excl": c_hi,
            "ac0_cluster90_upper_haldane_uncond": h_hi,
            "ac0_blocks_10k_clearing_cond": int(a["blk_c"]),
            "ac0_blocks_10k_clearing_haldane": int(a["blk_h"]),
            "ac0_boot_missing_b_pct": round(100.0 * a["miss_b"] / max(1, a["valid_d"]), 3),
            "shared_component_note": "p.Asp4314Gly shares spatial component V3COMP_0208 with AC=0 benign control p.Pro4313Ser (AM=0.3722).",
        })
    bp4_sensitivity_d4314g_and_loo["excl_pAsp4314Gly_ac0_1m_all_methods"] = bp4_ac0_excl_d4314g_1m

    # Exact PP3 Strong (>=0.9900) lower bound audit on AlphaMissense
    am_str_mask = am_s >= 0.9900
    tp_str = int(np.sum(am_str_mask & (y_bm == 1)))
    fp_str = int(np.sum(am_str_mask & (y_bm == 0)))
    kz90_str = katz_lr_bounds(tp_str, n_p_bm, fp_str, n_b_bm, alpha=0.10)
    kz95_str = katz_lr_bounds(tp_str, n_p_bm, fp_str, n_b_bm, alpha=0.05)
    kp90_str = koopman_lr_bounds(tp_str, n_p_bm, fp_str, n_b_bm, alpha=0.10)
    # Exact Clopper-Pearson one-sided 95% upper bound on benign FPR
    cp_fpr_hi95 = float(stats.beta.ppf(0.95, fp_str + 1, n_b_bm - fp_str))
    cp_sens_lo95 = float(stats.beta.ppf(0.05, tp_str, n_p_bm - tp_str + 1))
    strong_audit = {
        "threshold": 0.9900,
        "tp": tp_str,
        "fp": fp_str,
        "n_p": n_p_bm,
        "n_b": n_b_bm,
        "point_lr_plus": kz90_str["lr_point"],
        "katz_90_ci": [kz90_str["ci_lo"], kz90_str["ci_hi"]],
        "katz_95_ci": [kz95_str["ci_lo"], kz95_str["ci_hi"]],
        "koopman_90_ci": [kp90_str["ci_lo"], kp90_str["ci_hi"]],
        "exact_onesided95_fpr_upper": cp_fpr_hi95,
        "exact_onesided95_sens_lower": cp_sens_lo95,
        "sensitivity_calc_fixed_sens_over_fpr_hi95": float((tp_str / float(n_p_bm)) / cp_fpr_hi95),
        "conservative_ratio_sens_over_fpr_hi95": float((tp_str / float(n_p_bm)) / cp_fpr_hi95),
        "sensitivity_calc_note": f"Sensitivity calculation fixing observed sensitivity ({tp_str}/{n_p_bm}) and bounding only the benign FPR via exact one-sided 95% Clopper-Pearson upper limit (not a joint LR confidence interval).",
        "target_strong_lr": 33.53,
        "clears_33p53_katz_90_lo": bool(kz90_str["ci_lo"] >= 33.53),
        "clears_33p53_koopman_90_lo": bool(kp90_str["ci_lo"] is not None and kp90_str["ci_lo"] >= 33.53),
        "clears_33p53_exact_cp_fpr_hi95": bool(((tp_str / float(n_p_bm)) / cp_fpr_hi95) >= 33.53),
    }

    # Live (or frozen offline) ClinVar XML audit for:
    # (A) all pathogenic alleles scoring AlphaMissense <= 0.6395 (n=9)
    # (B) all benign controls scoring AlphaMissense >= 0.9060 (n=6: 4 in [0.906, 0.9774) + p.Val2660Gly + p.Gly2543Arg)
    # (C) ClinVar PTV c.11838_11842dup (VCV005001751.1) for verified hgvs_p / aa_pos in Table S13
    path_bp4_rows = bm[(bm["label_clinvar_1star"] == 1) & (bm["ext_alphamissense"] <= 0.6395)].sort_values("ext_alphamissense")
    upper_lb_rows = bm[(bm["label_clinvar_1star"] == 0) & (bm["ext_alphamissense"] >= 0.9060)].sort_values("ext_alphamissense")
    clinvar_snap_path = OUT_DIR / "clinvar_bp4_pathogenic_xml_audit_20261207.json"
    upper_lb_snap_path = OUT_DIR / "clinvar_upper_tail_lb_xml_audit_20261207.json"
    if args.offline_snapshots:
        src_xml = clinvar_snap_path if clinvar_snap_path.exists() else (
            (IN_DIR / "clinvar_bp4_pathogenic_xml_audit_20261207.json")
            if (IN_DIR / "clinvar_bp4_pathogenic_xml_audit_20261207.json").exists()
            else _resolve_in(IN_DIR, "clinvar_bp4_pathogenic_xml_audit_20261206.json")
        )
        clinvar_bp4_xml = json.loads(src_xml.read_text(encoding="utf-8"))["alleles"]
        if src_xml != clinvar_snap_path:
            write_strict_json(clinvar_snap_path, json.loads(src_xml.read_text(encoding="utf-8")))
        src_ulb = upper_lb_snap_path if upper_lb_snap_path.exists() else _resolve_in(IN_DIR, "clinvar_upper_tail_lb_xml_audit_20261207.json")
        clinvar_upper_lb_xml = json.loads(src_ulb.read_text(encoding="utf-8"))["alleles"]
        if src_ulb != upper_lb_snap_path:
            write_strict_json(upper_lb_snap_path, json.loads(src_ulb.read_text(encoding="utf-8")))
    else:
        print(f"  Querying live ClinVar XML for {len(path_bp4_rows)} lower-tail P alleles & {len(upper_lb_rows)} upper-tail B/LB alleles...", flush=True)
        clinvar_bp4_xml = fetch_clinvar_xml_for_variants(path_bp4_rows)
        write_strict_json(clinvar_snap_path, {
            "retrieved_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "n_alleles": len(clinvar_bp4_xml),
            "alleles": clinvar_bp4_xml,
        })
        clinvar_upper_lb_xml = fetch_clinvar_xml_for_variants(upper_lb_rows)
        write_strict_json(upper_lb_snap_path, {
            "retrieved_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "n_alleles": len(clinvar_upper_lb_xml),
            "alleles": clinvar_upper_lb_xml,
        })

    # Two-criterion ACMG/AMP Tavtigian point-balance modeling on n=2,085 VUS/Conflicting (1,812 VUS + 273 Conflicting; 1,113 AC=0)
    vus_ac0 = (vus_2085["gnomad_ac"].fillna(0) == 0).to_numpy()
    vus_ac_le1 = (vus_2085["gnomad_ac"].fillna(0) <= 1).to_numpy()
    vus_is_conf = vus_2085["clinvar_clinsig"].astype(str).str.contains("Conflicting", case=False, na=False).to_numpy()
    vus_is_pure_vus = ~vus_is_conf
    vus_am = vus_2085["ext_alphamissense"].astype(float).to_numpy()
    vus_rev = vus_2085["ext_revel"].astype(float).to_numpy()
    bm_p_mask = y_bm == 1
    bm_p_ac0 = (bm.loc[bm_p_mask, "gnomad_ac"].fillna(0) == 0).to_numpy()
    bm_p_ac_le1 = (bm.loc[bm_p_mask, "gnomad_ac"].fillna(0) <= 1).to_numpy()
    bm_p_am = bm.loc[bm_p_mask, "ext_alphamissense"].astype(float).to_numpy()

    # Decomposed calibrator-choice Moderate & non-Moderate discordance across:
    # (1) Published gene-level tools (PredictMD vs acmgscaler Exact)
    # (2) Strictly matched n=360 / prior=0.0441 well-specified estimators (excl. external PredictMD & raw SkewNorm)
    # (3) All well-specified gene-level calibrators (acmgscaler Exact 0.8652 to Pejaver W=50 0.9774)
    # (4) Full sensitivity envelope including raw-scale SkewNorm boundary misspecification (0.7741 to 0.9774)
    am_sk_logit_mod = float(matched_cal["tools"]["AlphaMissense"]["matched_mixskewnorm"]["by_prior"]["0.0441"]["cluster90_cutoffs"]["pp3_mod"])
    am_sk_raw_mod = float(matched_cal["tools"]["AlphaMissense"]["matched_mixskewnorm_raw_sensitivity"]["by_prior"]["0.0441"]["cluster90_cutoffs"]["pp3_mod"])
    am_platt_mod = float(matched_cal["tools"]["AlphaMissense"]["matched_platt"]["by_prior"]["0.0441"]["cluster90_cutoffs"]["pp3_mod"])
    rv_sk_logit_mod = float(matched_cal["tools"]["REVEL"]["matched_mixskewnorm"]["by_prior"]["0.0441"]["cluster90_cutoffs"]["pp3_mod"])
    rv_sk_raw_mod = float(matched_cal["tools"]["REVEL"]["matched_mixskewnorm_raw_sensitivity"]["by_prior"]["0.0441"]["cluster90_cutoffs"]["pp3_mod"])
    rv_platt_mod = float(matched_cal["tools"]["REVEL"]["matched_platt"]["by_prior"]["0.0441"]["cluster90_cutoffs"]["pp3_mod"])
    am_pmd_sup = _pmd_cut("AlphaMissense", "PP3", "supporting", "lowerBound")
    am_pmd_mod = _pmd_cut("AlphaMissense", "PP3", "moderate", "lowerBound")
    rev_pmd_sup = _pmd_cut("REVEL", "PP3", "supporting", "lowerBound")
    rev_pmd_mod = _pmd_cut("REVEL", "PP3", "moderate", "lowerBound")
    rev_w50_row = s19a[
        (s19a["predictor"] == "REVEL")
        & (s19a["regime"] == "Full_n368")
        & (s19a["method"] == "Pejaver_W50_CompBoot5pct_0p0441")
    ].iloc[0]
    rev_w50_sup = float(rev_w50_row["pp3_sup"])
    rev_w50_mod = float(rev_w50_row["pp3_mod"])

    def _band_cnt(arr: np.ndarray, lo: float, hi: float, bm_arr: np.ndarray | None = None) -> dict:
        m_b = (arr >= lo) & (arr < hi)
        pct_exact = 100.0 * float(np.mean(m_b))
        res = {
            "lo": round(lo, 4),
            "hi": round(hi, 4),
            "vus_2085_n": int(np.sum(m_b)),
            "vus_2085_pct": round(pct_exact, 2),
            "vus_2085_pct_exact": round(pct_exact, 6),
            "vus_only_1812_n": int(np.sum(m_b & vus_is_pure_vus)),
            "conflicting_273_n": int(np.sum(m_b & vus_is_conf)),
            "ac0_1113_n": int(np.sum(m_b & vus_ac0)),
        }
        if bm_arr is not None:
            m_bm = (bm_arr >= lo) & (bm_arr < hi)
            res["bench_p_in_band"] = int(np.sum(m_bm & (y_bm == 1)))
            res["bench_b_in_band"] = int(np.sum(m_bm & (y_bm == 0)))
        return res

    bm_am_arr = bm["ext_alphamissense"].astype(float).to_numpy()
    bm_rev_arr = bm["ext_revel"].astype(float).to_numpy()

    # Complete 7 gene-level methods (rounded to 4 decimals matching Table 2 / S2) and 21 pairwise contrasts.
    seven_methods_am = {
        "PredictMD": round(am_pmd_mod, 4),
        "acmgscaler_Exact": am_ex_mod,
        "acmgscaler_89Cluster": am_cl_mod,
        "acmgscaler_Logit": am_lg_mod,
        "Pejaver_W50": am_w50_mod,
        "Matched_Platt": round(am_platt_mod, 4),
        "Matched_Logit_SkewNorm": round(am_sk_logit_mod, 4),
    }
    seven_methods_rev = {
        "PredictMD": round(rev_pmd_mod, 4),
        "acmgscaler_Exact": rv_ex_mod,
        "acmgscaler_89Cluster": rv_cl_mod,
        "acmgscaler_Logit": rv_lg_mod,
        "Pejaver_W50": rv_w50_mod,
        "Matched_Platt": round(rv_platt_mod, 4),
        "Matched_Logit_SkewNorm": round(rv_sk_logit_mod, 4),
    }
    method_names_7 = list(seven_methods_am.keys())
    pair_21_rows = []
    for m1, m2 in combinations(method_names_7, 2):
        am_sw = (vus_am >= seven_methods_am[m1]) != (vus_am >= seven_methods_am[m2])
        rv_sw = (vus_rev >= seven_methods_rev[m1]) != (vus_rev >= seven_methods_rev[m2])
        pair_21_rows.append({
            "method_a": m1,
            "method_b": m2,
            "am_n": int(np.sum(am_sw)),
            "am_pct": round(100.0 * float(np.mean(am_sw)), 2),
            "revel_n": int(np.sum(rv_sw)),
            "revel_pct": round(100.0 * float(np.mean(rv_sw)), 2),
            "both_n": int(np.sum(am_sw & rv_sw)),
        })
    am_21_counts = [r["am_n"] for r in pair_21_rows]
    rv_21_counts = [r["revel_n"] for r in pair_21_rows]

    am_matched_lo = min(seven_methods_am.values())
    am_matched_hi = max(seven_methods_am.values())
    rv_matched_lo = min(seven_methods_rev.values())
    rv_matched_hi = max(seven_methods_rev.values())
    am_7_any = (vus_am >= am_matched_lo) & (vus_am < am_matched_hi)
    rv_7_any = (vus_rev >= rv_matched_lo) & (vus_rev < rv_matched_hi)
    am_gw_any = (vus_am >= min(am_matched_lo, 0.9060)) & (vus_am < max(am_matched_hi, 0.9060))
    rv_gw_any = (vus_rev >= min(rv_matched_lo, 0.7730)) & (vus_rev < max(rv_matched_hi, 0.7730))
    am_raw_any = (vus_am >= min(am_matched_lo, round(am_sk_raw_mod, 4))) & (vus_am < max(am_matched_hi, round(am_sk_raw_mod, 4)))
    rv_raw_any = (vus_rev >= min(rv_matched_lo, round(rv_sk_raw_mod, 4))) & (vus_rev < max(rv_matched_hi, round(rv_sk_raw_mod, 4)))

    # Raw vs logit skew-normal benchmark model dependence.
    raw_vs_logit_dep = {
        "am_raw_cutoff": round(am_sk_raw_mod, 4),
        "am_raw_bench_p": int(np.sum((bm_am_arr >= round(am_sk_raw_mod, 4)) & (y_bm == 1))),
        "am_raw_bench_b": int(np.sum((bm_am_arr >= round(am_sk_raw_mod, 4)) & (y_bm == 0))),
        "am_logit_cutoff": round(am_sk_logit_mod, 4),
        "am_logit_bench_p": int(np.sum((bm_am_arr >= round(am_sk_logit_mod, 4)) & (y_bm == 1))),
        "am_logit_bench_b": int(np.sum((bm_am_arr >= round(am_sk_logit_mod, 4)) & (y_bm == 0))),
        "am_fp_reduction_raw_to_logit": int(
            np.sum((bm_am_arr >= round(am_sk_raw_mod, 4)) & (y_bm == 0))
            - np.sum((bm_am_arr >= round(am_sk_logit_mod, 4)) & (y_bm == 0))
        ),
        "am_tp_loss_raw_to_logit": int(
            np.sum((bm_am_arr >= round(am_sk_raw_mod, 4)) & (y_bm == 1))
            - np.sum((bm_am_arr >= round(am_sk_logit_mod, 4)) & (y_bm == 1))
        ),
    }

    # Five-tier shared-scale Exact vs PredictMD comparison (BP4 >= Mod, BP4 Sup, None, PP3 Sup, PP3 >= Mod)
    rev_pmd_bp4_mod = _pmd_cut("REVEL", "BP4", "moderate", "upperBound")
    rev_pmd_bp4_sup = _pmd_cut("REVEL", "BP4", "supporting", "upperBound")
    am_exact_row = s19a[(s19a["predictor"] == "AlphaMissense") & (s19a["regime"] == "Full_n368") & (s19a["method"] == "acmgscaler_Exact_0p0441")].iloc[0]
    rv_exact_row = s19a[(s19a["predictor"] == "REVEL") & (s19a["regime"] == "Full_n368") & (s19a["method"] == "acmgscaler_Exact_0p0441")].iloc[0]

    def _assign_5tier(s_arr: np.ndarray, b_mod: float, b_sup: float, p_sup: float, p_mod: float) -> np.ndarray:
        out_t = np.zeros(len(s_arr), dtype=int)
        out_t[s_arr <= b_sup] = -1
        out_t[s_arr <= b_mod] = -2
        out_t[s_arr >= p_sup] = 1
        out_t[s_arr >= p_mod] = 2
        return out_t

    am_5t_ex = _assign_5tier(vus_am, round(float(am_exact_row["bp4_mod"]), 4), round(float(am_exact_row["bp4_sup"]), 4), round(float(am_exact_row["pp3_sup"]), 4), round(float(am_exact_row["pp3_mod"]), 4))
    am_5t_pm = _assign_5tier(vus_am, round(am_pmd_mod_hi, 4), round(am_pmd_sup_hi, 4), round(am_pmd_sup, 4), round(am_pmd_mod, 4))
    rv_5t_ex = _assign_5tier(vus_rev, round(float(rv_exact_row["bp4_mod"]), 4), round(float(rv_exact_row["bp4_sup"]), 4), round(float(rv_exact_row["pp3_sup"]), 4), round(float(rv_exact_row["pp3_mod"]), 4))
    rv_5t_pm = _assign_5tier(vus_rev, round(rev_pmd_bp4_mod, 4), round(rev_pmd_bp4_sup, 4), round(rev_pmd_sup, 4), round(rev_pmd_mod, 4))

    def _summarize_5tier(t_ex: np.ndarray, t_pm: np.ndarray) -> dict:
        diff = t_ex != t_pm
        one_only = (t_ex != 0) ^ (t_pm != 0)
        opp_dir = (t_ex * t_pm) < 0
        same_dir_strength = diff & (~one_only) & (~opp_dir)
        return {
            "any_tier_diff_n": int(np.sum(diff)),
            "any_tier_diff_pct": round(100.0 * float(np.mean(diff)), 2),
            "evidence_in_one_only_n": int(np.sum(one_only)),
            "evidence_in_one_only_pct": round(100.0 * float(np.mean(one_only)), 2),
            "exact_bp4_sup_vs_pmd_none_n": int(np.sum((t_ex == -1) & (t_pm == 0))),
            "pmd_pp3_sup_vs_exact_none_n": int(np.sum((t_pm == 1) & (t_ex == 0))),
            "same_direction_strength_diff_n": int(np.sum(same_dir_strength)),
            "opposite_direction_flip_n": int(np.sum(opp_dir)),
        }

    # Robustness: excluding 3 alleles sharing benchmark substitutions, deduplicating by substitution, and VUS-only (1,812)
    bm_hp_set_disc = set(bm["hgvs_p"].astype(str))
    vus_not_bm_hp = ~vus_2085["hgvs_p"].astype(str).isin(bm_hp_set_disc).to_numpy()
    vus_uniq_sub_mask = ~vus_2085["hgvs_p"].astype(str).duplicated(keep="first").to_numpy()
    am_6_no_w50_vals = [v for k, v in seven_methods_am.items() if k != "Pejaver_W50"]
    am_6_no_w50_any = (vus_am >= min(am_6_no_w50_vals)) & (vus_am < max(am_6_no_w50_vals))

    calibrator_moderate_discordance = {
        "vus_missense_total_in_master": int(len(vus_all)),
        "vus_missense_missing_dbnsfp_excluded": int(len(vus_all) - len(vus_2085)),
        "vus_missense_dbnsfp_scored": int(len(vus_2085)),
        # Primary directional absolute software comparison: PredictMD vs acmgscaler Exact.
        "primary_directional_exact_vs_predictmd": {
            "am_exact_mod_plus_2085": int(np.sum(vus_am >= am_ex_mod)),
            "am_predictmd_mod_plus_2085": int(np.sum(vus_am >= round(am_pmd_mod, 4))),
            "am_exact_minus_predictmd_n": int(np.sum((vus_am >= am_ex_mod) & (vus_am < round(am_pmd_mod, 4)))),
            "am_exact_minus_predictmd_pct": round(100.0 * float(np.mean((vus_am >= am_ex_mod) & (vus_am < round(am_pmd_mod, 4)))), 2),
            "am_exact_minus_predictmd_vus_only_1812_n": int(np.sum((vus_am >= am_ex_mod) & (vus_am < round(am_pmd_mod, 4)) & vus_is_pure_vus)),
            "am_exact_minus_predictmd_excl_3_bm_hp_n": int(np.sum((vus_am >= am_ex_mod) & (vus_am < round(am_pmd_mod, 4)) & vus_not_bm_hp)),
            "am_exact_minus_predictmd_uniq_sub_n": int(np.sum((vus_am >= am_ex_mod) & (vus_am < round(am_pmd_mod, 4)) & vus_uniq_sub_mask)),
            "am_exact_minus_predictmd_ac0_n": int(np.sum((vus_am >= am_ex_mod) & (vus_am < round(am_pmd_mod, 4)) & vus_ac0)),
            "am_extra_band_bench_p": int(np.sum((bm_am_arr >= am_ex_mod) & (bm_am_arr < round(am_pmd_mod, 4)) & (y_bm == 1))),
            "am_extra_band_bench_b": int(np.sum((bm_am_arr >= am_ex_mod) & (bm_am_arr < round(am_pmd_mod, 4)) & (y_bm == 0))),
            "revel_exact_mod_plus_2085": int(np.sum(vus_rev >= rv_ex_mod)),
            "revel_predictmd_mod_plus_2085": int(np.sum(vus_rev >= round(rev_pmd_mod, 4))),
            "revel_exact_minus_predictmd_n": int(np.sum((vus_rev >= min(rv_ex_mod, round(rev_pmd_mod, 4))) & (vus_rev < max(rv_ex_mod, round(rev_pmd_mod, 4))))),
            "revel_exact_minus_predictmd_pct": round(100.0 * float(np.mean((vus_rev >= min(rv_ex_mod, round(rev_pmd_mod, 4))) & (vus_rev < max(rv_ex_mod, round(rev_pmd_mod, 4))))), 2),
            "revel_exact_minus_predictmd_signed_n": int(np.sum(vus_rev >= rv_ex_mod) - np.sum(vus_rev >= round(rev_pmd_mod, 4))),
            "revel_exact_minus_predictmd_vus_only_1812_n": int(np.sum((vus_rev >= min(rv_ex_mod, round(rev_pmd_mod, 4))) & (vus_rev < max(rv_ex_mod, round(rev_pmd_mod, 4))) & vus_is_pure_vus)),
            "revel_exact_minus_predictmd_excl_3_bm_hp_n": int(np.sum((vus_rev >= min(rv_ex_mod, round(rev_pmd_mod, 4))) & (vus_rev < max(rv_ex_mod, round(rev_pmd_mod, 4))) & vus_not_bm_hp)),
            "revel_exact_minus_predictmd_uniq_sub_n": int(np.sum((vus_rev >= min(rv_ex_mod, round(rev_pmd_mod, 4))) & (vus_rev < max(rv_ex_mod, round(rev_pmd_mod, 4))) & vus_uniq_sub_mask)),
            "revel_exact_minus_predictmd_ac0_n": int(np.sum((vus_rev >= min(rv_ex_mod, round(rev_pmd_mod, 4))) & (vus_rev < max(rv_ex_mod, round(rev_pmd_mod, 4))) & vus_ac0)),
            "revel_extra_band_bench_p": int(np.sum((bm_rev_arr >= min(rv_ex_mod, round(rev_pmd_mod, 4))) & (bm_rev_arr < max(rv_ex_mod, round(rev_pmd_mod, 4))) & (y_bm == 1))),
            "revel_extra_band_bench_b": int(np.sum((bm_rev_arr >= min(rv_ex_mod, round(rev_pmd_mod, 4))) & (bm_rev_arr < max(rv_ex_mod, round(rev_pmd_mod, 4))) & (y_bm == 0))),
            "changed_in_both_am_and_revel": int(np.sum(
                ((vus_am >= am_ex_mod) != (vus_am >= round(am_pmd_mod, 4)))
                & ((vus_rev >= rv_ex_mod) != (vus_rev >= round(rev_pmd_mod, 4)))
            )),
        },
        "five_tier_shared_scale_exact_vs_predictmd": {
            "AlphaMissense": _summarize_5tier(am_5t_ex, am_5t_pm),
            "REVEL": _summarize_5tier(rv_5t_ex, rv_5t_pm),
            "both_any_tier_diff_n": int(np.sum((am_5t_ex != am_5t_pm) & (rv_5t_ex != rv_5t_pm))),
        },
        # Strictly matched estimator contrast (Matched Platt vs Matched Logit-SkewNorm)
        "matched_platt_vs_logit_skewnorm": {
            "am": _band_cnt(vus_am, min(round(am_platt_mod, 4), round(am_sk_logit_mod, 4)), max(round(am_platt_mod, 4), round(am_sk_logit_mod, 4)), bm_am_arr),
            "revel": _band_cnt(vus_rev, min(round(rv_platt_mod, 4), round(rv_sk_logit_mod, 4)), max(round(rv_platt_mod, 4), round(rv_sk_logit_mod, 4)), bm_rev_arr),
            "changed_in_both": int(np.sum(
                ((vus_am >= round(am_platt_mod, 4)) != (vus_am >= round(am_sk_logit_mod, 4)))
                & ((vus_rev >= round(rv_platt_mod, 4)) != (vus_rev >= round(rv_sk_logit_mod, 4)))
            )),
        },
        # Seven-method gene-level range and 21 pairwise contrasts.
        "seven_method_gene_level_summary": {
            "seven_methods_am_cutoffs": seven_methods_am,
            "seven_methods_revel_cutoffs": seven_methods_rev,
            "am_any_disagreement": _band_cnt(vus_am, am_matched_lo, am_matched_hi, bm_am_arr),
            "am_any_disagreement_excl_w50_n": int(np.sum(am_6_no_w50_any)),
            "am_any_disagreement_excl_w50_pct": round(100.0 * float(np.mean(am_6_no_w50_any)), 2),
            "am_any_disagreement_vus_only_1812_pct": round(100.0 * float(np.sum(am_7_any & vus_is_pure_vus)) / float(np.sum(vus_is_pure_vus)), 2),
            "revel_any_disagreement": _band_cnt(vus_rev, rv_matched_lo, rv_matched_hi, bm_rev_arr),
            "revel_any_disagreement_vus_only_1812_pct": round(100.0 * float(np.sum(rv_7_any & vus_is_pure_vus)) / float(np.sum(vus_is_pure_vus)), 2),
            "both_any_disagreement_n": int(np.sum(am_7_any & rv_7_any)),
            "median_21_pairs_am_n": int(np.median(am_21_counts)),
            "median_21_pairs_am_pct": round(100.0 * float(np.median(am_21_counts)) / float(n_vus_scored), 2),
            "median_21_pairs_revel_n": int(np.median(rv_21_counts)),
            "median_21_pairs_revel_pct": round(100.0 * float(np.median(rv_21_counts)) / float(n_vus_scored), 2),
            "n_pairs_am_gt_revel": int(sum(1 for a, r in zip(am_21_counts, rv_21_counts) if a > r)),
            "n_pairs_revel_gt_am": int(sum(1 for a, r in zip(am_21_counts, rv_21_counts) if r > a)),
            "incl_gw_am_n": int(np.sum(am_gw_any)),
            "incl_gw_revel_n": int(np.sum(rv_gw_any)),
            "incl_gw_both_n": int(np.sum(am_gw_any & rv_gw_any)),
            "incl_raw_skew_am_n": int(np.sum(am_raw_any)),
            "incl_raw_skew_revel_n": int(np.sum(rv_raw_any)),
            "incl_raw_skew_both_n": int(np.sum(am_raw_any & rv_raw_any)),
            "all_21_pairs": pair_21_rows,
        },
        "raw_vs_logit_model_dependence": raw_vs_logit_dep,
        # Named score bands for calibrator-choice comparison.
        "alphamissense_seven_method_gene_range": _band_cnt(vus_am, am_matched_lo, am_matched_hi, bm_am_arr),
        "revel_seven_method_gene_range": _band_cnt(vus_rev, rv_matched_lo, rv_matched_hi, bm_rev_arr),
        "alphamissense_published_predictmd_vs_exact": _band_cnt(vus_am, am_ex_mod, round(am_pmd_mod, 4), bm_am_arr),
        "alphamissense_published_predictmd_vs_cluster86": _band_cnt(vus_am, am_cl_mod, round(am_pmd_mod, 4), bm_am_arr),
        "alphamissense_exact_vs_cluster86": _band_cnt(vus_am, am_ex_mod, am_cl_mod, bm_am_arr),
        "revel_exact_vs_cluster86": _band_cnt(vus_rev, rv_ex_mod, rv_cl_mod, bm_rev_arr),
        "alphamissense_predictmd_vs_matched_platt": _band_cnt(vus_am, min(round(am_platt_mod, 4), round(am_pmd_mod, 4)), max(round(am_platt_mod, 4), round(am_pmd_mod, 4)), bm_am_arr),
        "revel_published_predictmd_vs_exact": _band_cnt(vus_rev, min(rv_ex_mod, round(rev_pmd_mod, 4)), max(rv_ex_mod, round(rev_pmd_mod, 4)), bm_rev_arr),
        "alphamissense_raw_skewnorm_sensitivity_envelope": _band_cnt(vus_am, min(round(am_sk_raw_mod, 4), am_matched_lo), am_matched_hi, bm_am_arr),
        "alphamissense_raw_skewnorm_added_below_exact": _band_cnt(vus_am, round(am_sk_raw_mod, 4), am_ex_mod, bm_am_arr),
        "revel_raw_skewnorm_sensitivity_envelope": _band_cnt(vus_rev, rv_matched_lo, max(rv_matched_hi, round(rv_sk_raw_mod, 4)), bm_rev_arr),
        # Non-Moderate tier discordance (PP3_Strong and BP4_Supporting across gene-level calibrators)
        "alphamissense_pp3_strong_switch_0_to_214": {
            "vus_2085_n": int(np.sum(vus_am >= 0.9900)),
            "vus_2085_pct": round(100.0 * float(np.mean(vus_am >= 0.9900)), 2),
        },
        "alphamissense_gene_bp4_sup_w50_vs_exact": {
            "w50_le_0p3550": int(np.sum(vus_am <= am_w50_bp4_sup)),
            "exact_le_0p6416": int(np.sum(vus_am <= am_ex_bp4_sup)),
            "diff_n": int(np.sum((vus_am > am_w50_bp4_sup) & (vus_am <= am_ex_bp4_sup))),
            "diff_pct": round(100.0 * float(np.mean((vus_am > am_w50_bp4_sup) & (vus_am <= am_ex_bp4_sup))), 2),
        },
        "alphamissense_gw_vs_predictmd_bp4_sup": {
            "gw_le_0p1690": int(np.sum(vus_am <= 0.1690)),
            "predictmd_le_0p4928": int(np.sum(vus_am <= am_pmd_sup_hi)),
            "diff_n": int(np.sum((vus_am > 0.1690) & (vus_am <= am_pmd_sup_hi))),
            "diff_pct": round(100.0 * float(np.mean((vus_am > 0.1690) & (vus_am <= am_pmd_sup_hi))), 2),
        },
        "alphamissense_gene_calibrators_lo": round(am_matched_lo, 4),
        "alphamissense_gene_calibrators_hi": round(am_matched_hi, 4),
        "alphamissense_vus_2085_discordant": int(np.sum(am_7_any)),
        "alphamissense_vus_2085_discordant_pct": round(100.0 * float(np.mean(am_7_any)), 2),
        "alphamissense_ac0_1113_discordant": int(np.sum(am_7_any & vus_ac0)),
        "revel_gene_calibrators_lo": round(rv_matched_lo, 4),
        "revel_gene_calibrators_hi": round(rv_matched_hi, 4),
        "revel_gene_vus_2085_discordant": int(np.sum(rv_7_any)),
        "revel_gene_vus_2085_discordant_pct": round(100.0 * float(np.mean(rv_7_any)), 2),
        "revel_gene_ac0_1113_discordant": int(np.sum(rv_7_any & vus_ac0)),
        "revel_incl_gw_hi": 0.7730,
        "revel_incl_gw_vus_2085_discordant": int(np.sum(rv_gw_any)),
        "revel_incl_gw_vus_2085_discordant_pct": round(100.0 * float(np.mean(rv_gw_any)), 2),
    }

    def eval_bp4_regimes(
        name: str,
        bp4_sup_cut: float,
        bp4_mod_cut: float | None,
        policy_mode: str = "collapsed_uncapped",
        retain_gw_mod_le: float | None = None,
        bp4_3pt_cut: float | None = None,
    ) -> dict:
        """Executable BP4 point-assignment policies:
          - 'collapsed_uncapped': <=bp4_mod_cut -> -2 (or -3 if bp4_3pt_cut), (mod, sup] -> -1, >sup -> 0.
          - 'extension_only_cap': Moderate-extension cap retaining GW BP4 Moderate (-2) at <=0.0990 (or -3 if <=0.0700),
            assigning Supporting (-1) across (0.0990, bp4_sup_cut] (both GW Supporting and expanded band), >sup -> 0.
          - 'blanket_cap': Blanket sensitivity rule capping every BP4 assignment <=bp4_sup_cut at Supporting (-1), >sup -> 0.
        """
        if policy_mode == "blanket_cap" or (policy_mode == "collapsed_uncapped" and bp4_mod_cut is None):
            vus_pts_bp4 = np.where(vus_am <= bp4_sup_cut, -1, 0)
            p_pts_bp4 = np.where(bm_p_am <= bp4_sup_cut, -1, 0)
            eff_mod_cut = None
            eff_3pt_cut = None
        elif policy_mode == "extension_only_cap":
            assert retain_gw_mod_le is not None
            vus_pts_bp4 = np.where(vus_am <= retain_gw_mod_le, -2, np.where(vus_am <= bp4_sup_cut, -1, 0))
            p_pts_bp4 = np.where(bm_p_am <= retain_gw_mod_le, -2, np.where(bm_p_am <= bp4_sup_cut, -1, 0))
            if bp4_3pt_cut is not None:
                vus_pts_bp4 = np.where(vus_am <= bp4_3pt_cut, -3, vus_pts_bp4)
                p_pts_bp4 = np.where(bm_p_am <= bp4_3pt_cut, -3, p_pts_bp4)
            eff_mod_cut = retain_gw_mod_le
            eff_3pt_cut = bp4_3pt_cut
        else:
            vus_pts_bp4 = np.where(vus_am <= bp4_mod_cut, -2, np.where(vus_am <= bp4_sup_cut, -1, 0))
            p_pts_bp4 = np.where(bm_p_am <= bp4_mod_cut, -2, np.where(bm_p_am <= bp4_sup_cut, -1, 0))
            if bp4_3pt_cut is not None:
                vus_pts_bp4 = np.where(vus_am <= bp4_3pt_cut, -3, vus_pts_bp4)
                p_pts_bp4 = np.where(bm_p_am <= bp4_3pt_cut, -3, p_pts_bp4)
            eff_mod_cut = bp4_mod_cut
            eff_3pt_cut = bp4_3pt_cut

        vus_pm2 = np.where(vus_ac0, 1, 0)
        vus_tot = vus_pm2 + vus_pts_bp4
        p_pm2 = np.where(bm_p_ac0, 1, 0)
        p_tot_singleton = p_pm2 + p_pts_bp4
        p_tot_acle1 = np.where(bm_p_ac_le1, 1, 0) + p_pts_bp4

        net_le_m1 = int(np.sum((vus_tot <= -1) & vus_ac0))
        net_m2 = int(np.sum((vus_tot <= -2) & vus_ac0))
        net_m1_exact = int(np.sum((vus_tot == -1) & vus_ac0))
        net_0 = int(np.sum((vus_tot == 0) & vus_ac0))
        net_p1 = int(np.sum((vus_tot == 1) & vus_ac0))
        assert net_le_m1 + net_0 + net_p1 == int(np.sum(vus_ac0)), f"AC=0 partition mismatch for {name}: {net_le_m1}+{net_0}+{net_p1}"

        return {
            "regime": name,
            "policy_mode": policy_mode,
            "bp4_sup_cut": round(float(bp4_sup_cut), 4),
            "bp4_mod_cut": round(float(eff_mod_cut), 4) if eff_mod_cut is not None else None,
            "bp4_3pt_cut": round(float(eff_3pt_cut), 4) if eff_3pt_cut is not None else None,
            "capped_at_supporting": policy_mode in {"extension_only_cap", "blanket_cap"},
            "vus_total_bp4_any": int(np.sum(vus_pts_bp4 < 0)),
            "vus_total_bp4_mod": int(np.sum(vus_pts_bp4 <= -2)),
            "vus_total_bp4_3pt": int(np.sum(vus_pts_bp4 <= -3)),
            "vus_ac0_bp4_any": int(np.sum((vus_pts_bp4 < 0) & vus_ac0)),
            "vus_ac0_bp4_3pt": int(np.sum((vus_pts_bp4 <= -3) & vus_ac0)),
            "vus_ac0_bp4_3pt_vus_only": int(np.sum((vus_pts_bp4 <= -3) & vus_ac0 & vus_is_pure_vus)),
            "vus_ac0_bp4_3pt_conflicting": int(np.sum((vus_pts_bp4 <= -3) & vus_ac0 & vus_is_conf)),
            "vus_ac0_net_le_minus1": net_le_m1,
            "vus_ac0_net_minus2": net_m2,
            "vus_ac0_net_minus1_exact": net_m1_exact,
            "vus_ac0_net_zero": net_0,
            "vus_ac0_net_plus1": net_p1,
            "vus_ac0_downgraded_to_lb_minus1": net_le_m1,
            "vus_ac0_downgraded_vus_only": int(np.sum((vus_tot <= -1) & vus_ac0 & vus_is_pure_vus)),
            "vus_ac0_downgraded_conflicting": int(np.sum((vus_tot <= -1) & vus_ac0 & vus_is_conf)),
            "vus_ac_gt0_downgraded_to_lb_minus1": int(np.sum((vus_tot <= -1) & (~vus_ac0))),
            "vus_all_downgraded_to_lb_minus1": int(np.sum(vus_tot <= -1)),
            "pathogenic_141_bp4_any": int(np.sum(p_pts_bp4 < 0)),
            "pathogenic_141_bp4_mod": int(np.sum(p_pts_bp4 <= -2)),
            "pathogenic_141_ac0_downgraded_to_lb_minus1": int(np.sum((p_tot_singleton <= -1) & bm_p_ac0)),
            "pathogenic_141_ac_gt0_downgraded_to_lb_minus1": int(np.sum((p_tot_singleton <= -1) & (~bm_p_ac0))),
            "pathogenic_141_singleton_downgraded_to_lb_minus1": int(np.sum(p_tot_singleton <= -1)),
            "pathogenic_141_singleton_downgraded_pm2_ac_le1": int(np.sum(p_tot_acle1 <= -1)),
            "benign_219_bp4_any": int(np.sum(am_s[y_bm == 0] <= bp4_sup_cut)),
            "benign_219_bp4_mod": 0 if eff_mod_cut is None else int(np.sum(am_s[y_bm == 0] <= eff_mod_cut)),
            "benign_219_bp4_3pt": 0 if eff_3pt_cut is None else int(np.sum(am_s[y_bm == 0] <= eff_3pt_cut)),
        }

    acmg_bp4_transitions = [
        eval_bp4_regimes("GW_AM_Safe_Floor (<=0.1690 / <=0.0990)", 0.1690, 0.0990, policy_mode="collapsed_uncapped"),
        eval_bp4_regimes("GW_AM_with_Bergquist_Minus3pt (<=0.1690 / <=0.0990 / <=0.0700)", 0.1690, 0.0990, policy_mode="collapsed_uncapped", bp4_3pt_cut=0.0700),
        eval_bp4_regimes("GW_AM_Blanket_Cap_Sup (all <=0.1690 capped at -1)", 0.1690, 0.0990, policy_mode="blanket_cap"),
        eval_bp4_regimes("PredictMD_AM_Collapsed_Uncapped (<=0.4928 / <=0.3630 collapsed to -2)", am_pmd_sup_hi, am_pmd_mod_hi, policy_mode="collapsed_uncapped"),
        eval_bp4_regimes("PredictMD_AM_Primary_ExtensionOnly_Cap (retain GW <=0.0990 at -2; (0.0990,0.4928] at -1)", am_pmd_sup_hi, am_pmd_mod_hi, policy_mode="extension_only_cap", retain_gw_mod_le=0.0990),
        eval_bp4_regimes("PredictMD_AM_Sensitivity_Blanket_Cap (all <=0.4928 capped at -1)", am_pmd_sup_hi, am_pmd_mod_hi, policy_mode="blanket_cap"),
        eval_bp4_regimes(f"acmgscaler_Exact_AM_Collapsed_Uncapped (<={am_ex_bp4_sup:.4f} / <={am_ex_bp4_mod:.4f})", am_ex_bp4_sup, am_ex_bp4_mod, policy_mode="collapsed_uncapped"),
        eval_bp4_regimes(f"acmgscaler_Exact_AM_Primary_ExtensionOnly_Cap (retain GW <=0.0990 at -2; (0.0990,{am_ex_bp4_sup:.4f}] at -1)", am_ex_bp4_sup, am_ex_bp4_mod, policy_mode="extension_only_cap", retain_gw_mod_le=0.0990),
        eval_bp4_regimes(f"acmgscaler_Exact_AM_Sensitivity_Blanket_Cap (all <={am_ex_bp4_sup:.4f} capped at -1)", am_ex_bp4_sup, am_ex_bp4_mod, policy_mode="blanket_cap"),
        eval_bp4_regimes(f"acmgscaler_89Cluster_AM_Collapsed_Uncapped (<={am_cl_bp4_sup:.4f} / <={am_cl_bp4_mod:.4f})", am_cl_bp4_sup, am_cl_bp4_mod, policy_mode="collapsed_uncapped"),
        eval_bp4_regimes(f"acmgscaler_89Cluster_AM_Primary_ExtensionOnly_Cap (retain GW <=0.0990 at -2; (0.0990,{am_cl_bp4_sup:.4f}] at -1)", am_cl_bp4_sup, am_cl_bp4_mod, policy_mode="extension_only_cap", retain_gw_mod_le=0.0990),
        eval_bp4_regimes(f"acmgscaler_89Cluster_AM_Sensitivity_Blanket_Cap (all <={am_cl_bp4_sup:.4f} capped at -1)", am_cl_bp4_sup, am_cl_bp4_mod, policy_mode="blanket_cap"),
    ]

    # Exact AC=0 band decomposition of the Moderate-extension cap reductions
    n_ac0_le_099 = int(np.sum((vus_am <= 0.0990) & vus_ac0))
    n_ac0_099_169 = int(np.sum((vus_am > 0.0990) & (vus_am <= 0.1690) & vus_ac0))
    n_ac0_169_363 = int(np.sum((vus_am > 0.1690) & (vus_am <= am_pmd_mod_hi) & vus_ac0))
    n_ac0_169_3861 = int(np.sum((vus_am > 0.1690) & (vus_am <= am_ex_bp4_mod) & vus_ac0))
    n_ac0_169_2747 = int(np.sum((vus_am > 0.1690) & (vus_am <= am_cl_bp4_mod) & vus_ac0))
    assert n_ac0_le_099 > 0 and n_ac0_099_169 > 0
    assert n_ac0_169_363 > 0
    assert n_ac0_169_3861 > 0
    assert n_ac0_169_2747 > 0
    n_ac0_169_4928 = int(np.sum((vus_am > 0.1690) & (vus_am <= am_pmd_sup_hi) & vus_ac0))
    n_ac0_169_6416 = int(np.sum((vus_am > 0.1690) & (vus_am <= am_ex_bp4_sup) & vus_ac0))
    n_ac0_169_4251 = int(np.sum((vus_am > 0.1690) & (vus_am <= am_cl_bp4_sup) & vus_ac0))
    bp4_extension_cap_ac0_decomposition = {
        "gw_mod_le_0p099_retained": n_ac0_le_099,
        "gw_sup_0p099_to_0p169_restored_to_minus1": n_ac0_099_169,
        "predictmd_above_0p169_to_0p363": n_ac0_169_363,
        "predictmd_total_above_0p099_reduced": n_ac0_099_169 + n_ac0_169_363,
        "exact_above_0p169_to_0p3861": n_ac0_169_3861,
        "exact_total_above_0p099_reduced": n_ac0_099_169 + n_ac0_169_3861,
        "cluster86_above_0p169_to_0p2747": n_ac0_169_2747,
        "cluster86_total_above_0p099_reduced": n_ac0_099_169 + n_ac0_169_2747,
        "policy2_extra_bp4_sup_net0_predictmd_vs_gw": n_ac0_169_4928,
        "policy2_extra_bp4_sup_net0_exact_vs_gw": n_ac0_169_6416,
        "policy2_extra_bp4_sup_net0_cluster86_vs_gw": n_ac0_169_4251,
    }

    # PP3 point-balance transitions toward Likely Pathogenic (>= +6 pts) on AC=0 VUS (PM2_Sup = +1 pt)
    # Includes optional Bergquist et al. (2025) +3-point tier (AlphaMissense [0.972, 0.990)) and exact VUS/Conflicting splits.
    def eval_pp3_lp_transitions(
        name: str,
        s_vec: np.ndarray,
        sup_c: float,
        mod_c: float,
        str_c: float | None,
        mod_plus_3pt_c: float | None = None,
    ) -> dict:
        pts = np.where(s_vec >= mod_c, 2, np.where(s_vec >= sup_c, 1, 0))
        if mod_plus_3pt_c is not None:
            pts = np.where(s_vec >= mod_plus_3pt_c, 3, pts)
        if str_c is not None:
            pts = np.where(s_vec >= str_c, 4, pts)
        base_ac0 = np.where(vus_ac0, 1, 0) + pts
        m_lp_1mod = ((base_ac0 + 2) >= 6) & vus_ac0
        return {
            "regime": name,
            "vus_all2085_pp3_strong": int(np.sum(pts == 4)),
            "vus_all2085_pp3_3pt_only": int(np.sum(pts == 3)),
            "vus_all2085_pp3_3pt_plus": int(np.sum(pts >= 3)),
            "vus_all2085_pp3_mod_plus": int(np.sum(pts >= 2)),
            "vus_all2085_pp3_sup_plus": int(np.sum(pts >= 1)),
            "vus_ac0_pp3_strong": int(np.sum((pts == 4) & vus_ac0)),
            "vus_ac0_pp3_strong_vus_only": int(np.sum((pts == 4) & vus_ac0 & vus_is_pure_vus)),
            "vus_ac0_pp3_strong_conflicting": int(np.sum((pts == 4) & vus_ac0 & vus_is_conf)),
            "vus_ac0_pp3_3pt_only": int(np.sum((pts == 3) & vus_ac0)),
            "vus_ac0_pp3_3pt_plus": int(np.sum((pts >= 3) & vus_ac0)),
            "vus_ac0_pp3_3pt_plus_vus_only": int(np.sum((pts >= 3) & vus_ac0 & vus_is_pure_vus)),
            "vus_ac0_pp3_3pt_plus_conflicting": int(np.sum((pts >= 3) & vus_ac0 & vus_is_conf)),
            "vus_ac0_pp3_mod_plus": int(np.sum((pts >= 2) & vus_ac0)),
            "vus_ac0_pp3_sup_plus": int(np.sum((pts >= 1) & vus_ac0)),
            "vus_ac0_lp_with_pm2_only": int(np.sum((base_ac0 >= 6) & vus_ac0)),
            "vus_ac0_lp_with_pm2_plus_1mod": int(np.sum(m_lp_1mod)),
            "vus_ac0_lp_with_pm2_plus_1mod_vus_only": int(np.sum(m_lp_1mod & vus_is_pure_vus)),
            "vus_ac0_lp_with_pm2_plus_1mod_conflicting": int(np.sum(m_lp_1mod & vus_is_conf)),
            "vus_ac0_lp_with_pm2_plus_1mod_1sup": int(np.sum(((base_ac0 + 3) >= 6) & vus_ac0)),
            "vus_ac0_lp_with_pm2_plus_1strong": int(np.sum(((base_ac0 + 4) >= 6) & vus_ac0)),
        }

    acmg_pp3_transitions = [
        eval_pp3_lp_transitions("AlphaMissense_GW_4tier (0.792/0.906/0.990)", vus_am, 0.7920, 0.9060, 0.9900),
        eval_pp3_lp_transitions("AlphaMissense_GW_with_Bergquist_3pt (0.792/0.906/0.972/0.990)", vus_am, 0.7920, 0.9060, 0.9900, mod_plus_3pt_c=0.9720),
        eval_pp3_lp_transitions(f"AlphaMissense_PredictMD ({am_pmd_sup:.4f}/{am_pmd_mod:.4f}/no Str)", vus_am, am_pmd_sup, am_pmd_mod, None),
        eval_pp3_lp_transitions(f"AlphaMissense_PredictMD_plus_GW_Str ({am_pmd_sup:.4f}/{am_pmd_mod:.4f}/0.990)", vus_am, am_pmd_sup, am_pmd_mod, 0.9900),
        eval_pp3_lp_transitions(f"AlphaMissense_PredictMD_plus_GW_3pt_4pt ({am_pmd_sup:.4f}/{am_pmd_mod:.4f}/0.972/0.990)", vus_am, am_pmd_sup, am_pmd_mod, 0.9900, mod_plus_3pt_c=0.9720),
        eval_pp3_lp_transitions(f"AlphaMissense_W50 ({am_w50_sup:.4f}/{am_w50_mod:.4f}/no Str)", vus_am, am_w50_sup, am_w50_mod, None),
        eval_pp3_lp_transitions("REVEL_GW (0.644/0.773/0.932)", vus_rev, 0.6440, 0.7730, 0.9320),
        eval_pp3_lp_transitions(f"REVEL_PredictMD ({rev_pmd_sup:.4f}/{rev_pmd_mod:.4f}/no Str)", vus_rev, rev_pmd_sup, rev_pmd_mod, None),
        eval_pp3_lp_transitions(f"REVEL_W50 ({rev_w50_sup:.4f}/{rev_w50_mod:.4f}/no Str)", vus_rev, rev_w50_sup, rev_w50_mod, None),
    ]

    # PredictMD Pfam domain-cluster BP4 benign-tail summary.
    pmd_pfam_bp4_audit = []
    for dc in pmd_live["AlphaMissense"].get("domain_clusters", []):
        bp4_mod_hi = max([float(r["upperBound"]) for r in dc.get("ranges", []) if r["acmgCriterion"] == "BP4" and r["evidenceStrength"] == "moderate"], default=None)
        bp4_sup_hi = max([float(r["upperBound"]) for r in dc.get("ranges", []) if r["acmgCriterion"] == "BP4" and r["evidenceStrength"] == "supporting"], default=None)
        pp3_mod_lo = min([float(r["lowerBound"]) for r in dc.get("ranges", []) if r["acmgCriterion"] == "PP3" and r["evidenceStrength"] == "moderate"], default=None)
        pmd_pfam_bp4_audit.append({
            "cluster": dc.get("cluster"),
            "pfam_domains": dc.get("pfam_domains", []),
            "variant_count": dc.get("variantCount"),
            "bp4_mod_hi": bp4_mod_hi,
            "bp4_sup_hi": bp4_sup_hi,
            "pp3_mod_lo": pp3_mod_lo,
        })

    # =========================================================================
    # ANALYSIS 3: Live (or frozen offline) gnomAD v2.1.1 & v3.1.2 Overlap Audit
    #             + Subgroup Benchmarking
    # =========================================================================
    gnomad_meta_path = OUT_DIR / "gnomad_v2_v3_v4_dync1h1_snapshot_20261207.json"
    gnomad_v23_csv = OUT_DIR / "gnomad_v2_v3_benign_membership.csv"
    gnomad_mane_csv = OUT_DIR / "gnomad_r4_mane_enst00000360184_pass_hc_loftee_variants.csv"
    if args.offline_snapshots or args.reuse_gnomad_snapshot:
        print("[3/6] Loading frozen 2026-12-07 gnomAD v2.1.1 / v3.1.2 / v4.1 MANE snapshots...", flush=True)
        src_meta = gnomad_meta_path if gnomad_meta_path.exists() else (
            (IN_DIR / "gnomad_v2_v3_v4_dync1h1_snapshot_20261207.json")
            if (IN_DIR / "gnomad_v2_v3_v4_dync1h1_snapshot_20261207.json").exists()
            else _resolve_in(IN_DIR, "gnomad_v2_v3_v4_dync1h1_snapshot_20261206.json")
        )
        gnomad_meta = json.loads(src_meta.read_text(encoding="utf-8"))
        if src_meta != gnomad_meta_path:
            write_strict_json(gnomad_meta_path, gnomad_meta)
        src_v23 = gnomad_v23_csv if gnomad_v23_csv.exists() else _resolve_in(IN_DIR, "gnomad_v2_v3_benign_membership.csv")
        v23_df = pd.read_csv(src_v23)
        if src_v23 != gnomad_v23_csv:
            v23_df.to_csv(gnomad_v23_csv, index=False)
        v23_map = v23_df.set_index("eval_id")
        in_r2 = bm["eval_id"].map(v23_map["in_gnomad_v2_1"]).fillna(False).astype(bool)
        in_r3 = bm["eval_id"].map(v23_map["in_gnomad_v3_1"]).fillna(False).astype(bool)
        gnomad_snap = {"r4_constraint": gnomad_meta["r4_constraint"], "r4_mane_variants": None, "r4_mane_raw_hc_count": gnomad_meta.get("r4_mane_raw_hc_count", 164)}
    else:
        print("[3/6] Fetching live gnomAD v2.1.1 / v3.1.2 / v4.1 MANE (ENST00000360184) snapshots...", flush=True)
        gnomad_snap = fetch_gnomad_gene_snapshots()
        raw_hc_cnt = sum(1 for v in gnomad_snap["r4_mane_variants"] if v.get("lof") == "HC")
        gnomad_snap["r4_mane_raw_hc_count"] = raw_hc_cnt
        write_strict_json(gnomad_meta_path, {
            "retrieved_at_utc": gnomad_snap["retrieved_at_utc"],
            "gene_id": gnomad_snap["gene_id"],
            "mane_transcript_id": "ENST00000360184",
            "r4_constraint": gnomad_snap["r4_constraint"],
            "r2_1_count": gnomad_snap["r2_1_count"],
            "r3_count": gnomad_snap["r3_count"],
            "r4_mane_count": gnomad_snap["r4_mane_count"],
            "r4_mane_raw_hc_count": raw_hc_cnt,
        })

        def has_pos_ac(v: dict) -> bool:
            ex_ac = (v.get("exome") or {}).get("ac") or 0
            ge_ac = (v.get("genome") or {}).get("ac") or 0
            return (ex_ac + ge_ac) > 0

        r3_vid_set = set()
        r3_hgvsp_set = set()
        for v in gnomad_snap["r3_variants"]:
            if has_pos_ac(v):
                r3_vid_set.add(str(v.get("variant_id", "")))
                hp = str(v.get("hgvsp") or "")
                if hp.startswith("p."):
                    r3_hgvsp_set.add(hp)

        r2_hgvsp_set = set()
        r2_hgvsc_set = set()
        for v in gnomad_snap["r2_1_variants"]:
            if has_pos_ac(v):
                hp = str(v.get("hgvsp") or "")
                hc = str(v.get("hgvsc") or "")
                if hp.startswith("p."):
                    r2_hgvsp_set.add(hp)
                if hc.startswith("c."):
                    r2_hgvsc_set.add(hc)

        bm_vid = bm.apply(lambda r: f"14-{int(r['pos'])}-{r['ref']}-{r['alt']}", axis=1)
        bm_hp = bm["hgvs_p"].astype(str)
        bm_hc = bm["hgvs_c"].astype(str)
        in_r3 = bm_vid.isin(r3_vid_set) | bm_hp.isin(r3_hgvsp_set)
        in_r2 = bm_hp.isin(r2_hgvsp_set) | bm_hc.isin(r2_hgvsc_set)
        pd.DataFrame({
            "eval_id": bm["eval_id"].to_numpy(),
            "variant_id": bm_vid.to_numpy(),
            "hgvs_p": bm_hp.to_numpy(),
            "label_clinvar_1star": y_bm,
            "in_gnomad_v2_1": in_r2.to_numpy(),
            "in_gnomad_v3_1": in_r3.to_numpy(),
        }).to_csv(gnomad_v23_csv, index=False)

    in_r2_or_r3 = in_r2 | in_r3
    in_r4 = bm["gnomad_ac"].fillna(0) > 0

    bm["in_gnomad_v2_1"] = in_r2.to_numpy()
    bm["in_gnomad_v3_1"] = in_r3.to_numpy()
    bm["in_gnomad_v2_or_v3"] = in_r2_or_r3.to_numpy()

    ben_mask = y_bm == 0
    n_b_r2 = int(np.sum(ben_mask & in_r2.to_numpy()))
    n_b_r3 = int(np.sum(ben_mask & in_r3.to_numpy()))
    n_b_r23 = int(np.sum(ben_mask & in_r2_or_r3.to_numpy()))
    n_b_v4_only = int(np.sum(ben_mask & in_r4.to_numpy() & (~in_r2_or_r3.to_numpy())))
    n_b_absent_r23 = int(np.sum(ben_mask & (~in_r2_or_r3.to_numpy())))
    n_b_absent_all = int(np.sum(ben_mask & (~in_r4.to_numpy()) & (~in_r2_or_r3.to_numpy())))
    n_p_r23 = int(np.sum((~ben_mask) & in_r2_or_r3.to_numpy()))
    n_p_v4_only = int(np.sum((~ben_mask) & in_r4.to_numpy() & (~in_r2_or_r3.to_numpy())))
    n_p_absent_all = int(np.sum((~ben_mask) & (~in_r4.to_numpy()) & (~in_r2_or_r3.to_numpy())))

    print(
        f"  Benign controls (n={n_b_bm}): v2.1={n_b_r2}, v3.1={n_b_r3}, v2|v3={n_b_r23} ({100*n_b_r23/n_b_bm:.1f}%), "
        f"v4-only_novel={n_b_v4_only}, absent_v2v3={n_b_absent_r23} ({100*n_b_absent_r23/n_b_bm:.1f}%), absent_all={n_b_absent_all}",
        flush=True,
    )

    # Subgroup benchmarking on repaired n=368 (145 P vs 223 B)
    sub_absent_v23_mask = (y_bm == 1) | ((y_bm == 0) & (~in_r2_or_r3.to_numpy()))
    sub_absent_all_releases_mask = (y_bm == 1) | ((y_bm == 0) & (~in_r2_or_r3.to_numpy()) & (~in_r4.to_numpy()))
    sub_v4only_mask = (y_bm == 1) | ((y_bm == 0) & in_r4.to_numpy() & (~in_r2_or_r3.to_numpy()))
    sub_ac0_mask = bm["gnomad_ac"].fillna(0).to_numpy() == 0

    leakage_audit = {
        "n_benign_total": n_b_bm,
        "n_pathogenic_total": n_p_bm,
        "benign_219_in_gnomad_v2_1": n_b_r2,
        "benign_219_in_gnomad_v3_1": n_b_r3,
        "benign_219_in_gnomad_v2_or_v3": n_b_r23,
        "benign_219_in_gnomad_v2_or_v3_pct": round(100.0 * n_b_r23 / float(n_b_bm), 2),
        "benign_219_in_gnomad_v4_only_not_v2v3": n_b_v4_only,
        "benign_219_absent_gnomad_v2_and_v3": n_b_absent_r23,
        "benign_219_absent_gnomad_v2_and_v3_pct": round(100.0 * n_b_absent_r23 / float(n_b_bm), 2),
        "benign_219_absent_all_gnomad": n_b_absent_all,
        "pathogenic_141_in_gnomad_v2_or_v3": n_p_r23,
        "pathogenic_141_in_gnomad_v4_only_not_v2v3": n_p_v4_only,
        "pathogenic_141_absent_all_gnomad": n_p_absent_all,
        "subgroup_performance": {},
    }
    for tname, col in [
        ("AlphaMissense", "ext_alphamissense"),
        ("REVEL", "ext_revel"),
        ("BayesDel_noAF", "ext_bayesdel_noaf"),
        ("MPC", "ext_mpc"),
        ("ESM1b", "ext_esm1b_raw"),
    ]:
        s_all = bm[col].astype(float).to_numpy()
        if tname == "ESM1b":
            s_all = -s_all  # higher = more pathogenic
        d_t = {}
        for sname, smask in [
            ("all_n360", np.ones(len(bm), dtype=bool)),
            ("v2v3_absent_benign", sub_absent_v23_mask),
            ("all_releases_absent_benign", sub_absent_all_releases_mask),
            ("v4_only_novel_benign", sub_v4only_mask),
            ("gnomad_v4_ac0", sub_ac0_mask),
        ]:
            yy = y_bm[smask]
            ss = s_all[smask]
            cc = cl_bm[smask]
            d_t[sname] = {
                "n_p": int(np.sum(yy == 1)),
                "n_b": int(np.sum(yy == 0)),
                "auroc": float(roc_auc_score(yy, ss)),
                "am_bp4_recall_0p169": float(np.mean(ss[yy == 0] <= 0.1690)) if tname == "AlphaMissense" else None,
                "am_bp4_recall_0p4928": float(np.mean(ss[yy == 0] <= 0.4928)) if tname == "AlphaMissense" else None,
            }
        leakage_audit["subgroup_performance"][tname] = d_t

    # Record v4-only novel benign ranking (MPC ranks 1st at 0.9972 vs AM 0.9809).
    v4_only_ranking = sorted(
        [(tn, round(sd["v4_only_novel_benign"]["auroc"], 4)) for tn, sd in leakage_audit["subgroup_performance"].items()],
        key=lambda t: t[1],
        reverse=True,
    )
    leakage_audit["v4_only_novel_benign_ranking"] = [{"predictor": p, "auroc": a} for p, a in v4_only_ranking]

    # Add PredictMD (0.1690, 0.4928] Katz upper bounds in earlier-release-neg B (141 P / 25 B) and 2-star (37 P / 53 B).
    iv_pmd_exp = (am_s > 0.1690) & (am_s <= am_pmd_sup_hi)
    m_erneg = sub_absent_v23_mask
    kz_pmd_erneg = katz_lr_bounds(
        int(np.sum(iv_pmd_exp & m_erneg & (y_bm == 1))), int(np.sum(m_erneg & (y_bm == 1))),
        int(np.sum(iv_pmd_exp & m_erneg & (y_bm == 0))), int(np.sum(m_erneg & (y_bm == 0))), alpha=0.10,
    )
    m_2s_early = (bm["clinvar_stars"].fillna(0) >= 2).to_numpy()
    kz_pmd_2s = katz_lr_bounds(
        int(np.sum(iv_pmd_exp & m_2s_early & (y_bm == 1))), int(np.sum(m_2s_early & (y_bm == 1))),
        int(np.sum(iv_pmd_exp & m_2s_early & (y_bm == 0))), int(np.sum(m_2s_early & (y_bm == 0))), alpha=0.10,
    )
    bp4_ac0_subgroup_extra = {
        "predictmd_0p169_to_0p4928_earlier_release_neg_B_141P_25B": {
            "tp": kz_pmd_erneg["tp"], "n_p": kz_pmd_erneg["n_p"],
            "fp": kz_pmd_erneg["fp"], "n_b": kz_pmd_erneg["n_b"],
            "lr_point": kz_pmd_erneg["lr_point"],
            "katz90_ci": [kz_pmd_erneg["ci_lo"], kz_pmd_erneg["ci_hi"]],
        },
        "predictmd_0p169_to_0p4928_2star_37P_53B": {
            "tp": kz_pmd_2s["tp"], "n_p": kz_pmd_2s["n_p"],
            "fp": kz_pmd_2s["fp"], "n_b": kz_pmd_2s["n_b"],
            "lr_point": kz_pmd_2s["lr_point"],
            "katz90_ci": [kz_pmd_2s["ci_lo"], kz_pmd_2s["ci_hi"]],
        },
    }

    # =========================================================================
    # ANALYSIS 4: Cleaned Functional (Hoang in/out-of-benchmark; Marzo n=14
    #             excl. AC=314 p.Val2734Met) & Cleaned Clinical Phenotype +
    #             Same-Codon Phenotype Discordance Catalog
    # =========================================================================
    print("[4/6] Running cleaned functional (Hoang split; Marzo n=14) & phenotype/same-codon audits...", flush=True)
    # Hoang n=12 motility constructs split by benchmark membership
    hoang_12 = s11[s11["assay_category"].astype(str) == "Single_Molecule_Motility_Assayed"].copy()
    assert len(hoang_12) == 12, f"Expected 12 Hoang motility constructs, got {len(hoang_12)}"
    h_in_bm = hoang_12["benchmark_membership"].astype(str).str.startswith("In_Benchmark")
    h_prox = hoang_12["benchmark_membership"].astype(str).str.startswith("Out_of_Benchmark_ProxNbr")
    h_disj = hoang_12["benchmark_membership"].astype(str).str.startswith("Out_of_Benchmark_Disjoint")
    assert int(h_in_bm.sum()) == 6 and int(h_prox.sum()) == 3 and int(h_disj.sum()) == 3, (
        f"Hoang split mismatch: in={h_in_bm.sum()}, prox={h_prox.sum()}, disj={h_disj.sum()}"
    )

    # Marzo n=14 matched non-benign constructs excluding ClinVar-benign p.Val236Ile, proxy R3201N, and AC=314 p.Val2734Met.
    # Determine benchmark membership at the amino-acid substitution level directly against the
    # frozen n=360 missense benchmark (matching p.Trp673Cys to 1-star LP c.2019G>T in V3COMP_0030),
    # and apply the >5 aa component-disjoint rule symmetrically with Hoang H4 (separating proximal p.Lys129Ile at 0 aa).
    m_15 = s17[s17["mutant_residue_matched_nonbenign_n15"].astype(str).str.lower().isin(["true", "1", "yes"])].copy()
    assert len(m_15) == 15
    m_14 = m_15[m_15["human_hgvs_p"] != "p.Val2734Met"].copy()
    assert len(m_14) == 14, f"Expected 14 cleaned Marzo constructs, got {len(m_14)}"
    bm_hp_set = set(bm["hgvs_p"].astype(str))
    bm_aa_all = bm["aa_pos"].astype(int).to_numpy()
    m14_in_bm = m_14["human_hgvs_p"].astype(str).isin(bm_hp_set)
    m14_min_aa_dist = np.array([int(np.min(np.abs(bm_aa_all - int(a)))) for a in m_14["aa_pos"].astype(int)], dtype=int)
    m14_out_bm = ~m14_in_bm
    m14_prox = m14_out_bm.to_numpy() & (m14_min_aa_dist <= 5)
    m14_disj = m14_out_bm.to_numpy() & (m14_min_aa_dist > 5)
    assert int(m14_in_bm.sum()) == 9 and int(m14_out_bm.sum()) == 5 and int(m14_prox.sum()) == 1 and int(m14_disj.sum()) == 4, (
        f"Unexpected Marzo partition: in={int(m14_in_bm.sum())}, out={int(m14_out_bm.sum())}, prox={int(m14_prox.sum())}, disj={int(m14_disj.sum())}"
    )
    m14_wt = m_14["wt_residue_identical"].astype(str).str.lower().isin(["true", "1", "yes"])

    # Merge native structural distances for Marzo n=14 (same exact residue lookup from Master + Table_S2C)
    s2c_by_aa = s2c.drop_duplicates("aa_pos").set_index("aa_pos")
    m14_aa = m_14["aa_pos"].astype(int).to_numpy()
    m14_cdd = m_14["marzo_cdd_score"].astype(float).to_numpy()
    m14_pole = m_14["pole_3d_score"].astype(float).to_numpy()
    m14_am = m_14["AlphaMissense"].astype(float).to_numpy()
    m14_rev = m_14["REVEL"].astype(float).to_numpy()
    # Nucleotide-Mg2+ and phi-to-open from Master (fallback Table_S2C for p.Arg2720Lys)
    m_by_aa = master.dropna(subset=["aa_pos"]).drop_duplicates("aa_pos").set_index("aa_pos")
    d_nuc_14 = np.array([
        float(m_by_aa.loc[a, "d_nucleotide_mg_native_A"]) if (a in m_by_aa.index and pd.notna(m_by_aa.loc[a, "d_nucleotide_mg_native_A"]))
        else float(s2c_by_aa.loc[a, "d_nucleotide_mg_native_A"])
        for a in m14_aa
    ])
    d_phi_14 = np.array([
        float(m_by_aa.loc[a, "delta_phi_opening_A"]) if (a in m_by_aa.index and pd.notna(m_by_aa.loc[a, "delta_phi_opening_A"]))
        else float(s2c_by_aa.loc[a, "delta_phi_opening_A"])
        for a in m14_aa
    ])

    marzo_n14_stats = {
        "n_total": 14,
        "excluded_variants": [
            "p.Val236Ile (ClinVar B/LB, gnomAD AC=26)",
            "R3201N (yeast substitution proxy for human p.Arg3384Gln)",
            "p.Val2734Met (gnomAD AC=314 polymorphism, AF~2e-4, ClinVar Conflicting)",
        ],
        "n_in_benchmark": int(m14_in_bm.sum()),
        "n_out_of_benchmark": int(m14_out_bm.sum()),
        "n_proximal_le5aa": int(m14_prox.sum()),
        "n_strict_disjoint": int(m14_disj.sum()),
        "in_benchmark_variants": sorted(m_14.loc[m14_in_bm, "human_hgvs_p"].astype(str).tolist()),
        "proximal_variants": sorted(m_14.loc[m14_prox, "human_hgvs_p"].astype(str).tolist()),
        "strict_disjoint_variants": sorted(m_14.loc[m14_disj, "human_hgvs_p"].astype(str).tolist()),
        "n_wt_identical": int(m14_wt.sum()),
        "aa_pos_raw": {
            "rho": float(stats.spearmanr(m14_aa, m14_cdd).statistic),
            "p": float(stats.spearmanr(m14_aa, m14_cdd).pvalue),
        },
        "pole_3d": exact_partial_spearman(m14_pole, m14_cdd, m14_aa),
        "d_nucleotide_mg": exact_partial_spearman(d_nuc_14, m14_cdd, m14_aa),
        "delta_phi_open": exact_partial_spearman(d_phi_14, m14_cdd, m14_aa),
        "alphamissense": exact_partial_spearman(m14_am, m14_cdd, m14_aa),
        "revel": exact_partial_spearman(m14_rev, m14_cdd, m14_aa),
    }
    # WT-identical n=6 (check p.Val2734Met was not WT-identical -> n_wt == 6)
    wt_mask = m14_wt.to_numpy()
    marzo_n14_stats["wt_identical_subset"] = {
        "n": int(np.sum(wt_mask)),
        "aa_pos_raw": {
            "rho": float(stats.spearmanr(m14_aa[wt_mask], m14_cdd[wt_mask]).statistic),
            "p": float(stats.spearmanr(m14_aa[wt_mask], m14_cdd[wt_mask]).pvalue),
        },
        "pole_3d": exact_partial_spearman(m14_pole[wt_mask], m14_cdd[wt_mask], m14_aa[wt_mask]),
    }

    # Marzo n=15 sensitivity including conflicting polymorphism p.Val2734Met plus stratified within-source check.
    m15_aa = m_15["aa_pos"].astype(int).to_numpy()
    m15_cdd = m_15["marzo_cdd_score"].astype(float).to_numpy()
    m15_pole = m_15["pole_3d_score"].astype(float).to_numpy()
    marzo_n14_stats["n15_including_pVal2734Met_sensitivity"] = {
        "n": 15,
        "df": 12,
        "p_value_method": "t-approximated (df = n - 3 = 12)",
        "pole_3d": exact_partial_spearman(m15_pole, m15_cdd, m15_aa),
    }
    m14_open_src = np.array([str(s2c_by_aa.loc[a, "delta_phi_opening_source"]) for a in m14_aa])
    strat_src = {}
    for src_lbl in ["matched_native_heavy_atom", "matched_ca_scaffold"]:
        smk = m14_open_src == src_lbl
        strat_src[src_lbl] = {
            "n": int(np.sum(smk)),
            "aa_min": int(np.min(m14_aa[smk])),
            "aa_max": int(np.max(m14_aa[smk])),
            "pole_3d_raw_rho": float(stats.spearmanr(m14_pole[smk], m14_cdd[smk]).statistic),
            "pole_3d_raw_p": float(stats.spearmanr(m14_pole[smk], m14_cdd[smk]).pvalue),
            "delta_phi_raw_rho": float(stats.spearmanr(d_phi_14[smk], m14_cdd[smk]).statistic),
            "delta_phi_raw_p": float(stats.spearmanr(d_phi_14[smk], m14_cdd[smk]).pvalue),
            "d_nuc_raw_rho": float(stats.spearmanr(d_nuc_14[smk], m14_cdd[smk]).statistic),
            "d_nuc_raw_p": float(stats.spearmanr(d_nuc_14[smk], m14_cdd[smk]).pvalue),
        }
    marzo_n14_stats["p_value_method"] = "t-approximated (df = n - 3 = 11)"
    marzo_n14_stats["stratified_by_opening_atom_source"] = strat_src

    # Exact Clopper-Pearson 95% CIs, nearest benchmark distances, and shared-construct disclosure for Hoang and Marzo.
    hoang_disj_df = hoang_12[h_disj]
    hoang_disj_nearest_dist = {
        str(r["hgvs_p"]): int(np.min(np.abs(bm_aa_all - int(r["aa_pos"]))))
        for _, r in hoang_disj_df.iterrows()
    }
    marzo_out_nearest_dist = {
        str(r["human_hgvs_p"]): int(np.min(np.abs(bm_aa_all - int(r["aa_pos"]))))
        for _, r in m_14[m14_out_bm].iterrows()
    }
    hoang_marzo_shared_disjoint = sorted(set(hoang_disj_df["hgvs_p"]) & set(m_14.loc[m14_disj, "human_hgvs_p"]))
    hoang_marzo_shared_all_out_bm = sorted(set(hoang_12.loc[~h_in_bm, "hgvs_p"]) & set(m_14.loc[m14_out_bm, "human_hgvs_p"]))
    functional_panel_metadata = {
        "hoang_disjoint_3of4_clopper_pearson_ci95_pct": [round(100.0 * v, 1) for v in clopper_pearson_ci95(3, 4)],
        "hoang_strict_excl_Y970C_3of3_clopper_pearson_ci95_pct": [round(100.0 * v, 1) for v in clopper_pearson_ci95(3, 3)],
        "marzo_disjoint_4of4_clopper_pearson_ci95_pct": [round(100.0 * v, 1) for v in clopper_pearson_ci95(4, 4)],
        "marzo_out_of_bm_5of5_clopper_pearson_ci95_pct": [round(100.0 * v, 1) for v in clopper_pearson_ci95(5, 5)],
        "hoang_disjoint_nearest_benchmark_aa_dist": hoang_disj_nearest_dist,
        "marzo_out_of_benchmark_nearest_aa_dist": marzo_out_nearest_dist,
        "marzo_pTrp673Cys_join_bug_reconciliation": (
            "p.Trp673Cys is encoded by two master alleles: c.2019G>C (0-star VUS) and c.2019G>T (1-star LP, "
            "label_clinvar_1star=1, V3COMP_0030). Matching Marzo protein constructs by amino-acid substitution "
            "correctly classifies p.Trp673Cys as in-benchmark (n=9), leaving 1 same-codon proximal allele "
            "(p.Lys129Ile, 0 aa to p.Lys129Glu) and 4 strictly component-disjoint alleles (M4: p.Glu2616Lys, "
            "p.Arg2720Lys, p.Lys3336Asn, p.His3822Pro; 8-25 aa from benchmark)."
        ),
        "shared_across_both_external_subsets": hoang_marzo_shared_disjoint,
        "shared_including_proximal_hoang": hoang_marzo_shared_all_out_bm,
        "w50_hoang_disjoint_loss_audit": {
            "below_0p906_already": ["p.Tyr970Cys"],
            "lost_moving_0p906_to_0p9774": ["p.His3822Pro", "p.Glu1518Lys"],
            "total_missed_at_w50_of_4": 3,
            "additionally_missed_beyond_0p906": 2,
        },
    }

    # Functional sensitivity split table across all calibration regimes
    func_regimes = [
        ("AlphaMissense_GW_Mod (>=0.9060)", "ext_alphamissense", "AlphaMissense", 0.9060),
        ("AlphaMissense_PredictMD (>=0.9289)", "ext_alphamissense", "AlphaMissense", round(am_pmd_mod, 4)),
        ("AlphaMissense_MatchedPlatt_0p0441", "ext_alphamissense", "AlphaMissense", matched_cal["tools"]["AlphaMissense"]["matched_platt"]["by_prior"]["0.0441"]["cluster90_cutoffs"]["pp3_mod"]),
        ("AlphaMissense_MatchedSkew_0p0441", "ext_alphamissense", "AlphaMissense", matched_cal["tools"]["AlphaMissense"]["matched_mixskewnorm"]["by_prior"]["0.0441"]["cluster90_cutoffs"]["pp3_mod"]),
        (f"AlphaMissense_acmgscaler_Exact (>={am_ex_mod:.4f})", "ext_alphamissense", "AlphaMissense", am_ex_mod),
        (f"AlphaMissense_acmgscaler_89Cl (>={am_cl_mod:.4f})", "ext_alphamissense", "AlphaMissense", am_cl_mod),
        (f"AlphaMissense_acmgscaler_Logit (>={am_lg_mod:.4f})", "ext_alphamissense", "AlphaMissense", am_lg_mod),
        (f"AlphaMissense_Pejaver_W50 (>={am_w50_mod:.4f})", "ext_alphamissense", "AlphaMissense", am_w50_mod),
        ("REVEL_GW_Mod (>=0.7730)", "ext_revel", "REVEL", 0.7730),
        ("REVEL_PredictMD (>=0.4899)", "ext_revel", "REVEL", round(rev_pmd_mod, 4)),
        ("REVEL_MatchedPlatt_0p0441", "ext_revel", "REVEL", matched_cal["tools"]["REVEL"]["matched_platt"]["by_prior"]["0.0441"]["cluster90_cutoffs"]["pp3_mod"]),
        ("REVEL_MatchedSkew_0p0441", "ext_revel", "REVEL", matched_cal["tools"]["REVEL"]["matched_mixskewnorm"]["by_prior"]["0.0441"]["cluster90_cutoffs"]["pp3_mod"]),
        (f"REVEL_acmgscaler_Exact (>={rv_ex_mod:.4f})", "ext_revel", "REVEL", rv_ex_mod),
        (f"REVEL_acmgscaler_89Cl (>={rv_cl_mod:.4f})", "ext_revel", "REVEL", rv_cl_mod),
        (f"REVEL_acmgscaler_Logit (>={rv_lg_mod:.4f})", "ext_revel", "REVEL", rv_lg_mod),
        (f"REVEL_Pejaver_W50 (>={rv_w50_mod:.4f})", "ext_revel", "REVEL", rv_w50_mod),
        ("BayesDel_noAF_GW (>=0.2700)", "ext_bayesdel_noaf", "BayesDel_noAF", 0.2700),
        ("BayesDel_noAF_MatchedPlatt_0p0441", "ext_bayesdel_noaf", "BayesDel_noAF", matched_cal["tools"]["BayesDel_noAF"]["matched_platt"]["by_prior"]["0.0441"]["cluster90_cutoffs"]["pp3_mod"]),
        (f"BayesDel_noAF_W50 (>={bd_w50_mod:.4f})", "ext_bayesdel_noaf", "BayesDel_noAF", bd_w50_mod),
        ("MPC_GW (>=1.8280)", "ext_mpc", "MPC", 1.8280),
        (f"MPC_W50 (>={mpc_w50_mod:.4f})", "ext_mpc", "MPC", mpc_w50_mod),
    ]
    func_split_rows = []
    for rname, hcol, mcol, thr in func_regimes:
        if thr is None:
            continue
        hv = hoang_12[hcol].astype(float).to_numpy()
        mv = m_14[mcol].astype(float).to_numpy()
        func_split_rows.append({
            "regime": rname,
            "cutoff": float(thr),
            "hoang_all12": int(np.sum(hv >= thr)),
            "hoang_in_bm5": int(np.sum((hv >= thr) & h_in_bm.to_numpy())),
            "hoang_out_bm7": int(np.sum((hv >= thr) & (~h_in_bm.to_numpy()))),
            "hoang_strict_disjoint4": int(np.sum((hv >= thr) & h_disj.to_numpy())),
            "hoang_strict_disjoint3_excl_Y970C": int(np.sum((hv >= thr) & h_disj.to_numpy() & (hoang_12["hgvs_p"].astype(str).to_numpy() != "p.Tyr970Cys"))),
            "marzo_all14": int(np.sum(mv >= thr)),
            "marzo_in_bm9": int(np.sum((mv >= thr) & m14_in_bm.to_numpy())),
            "marzo_out_bm5": int(np.sum((mv >= thr) & m14_out_bm.to_numpy())),
            "marzo_strict_disjoint4": int(np.sum((mv >= thr) & m14_disj)),
        })

    # Same-codon phenotype discordance catalog from Table_S10B (plus Motor+Stalk NM cleanliness audit)
    s10b_clean = s10b.copy()
    s10b_clean["is_mcd"] = s10b_clean["y_mcd"].astype(int) == 1
    same_codon_list = []
    for aa, grp in s10b_clean.groupby("aa_pos"):
        phenos = sorted(set(grp["curated_phenotype_v2_1"].astype(str)))
        has_mcd = bool(grp["is_mcd"].any())
        has_nm = bool((~grp["is_mcd"]).any())
        if len(grp) >= 2 and has_mcd and has_nm:
            same_codon_list.append({
                "aa_pos": int(aa),
                "domain": str(grp["fine_domain"].iloc[0]),
                "variants": [
                    {
                        "hgvs_p": str(r["hgvs_p"]),
                        "phenotype": str(r["curated_phenotype_v2_1"]),
                        "clinvar_clinsig": str(r["clinvar_clinsig"]),
                        "clinvar_stars": int(r["clinvar_stars"]) if pd.notna(r["clinvar_stars"]) else 0,
                        "source_class": str(r["phenotype_source_class"]),
                    }
                    for _, r in grp.iterrows()
                ],
            })
    # Audit the 4 NM variants in Motor+Stalk/MTBD inside Table_S10B
    motor_nm = s10b_clean[
        (s10b_clean["aa_pos"] >= 1875) & (s10b_clean["aa_pos"] <= 4230) & (~s10b_clean["is_mcd"])
    ]
    motor_nm_audit = [
        {
            "hgvs_p": str(r["hgvs_p"]),
            "aa_pos": int(r["aa_pos"]),
            "domain": str(r["fine_domain"]),
            "clinvar_clinsig": str(r["clinvar_clinsig"]),
            "clinvar_stars": int(r["clinvar_stars"]) if pd.notna(r["clinvar_stars"]) else 0,
            "source_class": str(r["phenotype_source_class"]),
            "evidence_excerpt": str(r["verbatim_phenotype_evidence"])[:220],
        }
        for _, r in motor_nm.iterrows()
    ]

    # Exact Fisher OR + Woolf-Haldane 95% CI on clean AC=0 (n=125) and ClinVar >=1* (n=78) strata
    # Plus sensitivity removing dubious Motor-NM VUS (p.Tyr2641Cys, p.Ser3360Gly)
    def or_with_ci(a: int, b: int, c: int, d: int) -> dict:
        odds_r, p_f = stats.fisher_exact([[a, b], [c, d]])
        # Exact uncorrected Woolf 95% CI when all cells > 0 (Haldane +0.5 only if a cell is 0)
        if min(a, b, c, d) > 0:
            aa, bb, cc, dd = float(a), float(b), float(c), float(d)
        else:
            aa, bb, cc, dd = a + 0.5, b + 0.5, c + 0.5, d + 0.5
        or_w = (aa * dd) / (bb * cc)
        se = math.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
        return {
            "table_2x2": [[int(a), int(b)], [int(c), int(d)]],
            "or_exact": float(odds_r) if math.isfinite(odds_r) else None,
            "or_ci95_woolf": [float(math.exp(math.log(or_w) - 1.959964 * se)), float(math.exp(math.log(or_w) + 1.959964 * se))],
            "fisher_p": float(p_f),
        }

    # Count exact 2x2 on S10B (n=119: 73 MCD vs 46 NM) under AC=0 and ClinVar >=1* and excluding dubious Motor NM VUS
    s10b_m = s10b_clean.merge(
        master[["eval_id", "gnomad_ac", "gnomad_hom", "gnomad_pass_hom", "major_region", "ext_alphamissense", "label_clinvar_1star"]],
        on="eval_id", how="left", suffixes=("", "_m"),
    )
    assert len(s10b_m) == 119, f"Expected exact 119 S10B rows after eval_id merge, got {len(s10b_m)}"
    s10b_m["is_ms"] = s10b_m["major_region"].astype(str).isin(["Motor_AAA", "Motor_AAA_Ring", "Stalk_MTBD"])
    s10b_m["is_td"] = s10b_m["major_region"].astype(str).isin(["Tail", "Dimerization"])
    s10b_m["is_ac0"] = s10b_m["gnomad_ac"].fillna(0) == 0
    s10b_m["is_1star_plp"] = s10b_m["label_clinvar_1star"].fillna(-1) == 1
    dom_or_audits = {}
    for lbl, sub in [
        ("S10B_MCD_vs_NM_all119", s10b_m),
        ("S10B_MCD_vs_NM_literature_only_excl_registry", s10b_m[~s10b_m["phenotype_source_class"].astype(str).str.startswith("ClinVar")]),
        ("S10B_MCD_vs_NM_published_literature_table_only_n96", s10b_m[s10b_m["phenotype_source_class"].astype(str) == "Published_Literature_Table"]),
        ("S10B_MCD_vs_NM_AC0", s10b_m[s10b_m["is_ac0"]]),
        ("S10B_MCD_vs_NM_ClinVar1starPLP", s10b_m[s10b_m["is_1star_plp"]]),
        ("S10B_MCD_vs_NM_AC0_excl_2_dubious_Motor_NM_VUS", s10b_m[s10b_m["is_ac0"] & (~s10b_m["hgvs_p"].isin(["p.Tyr2641Cys", "p.Ser3360Gly"]))]),
    ]:
        a = int(np.sum(sub["is_ms"] & sub["is_mcd"]))
        b = int(np.sum(sub["is_ms"] & (~sub["is_mcd"])))
        c = int(np.sum(sub["is_td"] & sub["is_mcd"]))
        d = int(np.sum(sub["is_td"] & (~sub["is_mcd"])))
        dom_or_audits[lbl] = {
            "n_total": int(len(sub)),
            "n_in_ms_or_td": int(a + b + c + d),
            "n_omitted_linker_cterm": int(len(sub) - (a + b + c + d)),
            **or_with_ci(a, b, c, d),
        }

    # =========================================================================
    # ANALYSIS 5: Strictly MANE Select (ENST00000360184 / NM_001376.5)
    #             gnomAD v4.1 PASS HC-LOFTEE (n=112) vs 15 ClinVar P/LP PTVs
    # =========================================================================
    print("[5/6] Running MANE Select (ENST00000360184) gnomAD v4.1 HC-LOFTEE vs 15 ClinVar P/LP PTV audit...", flush=True)
    ex_df = s1_exons.copy()
    ex77_end = int(ex_df.loc[ex_df["exon_number"] == 77, "genomic_end_grch38"].iloc[0])

    def map_pos_to_exon(gpos: int):
        hit = ex_df[(ex_df["genomic_start_grch38"] <= gpos) & (ex_df["genomic_end_grch38"] >= gpos)]
        if len(hit) > 0:
            r = hit.iloc[0]
            frac = (gpos - r["genomic_start_grch38"]) / max(1, r["genomic_end_grch38"] - r["genomic_start_grch38"])
            aa_est = int(round(r["aa_start"] + frac * (r["aa_end"] - r["aa_start"])))
            return int(r["exon_number"]), bool(r["is_internal_frame_preserving_3n"]), aa_est
        d_s = np.abs(ex_df["genomic_start_grch38"] - gpos)
        d_e = np.abs(ex_df["genomic_end_grch38"] - gpos)
        dists = np.minimum(d_s, d_e)
        idx = int(np.argmin(dists))
        r = ex_df.iloc[idx]
        aa_est = int(r["aa_start"] if d_s.iloc[idx] <= d_e.iloc[idx] else r["aa_end"])
        return int(r["exon_number"]), bool(r["is_internal_frame_preserving_3n"]), aa_est

    def aa_to_domain(aa: int | None) -> str:
        # Unified 5-domain taxonomy across ClinVar and gnomAD
        if aa is None:
            return "Unknown"
        if aa <= 1373:
            return "Tail_Dim"
        if aa <= 1867:
            return "Linker"
        if aa <= 3168:
            return "Motor_AAA"
        if aa <= 3551:
            return "Stalk_MTBD"
        if aa <= 4221:
            return "Motor_AAA"
        return "C_Terminal"

    if args.offline_snapshots or args.reuse_gnomad_snapshot:
        src_mane = gnomad_mane_csv if gnomad_mane_csv.exists() else _resolve_in(IN_DIR, "gnomad_r4_mane_enst00000360184_pass_hc_loftee_variants.csv")
        g_pass_df = pd.read_csv(src_mane)
        g_pass_df["lof_flags"] = g_pass_df["lof_flags"].fillna("none").astype(str).replace({"": "none", "nan": "none"})
        if src_mane != gnomad_mane_csv:
            g_pass_df.to_csv(gnomad_mane_csv, index=False)
        raw_hc_total = int(gnomad_snap["r4_mane_raw_hc_count"])
        n_filtered_out = raw_hc_total - len(g_pass_df)
    else:
        gnomad_hc_pass = []
        gnomad_hc_filtered = []
        for v in gnomad_snap["r4_mane_variants"]:
            if v.get("lof") != "HC":
                continue
            ex = v.get("exome") or {}
            ge = v.get("genome") or {}
            ex_pass = (ex.get("ac") or 0) > 0 and len(ex.get("filters") or []) == 0
            ge_pass = (ge.get("ac") or 0) > 0 and len(ge.get("filters") or []) == 0
            tot_ac = (ex.get("ac") or 0 if ex_pass else 0) + (ge.get("ac") or 0 if ge_pass else 0)
            tot_hom = (ex.get("homozygote_count") or 0 if ex_pass else 0) + (ge.get("homozygote_count") or 0 if ge_pass else 0)
            gpos = int(v["pos"])
            ex_num, is_3n, aa_est = map_pos_to_exon(gpos)
            hp = str(v.get("hgvsp") or "")
            m_aa = re.search(r"(\d+)", hp)
            aa_approx = int(m_aa.group(1)) if m_aa else max(1, min(4646, aa_est))
            nmd_esc = bool(ex_num == 78 or (ex_num == 77 and gpos >= ex77_end - 54))
            lf = str(v.get("lof_flags") or "").strip()
            rec = {
                "variant_id": v["variant_id"],
                "pos": gpos,
                "ref": v["ref"],
                "alt": v["alt"],
                "transcript_id": "ENST00000360184",
                "hgvsc": str(v.get("hgvsc") or ""),
                "hgvsp": hp,
                "consequence": str(v.get("consequence") or ""),
                "exon": ex_num,
                "exon_is_3n_inframe": is_3n,
                "nmd_escape_zone": nmd_esc,
                "aa_approx": aa_approx,
                "domain": aa_to_domain(aa_approx),
                "ac": int(tot_ac),
                "hom": int(tot_hom),
                "lof_flags": lf if lf else "none",
            }
            if ex_pass or ge_pass:
                gnomad_hc_pass.append(rec)
            else:
                gnomad_hc_filtered.append(rec)
        g_pass_df = pd.DataFrame(gnomad_hc_pass).sort_values("pos").reset_index(drop=True)
        g_pass_df.to_csv(gnomad_mane_csv, index=False)
        raw_hc_total = len(gnomad_hc_pass) + len(gnomad_hc_filtered)
        n_filtered_out = len(gnomad_hc_filtered)

    # Verify MANE Select coordinate and consequence consistency against the Master table.
    m_vid_idx = master.set_index(master.apply(lambda r: f"14-{int(r['pos'])}-{r['ref']}-{r['alt']}", axis=1))
    mane_snv_checked = 0
    mane_snv_mismatches = []
    for _, r in g_pass_df.iterrows():
        vid = str(r["variant_id"])
        parts = vid.split("-")
        if len(parts) == 4 and len(parts[2]) == 1 and len(parts[3]) == 1 and vid in m_vid_idx.index:
            mane_snv_checked += 1
            mr = m_vid_idx.loc[vid]
            if isinstance(mr, pd.DataFrame):
                mr = mr.iloc[0]
            m_ex = int(mr["mapped_exon"]) if pd.notna(mr["mapped_exon"]) else -1
            m_hp = str(mr.get("hgvs_p", ""))
            m_hc = str(mr.get("hgvs_c", ""))
            cons = str(r["consequence"])
            if m_ex != int(r["exon"]) or (cons == "stop_gained" and "Ter" not in m_hp and "*" not in m_hp) or ("splice" in cons and "+" not in m_hc and "-" not in m_hc):
                mane_snv_mismatches.append((vid, cons, int(r["exon"]), m_ex, m_hc, m_hp))
    assert len(mane_snv_mismatches) == 0, f"MANE transcript mismatch in gnomAD HC-LOFTEE: {mane_snv_mismatches}"

    # Map 15 ClinVar P/LP PTVs from Table_S18A + Master
    s18a_m = s18a.merge(
        master[["eval_id", "pos", "ref", "alt", "mapped_exon", "exon_internal_3n", "aa_pos", "fine_domain", "major_region"]],
        on="eval_id", how="left",
    )
    s18a_m["variant_id"] = s18a_m.apply(lambda r: f"14-{int(r['pos'])}-{r['ref']}-{r['alt']}", axis=1)
    shared_lof_vids = sorted(set(s18a_m["variant_id"]) & set(g_pass_df["variant_id"]))

    clinvar_ptv_exons = s18a_m["mapped_exon"].dropna().astype(int).to_numpy()
    clinvar_ptv_aa = s18a_m["aa_pos"].dropna().astype(float).to_numpy()
    clinvar_ptv_3n = s18a_m["exon_internal_3n"].fillna(False).astype(bool).to_numpy()
    clinvar_ptv_nmd_esc = s18a_m["nmd_escape_zone"].astype(str).str.lower().isin(["true", "1", "yes"]).to_numpy()

    g_pass_no_lof_flags = g_pass_df[g_pass_df["lof_flags"].astype(str) == "none"]
    g_pos_ex = g_pass_df["exon"].astype(float).to_numpy()
    g_aa = g_pass_df["aa_approx"].astype(float).to_numpy()
    u_ex, p_ex = stats.mannwhitneyu(g_pos_ex, clinvar_ptv_exons, alternative="two-sided")
    u_aa, p_aa = stats.mannwhitneyu(g_aa, clinvar_ptv_aa, alternative="two-sided")

    # Clean deterministic VEP/LOFTEE edge-case classification across all 112 MANE HC-LOFTEE variants
    def classify_mane_vep(row) -> str:
        hc = str(row["hgvsc"])
        hp = str(row["hgvsp"])
        cons = str(row["consequence"])
        lf = str(row["lof_flags"])
        if "NO_EXON_NUMBER" in lf:
            return "Intronic_duplication_NO_EXON_NUMBER"
        if "NON_CAN_SPLICE" in lf:
            return "Non_canonical_splice_NON_CAN_SPLICE"
        if "p.Ter" in hp or int(row["aa_approx"]) > 4646:
            return "Terminal_stop_loss_extension"
        if "splice" in cons:
            if re.search(r"[+-][12](?:[ACGT]>|_|del|dup|ins)", hc) and not re.search(r"[+-][3-9]\d*", hc.split("_")[0]):
                return "Canonical_splice_pm12"
            return "Intronic_flanking_indel_outside_pm2"
        if re.search(r"[+-]\d+", hc):
            return "Exon_intron_boundary_duplication"
        return "Coding_truncation_clean"

    g_pass_df["curated_vep_class"] = g_pass_df.apply(classify_mane_vep, axis=1)
    g_pass_df.to_csv(gnomad_mane_csv, index=False)

    # 3n in-frame exon symmetry Fisher tests: full MANE, raw coding, clean coding PTVs (n=82), and shared-allele disjoint.
    g_3n = int(g_pass_df["exon_is_3n_inframe"].sum())
    g_non3n = int(len(g_pass_df) - g_3n)
    c_3n = int(np.sum(clinvar_ptv_3n))
    c_non3n = int(len(clinvar_ptv_3n) - c_3n)
    or_3n, p_3n = stats.fisher_exact([[g_3n, g_non3n], [c_3n, c_non3n]])

    g_cod = g_pass_df[~g_pass_df["consequence"].astype(str).str.contains("splice")]
    gc_3n = int(g_cod["exon_is_3n_inframe"].sum())
    _, p_3n_coding = stats.fisher_exact([[gc_3n, len(g_cod) - gc_3n], [c_3n, c_non3n]])

    g_cod_clean = g_pass_df[g_pass_df["curated_vep_class"] == "Coding_truncation_clean"]
    gcc_3n = int(g_cod_clean["exon_is_3n_inframe"].sum())
    _, p_3n_coding_clean = stats.fisher_exact([[gcc_3n, len(g_cod_clean) - gcc_3n], [c_3n, c_non3n]])

    g_disj = g_pass_df[~g_pass_df["variant_id"].isin(shared_lof_vids)]
    c_disj = s18a_m[~s18a_m["variant_id"].isin(shared_lof_vids)]
    gd_3n = int(g_disj["exon_is_3n_inframe"].sum())
    cd_3n = int(c_disj["exon_internal_3n"].fillna(False).astype(bool).sum())
    _, p_3n_disjoint = stats.fisher_exact([[gd_3n, len(g_disj) - gd_3n], [cd_3n, len(c_disj) - cd_3n]])

    g_cod_disj = g_cod[~g_cod["variant_id"].isin(shared_lof_vids)]
    gcd_3n = int(g_cod_disj["exon_is_3n_inframe"].sum())
    _, p_3n_coding_disjoint = stats.fisher_exact([[gcd_3n, len(g_cod_disj) - gcd_3n], [cd_3n, len(c_disj) - cd_3n]])

    g_cod_clean_disj = g_cod_clean[~g_cod_clean["variant_id"].isin(shared_lof_vids)]
    gccd_3n = int(g_cod_clean_disj["exon_is_3n_inframe"].sum())
    _, p_3n_coding_clean_disjoint = stats.fisher_exact([[gccd_3n, len(g_cod_clean_disj) - gccd_3n], [cd_3n, len(c_disj) - cd_3n]])

    vep_class_counts = g_pass_df["curated_vep_class"].value_counts().to_dict()
    vep_class_ac = g_pass_df.groupby("curated_vep_class")["ac"].sum().astype(int).to_dict()
    edge_mask = ~g_pass_df["curated_vep_class"].isin(["Coding_truncation_clean", "Canonical_splice_pm12"])

    g_splice = int(g_pass_df["consequence"].astype(str).str.contains("splice").sum())
    g_motor = int(g_pass_df["domain"].isin(["Motor_AAA", "Stalk_MTBD"]).sum())
    c_motor = int(s18a_m["major_region"].astype(str).isin(["Motor_AAA", "Motor_AAA_Ring", "Stalk_MTBD"]).sum())
    or_mot_ptv, p_mot_ptv = stats.fisher_exact([[g_motor, len(g_pass_df) - g_motor], [c_motor, len(s18a_m) - c_motor]])

    lof_audit = {
        "mane_transcript_id": "ENST00000360184",
        "mane_refseq_id": "NM_001376.5",
        "clingen_hi_score": 0,
        "non_mane_gene_level_excluded_note": "11 additional gene-level HC-LOFTEE calls restricted to alternate non-MANE transcripts (ENST00000679720, ENST00000680137, ENST00000644881) excluded",
        "mane_snvs_cross_verified_vs_master": mane_snv_checked,
        "mane_snv_mismatches": 0,
        "shared_alleles_across_cohorts": shared_lof_vids,
        "gnomad_r4_official_constraint": gnomad_snap["r4_constraint"],
        "gnomad_r4_all_hc_loftee_raw": raw_hc_total,
        "gnomad_r4_pass_hc_loftee": int(len(g_pass_df)),
        "gnomad_r4_filtered_out_hc_loftee": int(n_filtered_out),
        "gnomad_r4_pass_hc_no_lof_flags": int(len(g_pass_no_lof_flags)),
        "gnomad_r4_pass_hc_total_ac": int(g_pass_df["ac"].sum()),
        "gnomad_r4_pass_hc_singleton_ac1": int((g_pass_df["ac"] == 1).sum()),
        "gnomad_r4_pass_hc_hom_count": int(g_pass_df["hom"].sum()),
        "gnomad_r4_pass_hc_with_lof_flags": int((g_pass_df["lof_flags"] != "none").sum()),
        "gnomad_r4_pass_hc_splice_canonical_raw_vep": g_splice,
        "gnomad_r4_pass_hc_coding_nonsense_fs_raw_vep": int(len(g_pass_df) - g_splice),
        "gnomad_r4_pass_hc_curated_vep_counts": vep_class_counts,
        "gnomad_r4_pass_hc_curated_vep_ac": vep_class_ac,
        "gnomad_r4_pass_hc_clean_coding_truncations": int(len(g_cod_clean)),
        "gnomad_r4_pass_hc_clean_canonical_splice_pm12": int(vep_class_counts.get("Canonical_splice_pm12", 0)),
        "gnomad_r4_pass_hc_vep_edge_cases": int(edge_mask.sum()),
        "gnomad_r4_pass_hc_vep_edge_cases_ac": int(g_pass_df.loc[edge_mask, "ac"].sum()),
        "gnomad_r4_pass_hc_consequence_counts": g_pass_df["consequence"].value_counts().to_dict(),
        "gnomad_r4_pass_hc_median_exon": float(np.median(g_pos_ex)),
        "clinvar_15_ptv_median_exon": float(np.median(clinvar_ptv_exons)),
        "exon_mannwhitney_p": float(p_ex),
        "gnomad_r4_pass_hc_median_aa": float(np.median(g_aa)),
        "clinvar_15_ptv_median_aa": float(np.median(clinvar_ptv_aa)),
        "aa_mannwhitney_p": float(p_aa),
        "gnomad_r4_pass_hc_3n_inframe_exons": g_3n,
        "gnomad_r4_clean_coding_3n_inframe_exons": gcc_3n,
        "clinvar_15_ptv_3n_inframe_exons": c_3n,
        "exon_3n_symmetry_fisher_or": float(or_3n),
        "exon_3n_symmetry_fisher_p": float(p_3n),
        "exon_3n_coding_only_fisher_p": float(p_3n_coding),
        "exon_3n_clean_coding_n82_fisher_p": float(p_3n_coding_clean),
        "exon_3n_disjoint_excl_shared_fisher_p": float(p_3n_disjoint),
        "exon_3n_coding_disjoint_fisher_p": float(p_3n_coding_disjoint),
        "exon_3n_clean_coding_disjoint_n81_fisher_p": float(p_3n_coding_clean_disjoint),
        "gnomad_r4_pass_hc_nmd_escape": int(g_pass_df["nmd_escape_zone"].sum()),
        "clinvar_15_ptv_nmd_escape": int(np.sum(clinvar_ptv_nmd_esc)),
        "gnomad_r4_pass_hc_motor_stalk": g_motor,
        "clinvar_15_ptv_motor_stalk": c_motor,
        "motor_stalk_fisher_or": float(or_mot_ptv),
        "motor_stalk_fisher_p": float(p_mot_ptv),
        "gnomad_pass_hc_domain_counts": g_pass_df["domain"].value_counts().to_dict(),
    }
    print(
        f"  MANE LoF audit: gnomAD r4 ENST00000360184 PASS HC-LOFTEE={len(g_pass_df)} (82 clean coding, 20 clean +/-1/2 splice, 10 edge cases [{int(g_pass_df.loc[edge_mask, 'ac'].sum())}/166 AC]; "
        f"0 MANE mismatches on {mane_snv_checked} SNVs, 0 hom; 3n p={p_3n:.3f} / clean-coding p={p_3n_coding_clean:.4f} / clean-disjoint p={p_3n_coding_clean_disjoint:.4f})",
        flush=True,
    )

    # Exact intronic benchmark SNV composition & performance at >=0.20 (7 P / 896 B, n=903; 4 canonical + 3 non-canonical; p. 11)
    intr_snv_all = master[
        (master["is_coding_missense"] == False)
        & (master["label_clinvar_1star"].isin([0, 1]))
        & (master["ref"].astype(str).str.len() == 1)
        & (master["alt"].astype(str).str.len() == 1)
        & (master["consequence_v33"].astype(str) == "intronic")
        & (master["spliceai_max_1d"].notna())
    ].copy()
    intr_snv_p = intr_snv_all[intr_snv_all["label_clinvar_1star"] == 1].copy()
    intr_y = intr_snv_all["label_clinvar_1star"].astype(int).to_numpy()
    intr_s = intr_snv_all["spliceai_max_1d"].astype(float).to_numpy()
    intr_p_ge020 = int(np.sum((intr_y == 1) & (intr_s >= 0.20)))
    intr_b_ge020 = int(np.sum((intr_y == 0) & (intr_s >= 0.20)))
    is_canon_12 = intr_snv_p["hgvs_c"].astype(str).str.contains(r"[+-][12][ACGT]>", regex=True, na=False)
    intronic_benchmark_audit = {
        "n_intronic_pathogenic_snvs": int(len(intr_snv_p)),
        "n_intronic_benign_snvs_atlas_benchmark": int(np.sum(intr_y == 0)),
        "n_intronic_total_atlas_benchmark": int(len(intr_snv_all)),
        "n_canonical_pm12": int(is_canon_12.sum()),
        "n_noncanonical_flanking": int((~is_canon_12).sum()),
        "at_0p20_p_detected": intr_p_ge020,
        "at_0p20_b_flagged": intr_b_ge020,
        "at_0p20_sens_clopper_pearson_ci95_pct": [round(100.0 * v, 1) for v in clopper_pearson_ci95(intr_p_ge020, int(len(intr_snv_p)))],
        "auroc_frozen_intronic_benchmark": round(float(roc_auc_score(intr_y, intr_s)), 5),
        "ap_frozen_intronic_benchmark": round(float(average_precision_score(intr_y, intr_s)), 5),
        "spliceai_4889_decomposition": {
            "total_alerts_ge_0p20": 4889,
            "highlighted_three_classes": 3424,
            "canonical_pm12": 918,
            "deep_intronic_gt20bp": 1335,
            "internal_exonic_gt3bp": 1171,
            "remaining_other_classes": 1465,
            "remaining_intronic_flanking_3_to_20bp": 972,
            "remaining_coding_le3bp_and_stop_sites": 365,
            "remaining_utr_5_and_3": 128,
        },
        "canonical_variants": [
            {"hgvs_c": str(r["hgvs_c"]), "spliceai_max_1d": round(float(r["spliceai_max_1d"]), 4)}
            for _, r in intr_snv_p[is_canon_12].iterrows()
        ],
        "flanking_variants": [
            {"hgvs_c": str(r["hgvs_c"]), "spliceai_max_1d": round(float(r["spliceai_max_1d"]), 4)}
            for _, r in intr_snv_p[~is_canon_12].iterrows()
        ],
    }
    assert intronic_benchmark_audit["n_canonical_pm12"] == 4 and intronic_benchmark_audit["n_noncanonical_flanking"] == 3
    lof_audit["c13938_13941del_hgvs_reconciliation"] = {
        "variant_id": "14-102050558-GAGTA-G",
        "transcript": "NM_001376.5 / ENST00000360184",
        "vep_gnomad_annotation": "p.Ter4647LeufsTer3",
        "frozen_master_annotation": "p.(Ter4647LeuextTer2)",
        "reconciled_hgvs_protein": "p.(Ter4647LeuextTer3)",
        "grch38_coding_verification": "WT GAG TAA ACT TTT CTA G (Glu4646-Ter4647) -> del AGTA yields GAA CTT TTC TAG (Glu4646=-Leu4647-Phe4648-Ter4649: adds 2 C-terminal residues before stop at +3).",
    }

    # Transparent pure-NM brain-MRI provenance breakdown in Table_S10B (n=46)
    pure_nm_rows = s10b_clean[s10b_clean["curated_phenotype_v2_1"].astype(str) == "Pure_Neuromuscular_SMALED1_CMT2O"]
    n_pure_nm_normal_mri = int(pure_nm_rows["brain_mri_status"].astype(str).str.contains(r"\bNormal\b", case=False, regex=True).sum())
    n_pure_nm_secondary_unabstracted = int((pure_nm_rows["brain_mri_status"].astype(str) == "Not_individually_abstracted_secondary_source").sum())
    n_pure_nm_clinvar_no_mri = int((pure_nm_rows["phenotype_source_class"].astype(str) == "ClinVar_SameSCV_Affected_Status_Yes").sum())
    n_pure_nm_primary_abstracted = int(len(pure_nm_rows) - n_pure_nm_secondary_unabstracted - n_pure_nm_clinvar_no_mri)
    assert len(pure_nm_rows) == 46 and n_pure_nm_normal_mri == 0 and n_pure_nm_secondary_unabstracted == 38 and n_pure_nm_clinvar_no_mri == 3 and n_pure_nm_primary_abstracted == 5

    # =========================================================================
    # ANALYSIS 6: Table 1 High-Specificity (>=95.4% & >=99.0%) with 95% PPV CIs
    #             + +/-15 AA Cluster-Disjoint AlphaMissense+LOCO Sensitivity
    #             + Local OOF Interval LR+ Audit
    # =========================================================================
    print("[6/6] Computing Table 1 >=95.4% & >=99.0% specificity PPV CIs & +/-15 AA LOCO audit...", flush=True)
    # Build 5-fold OOF AlphaMissense + LOCO (two-feature complementarity)
    # under standard 86-cluster (+/-5 AA) and +/-15 AA single-linkage clusters.
    aa_bm = bm["aa_pos"].astype(int).to_numpy()
    am_loco_X = np.column_stack([
        bm["ext_alphamissense"].astype(float).to_numpy(),
        bm["s2_1_loco_oe_depletion"].astype(float).to_numpy(),
    ])

    def run_grouped_oof(X: np.ndarray, y: np.ndarray, folds: np.ndarray) -> np.ndarray:
        oof = np.zeros(len(y), dtype=float)
        for f in np.unique(folds):
            tr = folds != f
            te = folds == f
            sc = StandardScaler()
            Xtr = sc.fit_transform(X[tr])
            Xte = sc.transform(X[te])
            clf = LogisticRegression(C=0.5, max_iter=1000)
            clf.fit(Xtr, y[tr])
            oof[te] = clf.predict_proba(Xte)[:, 1]
        return oof

    # Standard 5-fold CV from Master
    folds_std = bm["cv_fold_5"].astype(int).to_numpy()
    oof_am_loco_std = run_grouped_oof(am_loco_X, y_bm, folds_std)

    # Strictly coarser union-find clusters: Union(spatial_component_id_86, |dAA| <= radius)
    # Guarantees every pair in the same 86-cluster OR within +/-radius AA stays in the SAME fold.
    def make_strict_union_folds(radius_aa: int) -> tuple[int, np.ndarray]:
        parent = list(range(len(aa_bm)))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        by_sp: dict[str, int] = {}
        for i, sp in enumerate(cl_bm):
            sp_s = str(sp)
            if sp_s in by_sp:
                union(i, by_sp[sp_s])
            else:
                by_sp[sp_s] = i
        order_aa = np.argsort(aa_bm)
        for i in range(1, len(order_aa)):
            a, b = int(order_aa[i - 1]), int(order_aa[i])
            if aa_bm[b] - aa_bm[a] <= radius_aa:
                union(a, b)
        roots = [find(i) for i in range(len(aa_bm))]
        uniq_roots = sorted(set(roots))
        rmap = {r: idx for idx, r in enumerate(uniq_roots)}
        comp = np.array([rmap[r] for r in roots], dtype=int)
        n_comp = len(uniq_roots)
        c_stats = []
        for c in range(n_comp):
            idx = np.where(comp == c)[0]
            c_stats.append((c, int(np.sum(y_bm[idx] == 1)), int(np.sum(y_bm[idx] == 0))))
        c_stats.sort(key=lambda t: (t[1] + t[2], t[1]), reverse=True)
        fold_p = [0] * 5
        fold_b = [0] * 5
        c_to_fold = {}
        for c, np_c, nb_c in c_stats:
            best_f = min(range(5), key=lambda f: (fold_p[f] + np_c) ** 2 + (fold_b[f] + nb_c) ** 2)
            c_to_fold[c] = best_f
            fold_p[best_f] += np_c
            fold_b[best_f] += nb_c
        return n_comp, np.array([c_to_fold[c] for c in comp], dtype=int)

    n_comp_15, folds_15 = make_strict_union_folds(15)
    n_comp_30, folds_30 = make_strict_union_folds(30)
    oof_am_loco_15aa = run_grouped_oof(am_loco_X, y_bm, folds_15)
    oof_am_loco_30aa = run_grouped_oof(am_loco_X, y_bm, folds_30)

    # Exact 86-component bridging reconstruction across all 2,884 labeled alleles.
    def count_seq_only_components(radius_aa: int) -> int:
        order = np.argsort(aa_bm)
        n_c = 1
        for i in range(1, len(order)):
            if aa_bm[order[i]] - aa_bm[order[i - 1]] > radius_aa:
                n_c += 1
        return n_c

    def reconstruct_labeled_components(df_lab: pd.DataFrame, allowed_aa_conseq: set[str] | None) -> np.ndarray:
        n_l = len(df_lab)
        par = list(range(n_l))

        def _find(x: int) -> int:
            while par[x] != x:
                par[x] = par[par[x]]
                x = par[x]
            return x

        def _union(a: int, b: int) -> None:
            ra, rb = _find(a), _find(b)
            if ra != rb:
                par[ra] = rb

        gpos = df_lab["pos"].astype(int).to_numpy()
        ord_g = np.argsort(gpos)
        for k in range(1, n_l):
            a, b = int(ord_g[k - 1]), int(ord_g[k])
            if gpos[b] - gpos[a] <= 25:
                _union(a, b)
        aa_l = df_lab["aa_pos"].to_numpy()
        c_l = df_lab["consequence_v33"].astype(str).to_numpy()
        if allowed_aa_conseq is None:
            m_aa = np.where(pd.notna(aa_l))[0]
        else:
            m_aa = np.where(pd.notna(aa_l) & np.isin(c_l, list(allowed_aa_conseq)))[0]
        ord_a = m_aa[np.argsort(aa_l[m_aa].astype(float))]
        for k in range(1, len(ord_a)):
            a, b = int(ord_a[k - 1]), int(ord_a[k])
            if abs(float(aa_l[b]) - float(aa_l[a])) <= 5:
                _union(a, b)
        return np.array([_find(i) for i in range(n_l)], dtype=int)

    lab_all = master[
        master["label_clinvar_1star"].isin([0, 1]) | master["label_extended_clinical"].isin([0, 1])
    ].copy().reset_index(drop=True)
    assert len(lab_all) == 3011, f"Expected 3,011 labeled alleles in master, got {len(lab_all)}"
    bm_in_lab = (
        (lab_all["is_coding_missense"] == True)
        & (lab_all["label_clinvar_1star"].isin([0, 1]))
        & (lab_all["ext_alphamissense"].notna())
    ).to_numpy()
    assert int(bm_in_lab.sum()) == 368

    rec_exact = reconstruct_labeled_components(lab_all, {"missense_snv", "missense_mnv", "stop_gained"})
    rec_miss_only = reconstruct_labeled_components(lab_all, {"missense_snv", "missense_mnv"})
    rec_all_aa = reconstruct_labeled_components(lab_all, None)

    ari_2884_exact = float(adjusted_rand_score(lab_all["spatial_component_id"].astype(str), rec_exact))
    ari_360_exact = float(adjusted_rand_score(lab_all.loc[bm_in_lab, "spatial_component_id"].astype(str), rec_exact[bm_in_lab]))
    ari_360_miss_only = float(adjusted_rand_score(lab_all.loc[bm_in_lab, "spatial_component_id"].astype(str), rec_miss_only[bm_in_lab]))
    ari_360_all_aa = float(adjusted_rand_score(lab_all.loc[bm_in_lab, "spatial_component_id"].astype(str), rec_all_aa[bm_in_lab]))
    n_total_comp_exact = int(len(np.unique(rec_exact)))
    n_bm360_comp_exact = int(len(np.unique(rec_exact[bm_in_lab])))
    assert n_total_comp_exact == 241 and n_bm360_comp_exact == 89
    assert abs(ari_2884_exact - 1.0) < 1e-12 and abs(ari_360_exact - 1.0) < 1e-12

    r_i2490 = lab_all[lab_all["hgvs_p"] == "p.Ile2490Val"].iloc[0]
    r_r2492 = lab_all[lab_all["hgvs_p"] == "p.Arg2492Ter"].iloc[0]
    bridge_bp = int(r_r2492["pos"]) - int(r_i2490["pos"])
    assert bridge_bp == 268 and str(r_i2490["spatial_component_id"]) == str(r_r2492["spatial_component_id"])

    direct_5aa_splits = 0
    for i in range(len(aa_bm)):
        for j in range(i + 1, len(aa_bm)):
            if abs(int(aa_bm[i]) - int(aa_bm[j])) <= 5 and folds_std[i] != folds_std[j]:
                direct_5aa_splits += 1
    assert direct_5aa_splits == 0
    # Percolation span and fold distribution of the 86 benchmark components.
    comp_spans = []
    comp_sizes = []
    for cid_b, grp_b in bm.groupby("spatial_component_id"):
        aa_g = grp_b["aa_pos"].astype(int).to_numpy()
        comp_sizes.append(int(len(grp_b)))
        comp_spans.append({
            "component_id": str(cid_b),
            "span_aa": int(aa_g.max() - aa_g.min()),
            "n_alleles": int(len(grp_b)),
            "aa_min": int(aa_g.min()),
            "aa_max": int(aa_g.max()),
            "n_p": int((grp_b["label_clinvar_1star"] == 1).sum()),
            "n_b": int((grp_b["label_clinvar_1star"] == 0).sum()),
        })
    comp_spans.sort(key=lambda d: (d["span_aa"], d["n_alleles"]), reverse=True)
    fold_benign_counts = {int(k): int(v) for k, v in bm[bm["label_clinvar_1star"] == 0]["cv_fold_5"].value_counts().sort_index().items()}
    fold_path_counts = {int(k): int(v) for k, v in bm[bm["label_clinvar_1star"] == 1]["cv_fold_5"].value_counts().sort_index().items()}

    component_provenance_audit = {
        "n_labeled_alleles_in_master": int(len(lab_all)),
        "frozen_total_components_on_2884": n_total_comp_exact,
        "frozen_bridged_components_on_360": n_bm360_comp_exact,
        "component_size_min_median_max_singletons": {
            "min": int(min(comp_sizes)),
            "median": float(np.median(comp_sizes)),
            "max": int(max(comp_sizes)),
            "n_singletons": int(sum(1 for s in comp_sizes if s == 1)),
        },
        "largest_percolation_spans_top2": comp_spans[:2],
        "fold_benign_counts": fold_benign_counts,
        "fold_pathogenic_counts": fold_path_counts,
        "formation_rule": (
            f"Single-linkage union-find across all {len(lab_all):,} labeled alleles in the harmonized master "
            f"(ClinVar >=1-star and extended clinical labels) joining pairs within <=25 bp genomic "
            f"distance across all consequence classes or within <=5 coding residues specifically across "
            f"missense and stop_gained alleles (reconstructing all {n_total_comp_exact} labeled components and all {n_bm360_comp_exact} "
            f"missense-benchmark components with Adjusted Rand Index 1.0000)."
        ),
        "exact_reconstruction_ari_2884": round(ari_2884_exact, 6),
        "exact_reconstruction_ari_360": round(ari_360_exact, 6),
        "contrast_all_annotated_aa_components_360": int(len(np.unique(rec_all_aa[bm_in_lab]))),
        "contrast_all_annotated_aa_ari_360": round(ari_360_all_aa, 4),
        "contrast_missense_only_aa_components_360": int(len(np.unique(rec_miss_only[bm_in_lab]))),
        "contrast_missense_only_aa_ari_360": round(ari_360_miss_only, 4),
        "concrete_stop_gained_bridge_example": {
            "stop_gained_variant": "p.Arg2492Ter",
            "missense_variant": "p.Ile2490Val",
            "component_id": str(r_r2492["spatial_component_id"]),
            "genomic_distance_bp": bridge_bp,
            "residue_distance_aa": int(r_r2492["aa_pos"]) - int(r_i2490["aa_pos"]),
        },
        "seq_only_5aa_on_360": count_seq_only_components(5),
        "seq_only_15aa_on_360": count_seq_only_components(15),
        "seq_only_30aa_on_360": count_seq_only_components(30),
        "union_15aa_with_frozen_86": n_comp_15,
        "union_30aa_with_frozen_86": n_comp_30,
        "direct_le5aa_splits_across_5folds": direct_5aa_splits,
    }

    # Exact Figure 1B rolling 25-observed-residue window span and Figure 3B / Table S8 domain miss numerators.
    miss_scored = master[(master["is_coding_missense"] == True) & (master["s2_1_loco_oe_depletion"].notna()) & (master["ext_alphamissense"].notna())]
    pos_u_fig1 = np.sort(miss_scored["aa_pos"].dropna().astype(int).unique())
    spans_fig1 = pos_u_fig1[24:] - pos_u_fig1[:-24] + 1
    fig1_window_audit = {
        "n_unique_scored_positions": int(len(pos_u_fig1)),
        "n_full_25pos_windows": int(len(spans_fig1)),
        "span_min_aa": int(np.min(spans_fig1)),
        "span_median_aa": float(np.median(spans_fig1)),
        "span_max_aa": int(np.max(spans_fig1)),
        "loco_vs_rmc_rho_360": 0.7764,
        "loco_vs_rmc_rho_4386": 0.7445,
    }

    # Exact domain-stratified pathogenic miss numerators matching Figure 3B and Table S16A order.
    dom_order_6 = ["Tail", "Dimerization", "Linker", "Motor_AAA", "Stalk_MTBD", "C_Terminal"]
    domain_miss_numerators = []
    for dlbl in dom_order_6:
        dm = bm[bm["major_region"].astype(str) == dlbl]
        dp = dm[dm["label_clinvar_1star"] == 1]
        db = dm[dm["label_clinvar_1star"] == 0]
        domain_miss_numerators.append({
            "domain": dlbl,
            "n_pathogenic": int(len(dp)),
            "n_benign": int(len(db)),
            "gw_revel_misses_lt_0p773": int((dp["ext_revel"] < 0.7730).sum()),
            "predictmd_revel_misses_lt_0p4899": int((dp["ext_revel"] < round(rev_pmd_mod, 4)).sum()),
            "gw_am_misses_lt_0p906": int((dp["ext_alphamissense"] < 0.9060).sum()),
            "predictmd_am_misses_lt_0p9289": int((dp["ext_alphamissense"] < round(am_pmd_mod, 4)).sum()),
            "gw_am_fp_ge_0p906": int((db["ext_alphamissense"] >= 0.9060).sum()),
            "predictmd_revel_fp_ge_0p490": int((db["ext_revel"] >= round(rev_pmd_mod, 4)).sum()),
            "predictmd_revel_fp_variants": sorted(db.loc[db["ext_revel"] >= round(rev_pmd_mod, 4), "hgvs_p"].astype(str).tolist()),
        })

    # Benchmark inclusion provenance (360 alleles / 359 unique substitutions; restored 361st
    # 1-star LP p.Tyr970Cys sensitivity; 8/9 homozygotes nested in 2,085 VUS/Conflicting + 3 VUS sharing benchmark hgvs_p)
    b361 = master[
        (master["is_coding_missense"] == True)
        & (master["label_clinvar_1star"].isin([0, 1]) | (master["hgvs_p"].astype(str) == "p.Tyr970Cys"))
    ].copy()
    y361 = b361["label_clinvar_1star"].fillna(1.0).astype(int).to_numpy()
    cl361 = b361["spatial_component_id"].astype(str).to_numpy()
    assert len(b361) == 368 and int(y361.sum()) == 145 and int((y361 == 0).sum()) == 223
    am361_platt = fit_matched_platt_cluster_boot(b361["ext_alphamissense"].astype(float).to_numpy(), y361, cl361, [PRIOR_GW], n_boot=1000, seed=RNG_SEED + 361)
    rv361_platt = fit_matched_platt_cluster_boot(b361["ext_revel"].astype(float).to_numpy(), y361, cl361, [PRIOR_GW], n_boot=1000, seed=RNG_SEED + 362)
    am361_skew = fit_matched_skewnorm_cluster_boot(b361["ext_alphamissense"].astype(float).to_numpy(), y361, cl361, [PRIOR_GW], n_boot=1000, seed=RNG_SEED + 363, use_logit=True)
    rv361_skew = fit_matched_skewnorm_cluster_boot(b361["ext_revel"].astype(float).to_numpy(), y361, cl361, [PRIOR_GW], n_boot=1000, seed=RNG_SEED + 364, use_logit=True)
    hom_in_vus_n = int(hom_9["eval_id"].isin(set(vus_2085["eval_id"])).sum())
    hom_outside_vus = sorted(hom_9.loc[~hom_9["eval_id"].isin(set(vus_2085["eval_id"])), "hgvs_p"].astype(str).tolist())
    vus_sharing_bm_hp = sorted(set(vus_2085["hgvs_p"].astype(str)) & bm_hp_set)
    benchmark_inclusion_and_n361_sensitivity = {
        "n_unique_missense_alleles": n_bm_total,
        "n_unique_amino_acid_substitutions": int(bm["hgvs_p"].nunique()),
        "duplicate_substitution_in_benchmark": {
            "hgvs_p": "p.Phe623Leu",
            "nucleotide_alleles": sorted(bm.loc[bm["hgvs_p"].astype(str) == "p.Phe623Leu", "hgvs_c"].astype(str).tolist()),
        },
        "v9_5_0_restoration_summary": {
            "n_total": n_bm_total, "n_p": n_p_bm, "n_b": n_b_bm, "n_components": n_comp_bm,
            "restored_1star_missense_controls": 8,
            "restored_plp": ["p.Gln967Arg", "p.Ile969Thr", "p.Tyr970Cys", "p.Gly3019Ser"],
            "restored_blb": ["p.Arg2977Gln", "p.Val3064Ile", "p.Ser3111Thr", "p.Arg3140Trp"],
            "provenance_note": "In v9.5.0, 250 genuine NM_001376.5 small variants misclassified into the multi-gene CNV archive in exons 11 and 46-48 were restored (51 multi-gene CNVs remain excluded), integrating p.Tyr970Cys and 7 other >=1-star missense controls directly into the primary n=368 (89-component) benchmark.",
        },
        "n361_sensitivity": {
            "n_total": n_bm_total, "n_p": n_p_bm, "n_b": n_b_bm,
            "am_auroc_360": round(float(roc_auc_score(y_bm, bm["ext_alphamissense"].astype(float))), 4),
            "am_auroc_361": round(float(roc_auc_score(y361, b361["ext_alphamissense"].astype(float))), 4),
            "revel_auroc_360": round(float(roc_auc_score(y_bm, bm["ext_revel"].astype(float))), 4),
            "revel_auroc_361": round(float(roc_auc_score(y361, b361["ext_revel"].astype(float))), 4),
            "am_platt_pp3_mod_361": round(float(am361_platt["by_prior"]["0.0441"]["cluster90_cutoffs"]["pp3_mod"]), 4),
            "am_platt_bp4_sup_361": round(float(am361_platt["by_prior"]["0.0441"]["cluster90_cutoffs"]["bp4_sup"]), 4),
            "am_logitskew_pp3_mod_361": round(float(am361_skew["by_prior"]["0.0441"]["cluster90_cutoffs"]["pp3_mod"]), 4),
            "revel_platt_pp3_mod_361": round(float(rv361_platt["by_prior"]["0.0441"]["cluster90_cutoffs"]["pp3_mod"]), 4),
            "revel_logitskew_pp3_mod_361": round(float(rv361_skew["by_prior"]["0.0441"]["cluster90_cutoffs"]["pp3_mod"]), 4),
            "hoang_disjoint_excl_pTyr970Cys_n": 3,
        },
        "unlabeled_homozygotes_nesting": {
            "total_unlabeled_homozygotes": 9,
            "nested_pass_homozygotes_in_2085_vus": hom_in_vus_n,
            "outside_2085_vus_non_pass": hom_outside_vus,
        },
        "vus_2085_sharing_benchmark_hgvs_p": vus_sharing_bm_hp,
    }

    # Internal 5-fold grouped OOF proper scoring rules (Brier score and log-loss).
    # comparing Matched Platt vs Matched Logit-SkewNorm vs Raw-SkewNorm inside the frozen 5-fold CV splits
    oof_proper_scoring_rules_5fold = {}
    for tname_ps, col_ps in [("AlphaMissense", "ext_alphamissense"), ("REVEL", "ext_revel")]:
        s_vec_ps = bm[col_ps].astype(float).to_numpy()
        res_ps = {}
        for fam_lbl, mode_ps in [("Matched_Platt", "platt"), ("Matched_Logit_SkewNorm", "logit_skew"), ("Raw_SkewNorm", "raw_skew")]:
            oof_p = np.zeros(len(y_bm), dtype=float)
            for f_id in np.unique(folds_std):
                tr_m = folds_std != f_id
                te_m = folds_std == f_id
                s_tr, y_tr = s_vec_ps[tr_m], y_bm[tr_m]
                s_te = s_vec_ps[te_m]
                prev_tr = float(np.mean(y_tr == 1))
                log_prior_odds = math.log(prev_tr / (1.0 - prev_tr))
                if mode_ps == "platt":
                    clf_ps = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
                    clf_ps.fit(s_tr.reshape(-1, 1), y_tr)
                    p_te = clf_ps.predict_proba(s_te.reshape(-1, 1))[:, 1]
                else:
                    # Strictly training-only 512-point grid for isotonic monotonization before test interpolation.
                    grid_tr = np.linspace(float(np.min(s_tr)), float(np.max(s_tr)), 512)
                    log_lr_tr = _skewnorm_log_lr_curve(s_tr, y_tr, grid_tr, use_logit=(mode_ps == "logit_skew"))
                    log_lr_te = np.interp(s_te, grid_tr, log_lr_tr)
                    logit_te = np.clip(log_lr_te + log_prior_odds, -25.0, 25.0)
                    p_te = 1.0 / (1.0 + np.exp(-logit_te))
                oof_p[te_m] = np.clip(p_te, 1e-6, 1.0 - 1e-6)
            cal_logit = np.log(oof_p / (1.0 - oof_p))
            cal_clf = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000).fit(cal_logit.reshape(-1, 1), y_bm)
            res_ps[fam_lbl] = {
                "oof_brier": round(float(brier_score_loss(y_bm, oof_p)), 4),
                "oof_log_loss": round(float(log_loss(y_bm, oof_p)), 4),
                "oof_cal_slope": round(float(cal_clf.coef_[0, 0]), 3),
                "oof_cal_intercept": round(float(cal_clf.intercept_[0]), 3),
            }
        oof_proper_scoring_rules_5fold[tname_ps] = res_ps

    # All 5 paired 10,000-resample cluster-bootstrap AUROC contrasts.
    def paired_cluster_auroc_contrast(
        name: str, mask: np.ndarray, s_a: np.ndarray, s_b: np.ndarray, n_boot: int = 10000, seed: int = RNG_SEED + 501
    ) -> dict:
        yy = y_bm[mask]
        aa = s_a[mask]
        bb = s_b[mask]
        cc = cl_bm[mask]
        uc = np.unique(cc)
        c_idx = {c: np.where(cc == c)[0] for c in uc}
        auc_a = float(roc_auc_score(yy, aa))
        auc_b = float(roc_auc_score(yy, bb))
        rng_p = np.random.default_rng(seed)
        diffs = []
        for _ in range(n_boot):
            draw = rng_p.choice(uc, size=len(uc), replace=True)
            idx = np.concatenate([c_idx[c] for c in draw])
            if len(np.unique(yy[idx])) < 2:
                continue
            diffs.append(float(roc_auc_score(yy[idx], aa[idx]) - roc_auc_score(yy[idx], bb[idx])))
        return {
            "comparison": name,
            "n_p": int(np.sum(yy == 1)),
            "n_b": int(np.sum(yy == 0)),
            "n_components": int(len(uc)),
            "n_boot_valid": int(len(diffs)),
            "auroc_a": auc_a,
            "auroc_b": auc_b,
            "diff_a_minus_b": float(auc_a - auc_b),
            "ci95_cluster_boot": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        }

    am_vec_bm = bm["ext_alphamissense"].astype(float).to_numpy()
    rv_vec_bm = bm["ext_revel"].astype(float).to_numpy()
    paired_auroc_contrasts_10k = [
        paired_cluster_auroc_contrast(f"AM vs REVEL, all {n_bm_total}", np.ones(len(bm), dtype=bool), am_vec_bm, rv_vec_bm, seed=RNG_SEED + 501),
        paired_cluster_auroc_contrast(f"AM vs REVEL, earlier-release-negative B ({n_p_bm} P / {n_b_absent_r23} B)", sub_absent_v23_mask, am_vec_bm, rv_vec_bm, seed=RNG_SEED + 502),
        paired_cluster_auroc_contrast(f"AM vs REVEL, AC=0 ({n_p_ac0} P / {n_b_ac0} B)", sub_ac0_mask, am_vec_bm, rv_vec_bm, seed=RNG_SEED + 503),
        paired_cluster_auroc_contrast(f"AM vs REVEL, >=2 stars ({int(np.sum(m_2s_early & (y_bm == 1)))} P / {int(np.sum(m_2s_early & (y_bm == 0)))} B)", m_2s_early, am_vec_bm, rv_vec_bm, seed=RNG_SEED + 504),
        paired_cluster_auroc_contrast(f"AM + LOCO (OOF) vs AM, all {n_bm_total}", np.ones(len(bm), dtype=bool), oof_am_loco_std, am_vec_bm, seed=RNG_SEED + 505),
    ]

    # Internal 5-fold OOF Platt BP4 recalibration (1,000 component resamples per training fold).
    oof_platt_fold_cuts = []
    oof_platt_bp4_mod_p = oof_platt_bp4_mod_b = 0
    oof_platt_bp4_sup_p = oof_platt_bp4_sup_b = 0
    for fv in sorted(np.unique(folds_std)):
        tr = folds_std != fv
        te = folds_std == fv
        fp_res = fit_matched_platt_cluster_boot(
            am_vec_bm[tr], y_bm[tr], cl_bm[tr], [0.0441], n_boot=1000, seed=RNG_SEED + 600 + int(fv)
        )["by_prior"]["0.0441"]["cluster90_cutoffs"]
        c_mod = fp_res["bp4_mod"]
        c_sup = fp_res["bp4_sup"]
        oof_platt_fold_cuts.append({
            "fold": int(fv),
            "bp4_mod_cut": round(float(c_mod), 4) if c_mod is not None else None,
            "bp4_sup_cut": round(float(c_sup), 4) if c_sup is not None else None,
            "heldout_mod_p": int(np.sum((am_vec_bm[te] <= c_mod) & (y_bm[te] == 1))) if c_mod is not None else 0,
            "heldout_mod_b": int(np.sum((am_vec_bm[te] <= c_mod) & (y_bm[te] == 0))) if c_mod is not None else 0,
            "heldout_sup_p": int(np.sum((am_vec_bm[te] <= c_sup) & (y_bm[te] == 1))) if c_sup is not None else 0,
            "heldout_sup_b": int(np.sum((am_vec_bm[te] <= c_sup) & (y_bm[te] == 0))) if c_sup is not None else 0,
        })
        if c_mod is not None:
            oof_platt_bp4_mod_p += int(np.sum((am_vec_bm[te] <= c_mod) & (y_bm[te] == 1)))
            oof_platt_bp4_mod_b += int(np.sum((am_vec_bm[te] <= c_mod) & (y_bm[te] == 0)))
        if c_sup is not None:
            oof_platt_bp4_sup_p += int(np.sum((am_vec_bm[te] <= c_sup) & (y_bm[te] == 1)))
            oof_platt_bp4_sup_b += int(np.sum((am_vec_bm[te] <= c_sup) & (y_bm[te] == 0)))
    oof_platt_bp4_internal_validation = {
        "n_boot_per_fold": 1000,
        "fold_details": oof_platt_fold_cuts,
        "bp4_mod_cut_range": [
            min(x["bp4_mod_cut"] for x in oof_platt_fold_cuts if x["bp4_mod_cut"] is not None),
            max(x["bp4_mod_cut"] for x in oof_platt_fold_cuts if x["bp4_mod_cut"] is not None),
        ],
        "heldout_bp4_mod_p": oof_platt_bp4_mod_p,
        "heldout_bp4_mod_b": oof_platt_bp4_mod_b,
        "heldout_bp4_sup_p": oof_platt_bp4_sup_p,
        "heldout_bp4_sup_b": oof_platt_bp4_sup_b,
    }

    # Build Table 1 predictors (clinical external tools plus AlphaMissense + LOCO).
    t1_predictors = [
        ("AlphaMissense + LOCO (5-fold OOF)", "Complementarity", oof_am_loco_std),
        ("AlphaMissense (standalone, AF-free)", "External (AF-free)", bm["ext_alphamissense"].astype(float).to_numpy()),
        ("REVEL (standalone, AF-free)", "External (AF-free)", bm["ext_revel"].astype(float).to_numpy()),
        ("BayesDel-noAF (standalone, AF-free)", "External (AF-free)", bm["ext_bayesdel_noaf"].astype(float).to_numpy()),
        ("MPC (regional constraint, AF-free)", "External (AF-free)", bm["ext_mpc"].astype(float).to_numpy()),
        ("ESM1b (protein language model, AF-free)", "External (AF-free)", -bm["ext_esm1b_raw"].astype(float).to_numpy()),
        ("PrimateAI (AF-free)", "External (AF-free)", bm["ext_primateai"].astype(float).to_numpy()),
        ("CADD v1.7 PHRED (AF-free)", "External (AF-free)", bm["ext_cadd_phred"].astype(float).to_numpy()),
        ("BayesDel-addAF (population-AF-informed)", "External (uses AF)", bm["ext_bayesdel_addaf"].astype(float).to_numpy()),
    ]
    # 2-star ClinVar sensitivity stratum (n=90: 37 P, 53 B) + paired AM-REVEL cluster-bootstrap 95% CI
    # Plus exact 100% gnomAD v2/v3 AF-overlap audit and p.His306Arg leave-one-out sensitivity
    mask_2star = (bm["clinvar_stars"].fillna(0) >= 2).to_numpy()
    y_2star = y_bm[mask_2star]
    cl_2star = cl_bm[mask_2star]
    uniq_c2 = np.unique(cl_2star)
    c2_idx = {c: np.where(cl_2star == c)[0] for c in uniq_c2}
    am_2star = bm["ext_alphamissense"].astype(float).to_numpy()[mask_2star]
    rv_2star = bm["ext_revel"].astype(float).to_numpy()[mask_2star]
    hp_2star = bm["hgvs_p"].astype(str).to_numpy()[mask_2star]
    ac_2star = bm["gnomad_ac"].fillna(0).to_numpy()[mask_2star]
    v23_2star = bm["in_gnomad_v2_or_v3"].to_numpy()[mask_2star]
    mask_2s_noh306r = hp_2star != "p.His306Arg"
    rng_2s = np.random.default_rng(42)
    diffs_2s = []
    for _ in range(2000):
        draw = rng_2s.choice(uniq_c2, size=len(uniq_c2), replace=True)
        idx = np.concatenate([c2_idx[c] for c in draw])
        if len(np.unique(y_2star[idx])) < 2:
            continue
        diffs_2s.append(float(roc_auc_score(y_2star[idx], am_2star[idx]) - roc_auc_score(y_2star[idx], rv_2star[idx])))
    twostar_paired_audit = {
        "n_total": int(np.sum(mask_2star)),
        "n_pathogenic": int(np.sum(y_2star == 1)),
        "n_benign": int(np.sum(y_2star == 0)),
        "n_spatial_clusters": int(len(uniq_c2)),
        "am_auroc": float(roc_auc_score(y_2star, am_2star)),
        "revel_auroc": float(roc_auc_score(y_2star, rv_2star)),
        "am_minus_revel_diff": float(roc_auc_score(y_2star, am_2star) - roc_auc_score(y_2star, rv_2star)),
        "am_minus_revel_ci95_cluster_boot": [float(np.percentile(diffs_2s, 2.5)), float(np.percentile(diffs_2s, 97.5))],
        "benign_53_in_gnomad_v2v3": int(np.sum((y_2star == 0) & v23_2star)),
        "benign_53_ac0": int(np.sum((y_2star == 0) & (ac_2star == 0))),
        "benign_53_ac_gt10": int(np.sum((y_2star == 0) & (ac_2star > 10))),
        "pathogenic_37_ac0": int(np.sum((y_2star == 1) & (ac_2star == 0))),
        "max_benign_am": float(np.max(am_2star[y_2star == 0])),
        "max_benign_revel": float(np.max(rv_2star[y_2star == 0])),
        "excl_pHis306Arg_n89_am_auroc": float(roc_auc_score(y_2star[mask_2s_noh306r], am_2star[mask_2s_noh306r])),
        "excl_pHis306Arg_n89_revel_auroc": float(roc_auc_score(y_2star[mask_2s_noh306r], rv_2star[mask_2s_noh306r])),
    }

    def eval_oof_99spec(svec: np.ndarray, X_nested: np.ndarray | None = None, use_inner_oof: bool = True) -> dict:
        """Leak-free grouped 5-fold OOF 99%-specificity validation.
        When X_nested is provided (AlphaMissense + LOCO), StandardScaler + LogisticRegression(C=0.5)
        is refit inside each outer training fold tr = (folds_std != fv), and the 99%-spec
        threshold is derived via inner 4-fold OOF scores inside tr (zero outer-fold leakage and zero
        in-train overfitting optimism)."""
        tp = fp = fn = tn = 0
        for fv in np.unique(folds_std):
            tr = folds_std != fv
            te = folds_std == fv
            if X_nested is not None:
                sc = StandardScaler()
                Xtr = sc.fit_transform(X_nested[tr])
                Xte = sc.transform(X_nested[te])
                clf = LogisticRegression(C=0.5, max_iter=1000)
                clf.fit(Xtr, y_bm[tr])
                te_s = clf.predict_proba(Xte)[:, 1]
                if use_inner_oof:
                    tr_idx = np.where(tr)[0]
                    tr_s = np.zeros(len(tr_idx), dtype=float)
                    for inf in np.unique(folds_std[tr]):
                        itr = folds_std[tr] != inf
                        ite = folds_std[tr] == inf
                        sc2 = StandardScaler()
                        clf2 = LogisticRegression(C=0.5, max_iter=1000)
                        clf2.fit(sc2.fit_transform(X_nested[tr_idx[itr]]), y_bm[tr_idx[itr]])
                        tr_s[ite] = clf2.predict_proba(sc2.transform(X_nested[tr_idx[ite]]))[:, 1]
                else:
                    tr_s = clf.predict_proba(Xtr)[:, 1]
                tr_b = np.sort(tr_s[y_bm[tr] == 0])
            else:
                tr_b = np.sort(svec[tr & (y_bm == 0)])
                te_s = svec[te]
            max_fp = int(math.floor(0.01 * len(tr_b)))
            thr = float(tr_b[-(max_fp + 1)])
            pred = te_s > thr
            yt = y_bm[te]
            tp += int(np.sum(pred & (yt == 1)))
            fp += int(np.sum(pred & (yt == 0)))
            fn += int(np.sum((~pred) & (yt == 1)))
            tn += int(np.sum((~pred) & (yt == 0)))
        sens = tp / (tp + fn)
        spec = tn / (tn + fp)
        fpr = 1.0 - spec
        denom = sens * PRIOR_GW + fpr * (1.0 - PRIOR_GW)
        ppv = (sens * PRIOR_GW / denom) if denom > 0 else 0.0
        return {"tp": tp, "fp": fp, "sens": float(sens), "spec": float(spec), "ppv_prior_0p0441": float(ppv)}

    # Quantify floor(0.01 * n_train_B) = 1 discretization bias via continuous q=0.99 & 20x5 repeated 86-cluster CV
    def eval_oof_discretization_sensitivity(svec: np.ndarray, seed_offset: int = 0) -> dict:
        tp_q = fp_q = fn_q = tn_q = 0
        for fv in np.unique(folds_std):
            tr = folds_std != fv
            te = folds_std == fv
            thr_q = float(np.quantile(svec[tr & (y_bm == 0)], 0.99))
            pred = svec[te] > thr_q
            yt = y_bm[te]
            tp_q += int(np.sum(pred & (yt == 1)))
            fp_q += int(np.sum(pred & (yt == 0)))
            fn_q += int(np.sum((~pred) & (yt == 1)))
            tn_q += int(np.sum((~pred) & (yt == 0)))
        se_q = tp_q / (tp_q + fn_q)
        sp_q = tn_q / (tn_q + fp_q)
        fp_rq = 1.0 - sp_q
        ppv_q = (se_q * PRIOR_GW) / (se_q * PRIOR_GW + fp_rq * (1.0 - PRIOR_GW))

        rng_rep = np.random.default_rng(20261207 + seed_offset)
        sens_fl, spec_fl, ppv_fl = [], [], []
        sens_qt, spec_qt, ppv_qt = [], [], []
        for _ in range(20):
            perm = rng_rep.permutation(uniq_c)
            f_assign = np.zeros(len(y_bm), dtype=int)
            for ci, c in enumerate(perm):
                f_assign[c_to_idx[c]] = ci % 5
            for mode, s_l, sp_l, p_l in [("floor", sens_fl, spec_fl, ppv_fl), ("q99", sens_qt, spec_qt, ppv_qt)]:
                tp = fp = fn = tn = 0
                for fv in range(5):
                    tr = f_assign != fv
                    te = f_assign == fv
                    tr_b = np.sort(svec[tr & (y_bm == 0)])
                    thr = float(tr_b[-(int(math.floor(0.01 * len(tr_b))) + 1)]) if mode == "floor" else float(np.quantile(tr_b, 0.99))
                    pred = svec[te] > thr
                    yt = y_bm[te]
                    tp += int(np.sum(pred & (yt == 1)))
                    fp += int(np.sum(pred & (yt == 0)))
                    fn += int(np.sum((~pred) & (yt == 1)))
                    tn += int(np.sum((~pred) & (yt == 0)))
                se = tp / (tp + fn)
                sp = tn / (tn + fp)
                fpr = 1.0 - sp
                pp = (se * PRIOR_GW) / (se * PRIOR_GW + fpr * (1.0 - PRIOR_GW))
                s_l.append(se)
                sp_l.append(sp)
                p_l.append(pp)
        return {
            "fixed_5fold_continuous_q99": {"tp": tp_q, "fp": fp_q, "sens": float(se_q), "spec": float(sp_q), "ppv_prior_0p0441": float(ppv_q)},
            "repeated_20x5_floor": {"sens_mean": float(np.mean(sens_fl)), "sens_sd": float(np.std(sens_fl)), "spec_mean": float(np.mean(spec_fl)), "ppv_mean": float(np.mean(ppv_fl))},
            "repeated_20x5_q99": {"sens_mean": float(np.mean(sens_qt)), "sens_sd": float(np.std(sens_qt)), "spec_mean": float(np.mean(spec_qt)), "ppv_mean": float(np.mean(ppv_qt))},
        }

    oof99_discretization_audit = {
        "AlphaMissense": eval_oof_discretization_sensitivity(bm["ext_alphamissense"].astype(float).to_numpy(), seed_offset=1),
        "REVEL": eval_oof_discretization_sensitivity(bm["ext_revel"].astype(float).to_numpy(), seed_offset=2),
        "AlphaMissense_plus_LOCO_nested_outer_train_thr": eval_oof_99spec(oof_am_loco_std, X_nested=am_loco_X, use_inner_oof=False),
        "AlphaMissense_plus_LOCO_nested_inner_oof_thr": eval_oof_99spec(oof_am_loco_std, X_nested=am_loco_X, use_inner_oof=True),
    }

    table1_rows = []
    for pname, cat, svec in t1_predictors:
        r95 = cluster_boot_ppv_at_spec(svec, y_bm, cl_bm, spec_target=0.954, prior=PRIOR_GW, n_boot=2000)
        r99 = cluster_boot_ppv_at_spec(svec, y_bm, cl_bm, spec_target=0.990, prior=PRIOR_GW, n_boot=2000)
        if pname.startswith("AlphaMissense + LOCO"):
            oof99 = eval_oof_99spec(svec, X_nested=am_loco_X, use_inner_oof=True)
        else:
            oof99 = eval_oof_99spec(svec)
        ac0_auc = float(roc_auc_score(y_bm[sub_ac0_mask], svec[sub_ac0_mask]))
        v23_auc = float(roc_auc_score(y_bm[sub_absent_v23_mask], svec[sub_absent_v23_mask]))
        auc_2s = float(roc_auc_score(y_2star, svec[mask_2star]))
        table1_rows.append({
            "predictor": pname,
            "category": cat,
            "auroc": r95["auroc"],
            "auroc_ci95_lo": r95["auroc_ci95"][0],
            "auroc_ci95_hi": r95["auroc_ci95"][1],
            "auroc_2star_n90": auc_2s,
            "ac0_auroc": ac0_auc,
            "v2v3_absent_benign_auroc": v23_auc,
            "sens_95p4": r95["sens"],
            "tp_95p4": r95["tp"],
            "fp_95p4": r95["fp"],
            "ppv_95p4": r95["ppv_prior_0p0441"],
            "ppv_95p4_katz_ci95_lo": r95["ppv_katz_ci95"][0],
            "ppv_95p4_katz_ci95_hi": r95["ppv_katz_ci95"][1],
            "sens_99p0": r99["sens"],
            "tp_99p0": r99["tp"],
            "fp_99p0": r99["fp"],
            "ppv_99p0": r99["ppv_prior_0p0441"],
            "ppv_99p0_katz_ci95_lo": r99["ppv_katz_ci95"][0],
            "ppv_99p0_katz_ci95_hi": r99["ppv_katz_ci95"][1],
            "oof99_tp": oof99["tp"],
            "oof99_fp": oof99["fp"],
            "oof99_sens": oof99["sens"],
            "oof99_spec": oof99["spec"],
            "oof99_ppv_prior_0p0441": oof99["ppv_prior_0p0441"],
        })

    # Local interval LR+ validation (explicitly tagged Disjoint vs Cumulative).
    local_pp3_bands = [
        (f"REVEL_intermediate_[{rv_w50_mod:.4f},0.7730)", "Disjoint", bm["ext_revel"].to_numpy(), rv_w50_mod, 0.7730, 5.790),
        ("REVEL_PredictMD_to_GW_[0.4899,0.7730)", "Disjoint", bm["ext_revel"].to_numpy(), round(rev_pmd_mod, 4), 0.7730, 5.790),
        (f"AlphaMissense_upper_[0.9060,{am_w50_mod:.4f})", "Disjoint", bm["ext_alphamissense"].to_numpy(), 0.9060, am_w50_mod, 5.790),
        (f"AlphaMissense_PredictMD_to_W50_[0.9289,{am_w50_mod:.4f})", "Disjoint", bm["ext_alphamissense"].to_numpy(), round(am_pmd_mod, 4), am_w50_mod, 5.790),
        ("AlphaMissense_Mod_excl_3pt_disjoint_[0.9060,0.9720)", "Disjoint", bm["ext_alphamissense"].to_numpy(), 0.9060, 0.9720, 5.790),
        ("AlphaMissense_Mod_to_Str_[0.9060,0.9900)", "Disjoint", bm["ext_alphamissense"].to_numpy(), 0.9060, 0.9900, 5.790),
        ("AlphaMissense_Bergquist_3pt_local_[0.9720,0.9900)", "Disjoint", bm["ext_alphamissense"].to_numpy(), 0.9720, 0.9900, 13.930),
        ("AlphaMissense_Bergquist_3pt_cumul_[0.9720,1.0001)", "Cumulative", bm["ext_alphamissense"].to_numpy(), 0.9720, 1.0001, 13.930),
        (f"BayesDel_noAF_relaxed_[{bd_w50_mod:.4f},0.2700)", "Disjoint", bm["ext_bayesdel_noaf"].to_numpy(), bd_w50_mod, 0.2700, 5.790),
    ]
    local_pp3_audits = []
    for lbl, iv_type, svec, lo_c, hi_c, target in local_pp3_bands:
        in_b = (svec >= lo_c) & (svec < hi_c)
        tp = int(np.sum(in_b & (y_bm == 1)))
        fp = int(np.sum(in_b & (y_bm == 0)))
        kz90 = katz_lr_bounds(tp, n_p_bm, fp, n_b_bm, alpha=0.10)
        kz95 = katz_lr_bounds(tp, n_p_bm, fp, n_b_bm, alpha=0.05)
        kp90 = koopman_lr_bounds(tp, n_p_bm, fp, n_b_bm, alpha=0.10)
        local_pp3_audits.append({
            "band": lbl,
            "interval_type": iv_type,
            "lo_incl": lo_c,
            "hi_excl": hi_c,
            "n_pathogenic": tp,
            "n_benign": fp,
            "lr_point": kz90["lr_point"],
            "katz_90_ci": [kz90["ci_lo"], kz90["ci_hi"]],
            "katz_95_ci": [kz95["ci_lo"], kz95["ci_hi"]],
            "koopman_90_ci": [kp90["ci_lo"], kp90["ci_hi"]],
            "target_lr": target,
            "clears_target_katz_90_lo": bool(kz90["ci_lo"] >= target),
            "clears_target_koopman_90_lo": bool(kp90["ci_lo"] is not None and kp90["ci_lo"] >= target),
        })

    # Symmetric AC=0 local PP3 Moderate evaluation (140 P / 21 B, 62 components, 100,000 cluster resamples).
    ac0_pp3_mask = bm["gnomad_ac"].fillna(0).to_numpy() == 0
    y_ac0_pp3 = y_bm[ac0_pp3_mask]
    am_ac0_pp3 = bm.loc[ac0_pp3_mask, "ext_alphamissense"].astype(float).to_numpy()
    cl_ac0_pp3 = cl_bm[ac0_pp3_mask]
    hp_ac0_pp3 = bm.loc[ac0_pp3_mask, "hgvs_p"].astype(str).to_numpy()
    uniq_cl_ac0 = np.unique(cl_ac0_pp3)
    rng_pp3_ac0 = np.random.default_rng(RNG_SEED + 709)
    n_c_ac0 = len(uniq_cl_ac0)
    cl_p_ac0 = np.array([int(np.sum((cl_ac0_pp3 == c) & (y_ac0_pp3 == 1))) for c in uniq_cl_ac0], dtype=np.int64)
    cl_b_ac0 = np.array([int(np.sum((cl_ac0_pp3 == c) & (y_ac0_pp3 == 0))) for c in uniq_cl_ac0], dtype=np.int64)
    n_boot_pp3 = 100000
    draw_w_pp3 = rng_pp3_ac0.multinomial(n_c_ac0, np.full(n_c_ac0, 1.0 / n_c_ac0), size=n_boot_pp3)
    tot_p_b_pp3 = draw_w_pp3 @ cl_p_ac0
    tot_b_b_pp3 = draw_w_pp3 @ cl_b_ac0

    local_pp3_ac0_audits = []
    for lbl, iv_type, lo_c, hi_c, target in [
        ("AlphaMissense_PP3_Mod_orig_AC0_[0.9060,0.9720)", "Disjoint", 0.9060, 0.9720, 5.790),
        ("AlphaMissense_PP3_Mod_to_Str_AC0_[0.9060,0.9900)", "Disjoint", 0.9060, 0.9900, 5.790),
        ("AlphaMissense_PP3_Mod_cumul_AC0_ge_0.9060", "Cumulative", 0.9060, 1.0001, 5.790),
    ]:
        in_b0 = (am_ac0_pp3 >= lo_c) & (am_ac0_pp3 < hi_c)
        tp0 = int(np.sum(in_b0 & (y_ac0_pp3 == 1)))
        fp0 = int(np.sum(in_b0 & (y_ac0_pp3 == 0)))
        kz90_0 = katz_lr_bounds(tp0, n_p_ac0, fp0, n_b_ac0, alpha=0.10)
        kz95_0 = katz_lr_bounds(tp0, n_p_ac0, fp0, n_b_ac0, alpha=0.05)
        kp90_0 = koopman_lr_bounds(tp0, n_p_ac0, fp0, n_b_ac0, alpha=0.10)
        cl_tp0 = np.array([int(np.sum((cl_ac0_pp3 == c) & in_b0 & (y_ac0_pp3 == 1))) for c in uniq_cl_ac0], dtype=np.int64)
        cl_fp0 = np.array([int(np.sum((cl_ac0_pp3 == c) & in_b0 & (y_ac0_pp3 == 0))) for c in uniq_cl_ac0], dtype=np.int64)
        b_tp0 = draw_w_pp3 @ cl_tp0
        b_fp0 = draw_w_pp3 @ cl_fp0
        valid_b = (tot_p_b_pp3 > 0) & (tot_b_b_pp3 > 0) & (b_tp0 > 0) & (b_fp0 > 0)
        lr_cond = (b_tp0[valid_b] / tot_p_b_pp3[valid_b]) / (b_fp0[valid_b] / tot_b_b_pp3[valid_b])
        lr_hald = ((b_tp0 + 0.5) / (tot_p_b_pp3 + 1.0)) / ((b_fp0 + 0.5) / (tot_b_b_pp3 + 1.0))
        # Leave-one-out dropping either AC=0 benign allele in [0.906, 0.972)
        kz90_loo = katz_lr_bounds(tp0, n_p_ac0, max(0, fp0 - 1), n_b_ac0 - 1, alpha=0.10) if fp0 >= 1 else None
        kp90_loo = koopman_lr_bounds(tp0, n_p_ac0, max(0, fp0 - 1), n_b_ac0 - 1, alpha=0.10) if fp0 >= 1 else None
        local_pp3_ac0_audits.append({
            "band": lbl,
            "interval_type": iv_type,
            "lo_incl": lo_c,
            "hi_excl": hi_c,
            "n_pathogenic": tp0,
            "n_benign": fp0,
            "n_pathogenic_total": n_p_ac0,
            "n_benign_total": n_b_ac0,
            "n_components": int(n_c_ac0),
            "ac0_benign_in_band": sorted(hp_ac0_pp3[in_b0 & (y_ac0_pp3 == 0)].tolist()),
            "n_unresolved_ac0_in_band": int(np.sum(vus_ac0 & (vus_am >= lo_c) & (vus_am < hi_c))),
            "lr_point": kz90_0["lr_point"],
            "katz_90_ci": [kz90_0["ci_lo"], kz90_0["ci_hi"]],
            "katz_95_ci": [kz95_0["ci_lo"], kz95_0["ci_hi"]],
            "koopman_90_ci": [kp90_0["ci_lo"], kp90_0["ci_hi"]],
            "cluster_boot_100k_5pct_lo_cond": float(np.percentile(lr_cond, 5.0)),
            "cluster_boot_100k_5pct_lo_haldane": float(np.percentile(lr_hald, 5.0)),
            "cluster_boot_100k_zero_fp_draws": int(np.sum(b_fp0 == 0)),
            "loo_drop_1_benign_katz_90_lo": float(kz90_loo["ci_lo"]) if kz90_loo else None,
            "loo_drop_1_benign_koopman_90_lo": float(kp90_loo["ci_lo"]) if (kp90_loo and kp90_loo["ci_lo"] is not None) else None,
            "target_lr": target,
            "clears_target_katz_90_lo": bool(kz90_0["ci_lo"] >= target),
            "clears_target_koopman_90_lo": bool(kp90_0["ci_lo"] is not None and kp90_0["ci_lo"] >= target),
        })

    # Per-control 360-variant ClinVar circularity provenance export & exact n=225 / n=316 verification.
    circularity_360_provenance_audit = {}
    prov360_path = None
    for cand_p in (IN_DIR / "clinvar_v5_provenance_360.json", IN_DIR / "seed_inputs" / "clinvar_v5_provenance_360.json"):
        if cand_p.exists():
            prov360_path = cand_p
            break
    if prov360_path is not None:
        prov360 = json.loads(prov360_path.read_text(encoding="utf-8"))
        c_rows = []
        for _, r in bm.iterrows():
            uid_s = str(int(float(r["clinvar_uid"]))) if pd.notna(r["clinvar_uid"]) else ""
            pr = prov360[uid_s]
            yv = int(r["label_clinvar_1star"])
            ci = bool(pr.get("cites_insilico", False))
            cf = bool(pr.get("cites_functional_or_seg", False))
            cd = bool(pr.get("cites_denovo", False))
            inc225 = not ci
            inc316 = (yv == 0) or cf or cd
            c_rows.append({
                "eval_id": str(r["eval_id"]),
                "hgvs_p": str(r["hgvs_p"]),
                "label_clinvar_1star": yv,
                "clinvar_stars": int(r["clinvar_stars"]) if pd.notna(r["clinvar_stars"]) else 1,
                "clinvar_variation_id": uid_s,
                "review_status": str(pr.get("review_status", "")),
                "n_scv": int(pr.get("n_scv", 0)),
                "earliest_scv_created": str(pr.get("earliest_scv_created", "")),
                "cites_insilico": ci,
                "cites_functional_or_seg": cf,
                "cites_denovo": cd,
                "included_no_recorded_insilico_n225": inc225,
                "exclusion_reason_n225": "Included (no recorded computational citation in ClinVar SCV text)" if inc225 else "Excluded (ClinVar SCV text cites computational prediction)",
                "included_alt_evidence_p_vs_all_b_n316": inc316,
                "exclusion_reason_n316": "Included (benign control or pathogenic control citing functional/segregation/de-novo evidence)" if inc316 else "Excluded (pathogenic control without recorded functional/segregation/de-novo citation)",
            })
        df_c360 = pd.DataFrame(c_rows)
        df_c360.to_csv(OUT_DIR / "clinvar_360_circularity_provenance.csv", index=False)
        m225 = df_c360["included_no_recorded_insilico_n225"].to_numpy()
        m316 = df_c360["included_alt_evidence_p_vs_all_b_n316"].to_numpy()
        assert int(np.sum(m225)) == 229 and int(np.sum(m316)) == 322
        circularity_360_provenance_audit = {
            "n_controls_total": n_bm_total,
            "n_no_recorded_insilico": int(np.sum(m225)),
            "n_no_recorded_insilico_p": int(np.sum(m225 & (y_bm == 1))),
            "n_no_recorded_insilico_b": int(np.sum(m225 & (y_bm == 0))),
            "n225_am_auroc": round(float(roc_auc_score(y_bm[m225], bm["ext_alphamissense"].to_numpy()[m225])), 4),
            "n225_revel_auroc": round(float(roc_auc_score(y_bm[m225], bm["ext_revel"].to_numpy()[m225])), 4),
            "n_alt_evidence_p_vs_all_b": int(np.sum(m316)),
            "n_alt_evidence_p": int(np.sum(m316 & (y_bm == 1))),
            "n_alt_evidence_b": int(np.sum(m316 & (y_bm == 0))),
            "n316_am_auroc": round(float(roc_auc_score(y_bm[m316], bm["ext_alphamissense"].to_numpy()[m316])), 4),
            "n316_revel_auroc": round(float(roc_auc_score(y_bm[m316], bm["ext_revel"].to_numpy()[m316])), 4),
            "provenance_csv": "clinvar_360_circularity_provenance.csv",
        }

    # Structured SCV provenance summary for lower-tail pathogenic alleles.
    def _scv_breakdown(scvs: list[dict]) -> dict:
        cls_counts: dict[str, int] = {}
        for s in scvs:
            c = s.get("classification") or "Not provided"
            cls_counts[c] = cls_counts.get(c, 0) + 1
        clin_labs_plp = [
            s["submitter"] for s in scvs
            if s.get("classification") in {"Pathogenic", "Likely pathogenic"}
            and "OMIM" not in str(s.get("submitter", ""))
        ]
        omim_plp = [
            s["submitter"] for s in scvs
            if s.get("classification") in {"Pathogenic", "Likely pathogenic"}
            and "OMIM" in str(s.get("submitter", ""))
        ]
        return {
            "n_scvs": len(scvs),
            "n_distinct_submitters": len(set(s.get("submitter", "") for s in scvs if s.get("submitter"))),
            "classification_counts": cls_counts,
            "named_clinical_labs_plp": clin_labs_plp,
            "omim_entries_plp": omim_plp,
            "any_comment_excerpt": any(bool(s.get("comment_excerpt")) for s in scvs),
            "any_in_silico_mention": any("in silico" in str(s.get("comment_excerpt", "")).lower() for s in scvs),
        }

    # Compile comprehensive RFC-8259 SUMMARY_METRICS_v8_5_GiM.json
    summary_v8 = {
        "release_version": "v9.5.0_HGG_Advances",
        "target_journal": "HGG Advances (ASHG / Oxford University Press)",
        "license_strategy": {
            "author_derived_thresholds_and_summary_tables": "CC-BY-4.0 (Tables 1, 2, S1-S4, S6-S9, S12-S17, S19-S20)",
            "third_party_per_variant_scores_in_S5_S10_S11_and_master": "Governed by upstream source versions and licenses (dbNSFP, AlphaMissense, REVEL, BayesDel, MPC, ESM1b, PrimateAI, CADD v1.7, SpliceAI, ClinVar, gnomAD); no unrestricted commercial redistribution of third-party per-variant scores is implied",
            "author_written_code_archive_and_preprint": "CC-BY-NC-4.0",
        },
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "benchmark_counts": {
            "total_harmonized_alleles": int(len(master)),
            "clinvar_1star_missense": n_bm_total,
            "missense_pathogenic": n_p_bm,
            "missense_benign": n_b_bm,
            "clinvar_2star_missense": int(np.sum(mask_2star)),
            "missense_components_5aa": n_comp_bm,
            "missense_components_union_15aa": n_comp_15,
            "missense_components_union_30aa": n_comp_30,
            "vus_missense_total_in_master": int(len(vus_all)),
            "vus_missense_missing_dbnsfp": int(len(vus_all) - len(vus_2085)),
            "vus_missense_dbnsfp_scored": n_vus_scored,
            "vus_missense_uncertain_only": int(np.sum(vus_is_pure_vus)),
            "vus_missense_conflicting_only": int(np.sum(vus_is_conf)),
            "vus_missense_ac0": int(np.sum(vus_ac0)),
            "vus_missense_ac0_vus_only": int(np.sum(vus_ac0 & vus_is_pure_vus)),
            "vus_missense_ac0_conflicting": int(np.sum(vus_ac0 & vus_is_conf)),
            "vus_missense_ac_gt0": int(np.sum(~vus_ac0)),
            "unlabeled_missense_homozygotes": 9,
        },
        "analysis1_matched_calibration_and_asymmetric_priors": matched_cal,
        "analysis1_calibrator_moderate_discordance": calibrator_moderate_discordance,
        "analysis2_bp4_local_interval_lr_audits": bp4_interval_audits,
        "analysis2_bp4_ac0_spectrum_audits": bp4_ac0_spectrum_audits,
        "analysis2_bp4_ac0_subgroup_extra": bp4_ac0_subgroup_extra,
        "analysis2_bp4_sensitivity_d4314g_and_loo": bp4_sensitivity_d4314g_and_loo,
        "analysis2_pp3_strong_0p99_lower_bound_audit": strong_audit,
        "analysis2_local_pp3_band_audits": local_pp3_audits,
        "analysis2_local_pp3_ac0_audits": local_pp3_ac0_audits,
        "analysis2_predictmd_pfam_domain_clusters_bp4": pmd_pfam_bp4_audit,
        "analysis2_clinvar_bp4_pathogenic_xml_summary": [
            {
                "hgvs_p": x["hgvs_p"],
                "aa_pos": x["aa_pos"],
                "fine_domain": x["fine_domain"],
                "alphamissense": x["alphamissense"],
                "revel": x["revel"],
                "gnomad_ac": x["gnomad_ac"],
                "frozen_clinsig": x["frozen_clinvar_clinsig"],
                "frozen_stars": x["frozen_clinvar_stars"],
                "live_vcv": x.get("live_vcv_accession_ver") or x["frozen_clinvar_accession"],
                "live_review_status": x["live_review_status"],
                "live_scv_count": x["live_scv_count"],
                "live_submitters": [s["submitter"] for s in x["live_scvs"]],
                "live_acmg_codes": sorted(set(c for s in x["live_scvs"] for c in s["acmg_codes"])),
                "scv_breakdown": _scv_breakdown(x["live_scvs"]),
            }
            for x in clinvar_bp4_xml
        ],
        "analysis2_clinvar_upper_tail_lb_xml_summary": [
            {
                "hgvs_p": x["hgvs_p"],
                "aa_pos": x["aa_pos"],
                "fine_domain": x["fine_domain"],
                "alphamissense": x["alphamissense"],
                "revel": x["revel"],
                "gnomad_ac": x["gnomad_ac"],
                "frozen_clinsig": x["frozen_clinvar_clinsig"],
                "frozen_stars": x["frozen_clinvar_stars"],
                "live_vcv": x.get("live_vcv_accession_ver") or x["frozen_clinvar_accession"],
                "live_review_status": x["live_review_status"],
                "live_scv_count": x["live_scv_count"],
                "live_submitters": [s["submitter"] for s in x["live_scvs"]],
                "live_acmg_codes": sorted(set(c for s in x["live_scvs"] for c in s["acmg_codes"])),
            }
            for x in clinvar_upper_lb_xml
        ],
        "analysis2_acmg_bp4_class_transitions": acmg_bp4_transitions,
        "analysis2_bp4_extension_cap_ac0_decomposition": bp4_extension_cap_ac0_decomposition,
        "analysis2_acmg_pp3_class_transitions": acmg_pp3_transitions,
        "analysis3_gnomad_v2v3_benign_leakage_audit": leakage_audit,
        "analysis4_cleaned_functional_hoang_and_marzo_n14": {
            "hoang_split_counts": {"total_motility": 12, "in_benchmark": 5, "proximal_le5aa": 3, "strict_disjoint": 4, "strict_disjoint_excl_pTyr970Cys": 3},
            "marzo_split_counts": {"total_cleaned": 14, "in_benchmark": 9, "proximal_le5aa": 1, "strict_disjoint": 4, "out_of_benchmark_total": 5},
            "functional_panel_metadata": functional_panel_metadata,
            "marzo_n14_cdd_stats": marzo_n14_stats,
            "functional_regime_sensitivity": func_split_rows,
        },
        "analysis4_cleaned_phenotype_and_same_codon": {
            "same_codon_discordant_loci": same_codon_list,
            "motor_stalk_nm_4_variants_audit": motor_nm_audit,
            "domain_or_audits": dom_or_audits,
            "pure_nm_total": int(len(pure_nm_rows)),
            "pure_nm_explicit_normal_brain_mri": n_pure_nm_normal_mri,
            "pure_nm_secondary_unabstracted_mri": n_pure_nm_secondary_unabstracted,
            "pure_nm_clinvar_registry_no_mri": n_pure_nm_clinvar_no_mri,
            "pure_nm_primary_abstracted_mri_unreported": n_pure_nm_primary_abstracted,
        },
        "analysis5_gnomad_r4_hc_loftee_vs_clinvar_15_ptv": lof_audit,
        "analysis5_intronic_benchmark_snv_audit": intronic_benchmark_audit,
        "analysis6_table1_high_spec_and_loco_15aa": {
            "table1_rows": table1_rows,
            "twostar_paired_audit": twostar_paired_audit,
            "paired_auroc_contrasts_10k": paired_auroc_contrasts_10k,
            "oof_platt_bp4_internal_validation": oof_platt_bp4_internal_validation,
            "oof99_discretization_audit": oof99_discretization_audit,
            "component_provenance_audit": component_provenance_audit,
            "fig1_window_audit": fig1_window_audit,
            "domain_miss_numerators": domain_miss_numerators,
            "benchmark_inclusion_and_n361_sensitivity": benchmark_inclusion_and_n361_sensitivity,
            "oof_proper_scoring_rules_5fold": oof_proper_scoring_rules_5fold,
            "circularity_360_provenance_audit": circularity_360_provenance_audit,
            "am_loco_oof_auroc_86clusters_5aa": float(roc_auc_score(y_bm, oof_am_loco_std)),
            "am_loco_oof_auroc_strict_union_15aa_clusters": float(roc_auc_score(y_bm, oof_am_loco_15aa)),
            "n_strict_union_15aa_clusters": n_comp_15,
            "am_loco_oof_auroc_strict_union_30aa_clusters": float(roc_auc_score(y_bm, oof_am_loco_30aa)),
            "n_strict_union_30aa_clusters": n_comp_30,
        },
    }

    write_strict_json(OUT_DIR / "SUMMARY_METRICS_v8_5_GiM.json", summary_v8)
    if not args.no_workspace_results_write:
        write_strict_json(RESULTS_DIR / "SUMMARY_METRICS_v8_5_GiM.json", summary_v8)
    pd.DataFrame(table1_rows).to_csv(OUT_DIR / "v8_table1_raw.csv", index=False)
    pd.DataFrame(func_split_rows).to_csv(OUT_DIR / "v8_functional_split_raw.csv", index=False)
    pd.DataFrame(bp4_interval_audits).to_csv(OUT_DIR / "v8_bp4_interval_audits.csv", index=False)
    pd.DataFrame(acmg_bp4_transitions).to_csv(OUT_DIR / "v8_acmg_bp4_transitions.csv", index=False)
    pd.DataFrame(acmg_pp3_transitions).to_csv(OUT_DIR / "v8_acmg_pp3_transitions.csv", index=False)
    print("\n=== v8.7.0 GiM PRIMARY ANALYSES COMPLETE ===", flush=True)
    pd_dir = calibrator_moderate_discordance["primary_directional_exact_vs_predictmd"]
    sm7 = calibrator_moderate_discordance["seven_method_gene_level_summary"]
    print(json.dumps({
        "primary_exact_vs_predictmd_am": f"{pd_dir['am_exact_mod_plus_2085']} vs {pd_dir['am_predictmd_mod_plus_2085']} (+{pd_dir['am_exact_minus_predictmd_n']}, {pd_dir['am_exact_minus_predictmd_pct']}%; bench {pd_dir['am_extra_band_bench_p']}P/{pd_dir['am_extra_band_bench_b']}B)",
        "primary_exact_vs_predictmd_revel": f"{pd_dir['revel_exact_mod_plus_2085']} vs {pd_dir['revel_predictmd_mod_plus_2085']} (+{pd_dir['revel_exact_minus_predictmd_n']}, {pd_dir['revel_exact_minus_predictmd_pct']}%; bench {pd_dir['revel_extra_band_bench_p']}P/{pd_dir['revel_extra_band_bench_b']}B)",
        "seven_method_gene_range": f"AM {sm7['am_any_disagreement']['vus_2085_n']}/2085 vs REVEL {sm7['revel_any_disagreement']['vus_2085_n']}/2085 (both={sm7['both_any_disagreement_n']}; med21={sm7['median_21_pairs_am_n']} vs {sm7['median_21_pairs_revel_n']}; AM>REV in {sm7['n_pairs_am_gt_revel']}/21)",
        "oof_platt_bp4_internal_val": f"Mod range {oof_platt_bp4_internal_validation['bp4_mod_cut_range']}, held-out {oof_platt_bp4_internal_validation['heldout_bp4_mod_p']}P/{oof_platt_bp4_internal_validation['heldout_bp4_mod_b']}B",
        "lit_only_phenotype_or": dom_or_audits["S10B_MCD_vs_NM_literature_only_excl_registry"],
        "intronic_benchmark_at_0p20": {
            "p": intronic_benchmark_audit["at_0p20_p_detected"],
            "b": intronic_benchmark_audit["at_0p20_b_flagged"],
            "auroc": intronic_benchmark_audit["auroc_frozen_intronic_benchmark"],
            "ap": intronic_benchmark_audit["ap_frozen_intronic_benchmark"],
            "ci95": intronic_benchmark_audit["at_0p20_sens_clopper_pearson_ci95_pct"],
        },
        "v4_only_ranking": leakage_audit["v4_only_novel_benign_ranking"],
    }, indent=2))


if __name__ == "__main__":
    main()
