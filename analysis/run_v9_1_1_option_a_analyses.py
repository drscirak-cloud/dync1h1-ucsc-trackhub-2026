#!/usr/bin/env python3
"""Native-environment (Python 3.14.7 / scikit-learn 1.10.0) computation of all Option A
sensitivity and verification checks for DYNC1H1 Human Genomics v9.4.21:
  1. Full four-model ensemble feature-block ablation (minus 5 dynein structural features,
     minus 31-codon LOCO, minus both) with 20,000 paired 86-group bootstrap resamples.
  2. Strict nested cross-validated 99%-specificity operating points (5 outer folds x 4 inner
     folds refitting all model steps including meta-stacker strictly inside outer training
     folds, with per-fold group IDs, thresholds, and TP/FP counts stored), plus predefined
     4-fold inner-split sensitivity and full Table 2 integrative rows (AUROCs, in-sample
     95.4%/99.1% operating points with Katz 95% PPV CIs, and held-out OOF operating points).
  3. Unified 41-group spatial re-clustering of the 96 published-table MCD variants jointly
     with the 2,884 clinically labeled alleles (<=25 bp or <=5 AA missense/stop-gained),
     50x5 repeated grouped CV, coordinate-source adjustment, and Ca-scaffold provenance counts.
  4. Bridged-component sensitivity for the Hoang (2017) and Marzo (2019) functional panels
     across all 2,889 grouped alleles, explicitly mapping p.Arg2720Lys via Table S17
     (chr14:102017486) and asserting zero unmapped constructs.
  5. Exact allele-level determinism across all 4,378 scored missense alleles, Brier component
     wins (of 86), AC=0 gap counts around 0.169, and Platt vs Logit-SkewNormal 5-tier counts
     read directly from Table S2.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import sys
import zipfile
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh
from scipy.spatial import cKDTree
from scipy.special import logit
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr, wilcoxon
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.preprocessing import SplineTransformer, StandardScaler
from threadpoolctl import threadpool_limits

V9_SRC = Path(__file__).resolve().parent
WORKSPACE = V9_SRC.parents[1] if len(V9_SRC.parents) >= 2 else V9_SRC.parent
sys.path.insert(0, str(V9_SRC))

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_v9_integrative_and_s16_v9_5 as v9

DEFAULT_ARCHIVE_DIR = V9_SRC.parent if (V9_SRC.parent / "03_Frozen_Data_and_Extracts").is_dir() else None
_arch_cands = sorted((WORKSPACE / "pre-final").glob("DYNC1H1_HumanGenomics_v9_*_Complete_Review_Archive_2026.zip"))
ARCHIVE_ZIP = _arch_cands[-1] if _arch_cands else (WORKSPACE / "pre-final" / "DYNC1H1_HumanGenomics_v9_4_21_Complete_Review_Archive_2026.zip")
OUT_JSON = (
    (V9_SRC / "reproduced_v9_results" / "v9_1_1_option_a_checks.json")
    if DEFAULT_ARCHIVE_DIR is not None
    else (V9_SRC / "results" / "v9_1_1_option_a_checks.json")
)


def union_find_components(df: pd.DataFrame) -> np.ndarray:
    """Exact spatial component clustering: <=25 bp genomic for all rows, <=5 AA for missense/stop_gained."""
    n = len(df)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    pos = pd.to_numeric(df["pos"], errors="coerce").to_numpy(dtype=np.float64)
    aa = pd.to_numeric(df["aa_pos"], errors="coerce").to_numpy(dtype=np.float64)
    cons = df["consequence_v33"].fillna("").astype(str).to_numpy()
    is_aa_elig = np.array([c in {"missense_snv", "missense_mnv", "stop_gained"} for c in cons], dtype=bool)
    if "is_coding_missense" in df.columns:
        is_aa_elig = is_aa_elig | (pd.to_numeric(df["is_coding_missense"], errors="coerce").fillna(0).to_numpy() == 1)
    if "hgvs_p" in df.columns:
        hp = df["hgvs_p"].fillna("").astype(str).to_numpy()
        is_aa_elig = is_aa_elig | np.array([h.endswith("Ter") for h in hp], dtype=bool)

    order_p = np.argsort(np.where(np.isfinite(pos), pos, 1e18))
    for idx_i in range(n):
        i = int(order_p[idx_i])
        if not np.isfinite(pos[i]):
            continue
        for idx_j in range(idx_i + 1, n):
            j = int(order_p[idx_j])
            if not np.isfinite(pos[j]) or pos[j] - pos[i] > 25:
                break
            union(i, j)

    aa_idx = np.where(is_aa_elig & np.isfinite(aa))[0]
    order_a = aa_idx[np.argsort(aa[aa_idx])]
    for k in range(len(order_a)):
        i = int(order_a[k])
        for m in range(k + 1, len(order_a)):
            j = int(order_a[m])
            if aa[j] - aa[i] > 5:
                break
            union(i, j)

    roots = np.array([find(i) for i in range(n)], dtype=np.int64)
    return pd.factorize(roots)[0]


def katz_ppv_ci(tp: int, n_p: int, fp: int, n_b: int, prior: float = 0.0441, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """Return (ppv_pct, ci95_lo_pct, ci95_hi_pct) using exact Katz log-LR CI."""
    sens = tp / n_p
    fpr = fp / n_b
    prior_odds = prior / (1.0 - prior)
    lr = sens / fpr if fpr > 0 else float("inf")
    ppv = (prior_odds * lr) / (1.0 + prior_odds * lr) if math.isfinite(lr) else 1.0
    if tp > 0 and tp < n_p and fp > 0 and fp < n_b:
        se = math.sqrt((1.0 - sens) / tp + (1.0 - fpr) / fp)
        lr_lo = math.exp(math.log(lr) - z * se)
        lr_hi = math.exp(math.log(lr) + z * se)
        lo = (prior_odds * lr_lo) / (1.0 + prior_odds * lr_lo)
        hi = (prior_odds * lr_hi) / (1.0 + prior_odds * lr_hi)
    else:
        lo, hi = ppv, ppv
    return round(100.0 * ppv, 1), round(100.0 * lo, 1), round(100.0 * hi, 1)


def insample_operating_point(y: np.ndarray, scores: np.ndarray, max_fp: int, prior: float = 0.0441) -> dict:
    """In-sample operating point admitting exactly max_fp benign controls (strict > threshold)."""
    n_p = int((y == 1).sum())
    n_b = int((y == 0).sum())
    b_sorted = np.sort(scores[y == 0])
    thr = float(b_sorted[-(max_fp + 1)]) if max_fp > 0 else float(b_sorted[-1])
    pred = scores > thr
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    sens_pct = round(100.0 * tp / n_p, 1)
    spec_pct = round(100.0 * (1.0 - fp / n_b), 1)
    ppv_pct, lo_pct, hi_pct = katz_ppv_ci(tp, n_p, fp, n_b, prior=prior)
    return {
        "threshold": round(thr, 6),
        "tp": tp,
        "fp": fp,
        "tp_fp": f"{tp}/{fp}",
        "sens_pct": sens_pct,
        "spec_pct": spec_pct,
        "ppv_pct": ppv_pct,
        "ppv_ci95_lo_pct": lo_pct,
        "ppv_ci95_hi_pct": hi_pct,
    }


def cv_high_spec_fixed_scores(df_bm: pd.DataFrame, score_col: str, target_spec: float = 0.99, prior: float = 0.0441) -> dict:
    """Exact Table 2 5-fold OOF operating threshold rule for external fixed predictors (integer-floor 1 training FP per fold)."""
    y = df_bm["label_clinvar_1star"].astype(int).to_numpy()
    folds = df_bm["cv_fold_5"].astype(int).to_numpy()
    s = df_bm[score_col].to_numpy(dtype=np.float64)
    pred = np.zeros(len(y), dtype=bool)
    for f in sorted(np.unique(folds)):
        tr = folds != f
        te = folds == f
        b_tr = np.sort(s[tr & (y == 0)])
        k_fp = int(np.floor((1.0 - target_spec) * len(b_tr)))
        thr = float(b_tr[-(k_fp + 1)]) if k_fp > 0 else float(b_tr[-1])
        pred[te] = s[te] > thr
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    n_p = int((y == 1).sum())
    n_b = int((y == 0).sum())
    ppv_pct, lo_pct, hi_pct = katz_ppv_ci(tp, n_p, fp, n_b, prior=prior)
    return {
        "tp": tp,
        "fp": fp,
        "tp_fp": f"{tp}/{fp}",
        "sens_pct": round(100.0 * tp / n_p, 1),
        "spec_pct": round(100.0 * (1.0 - fp / n_b), 1),
        "ppv_prior_0p0441_pct": ppv_pct,
        "ppv_ci95_lo_pct": lo_pct,
        "ppv_ci95_hi_pct": hi_pct,
    }


def run_strict_nested_integrative_thresholds(bm: pd.DataFrame, inner_mode: str = "sgkf4", target_spec: float = 0.99, prior: float = 0.0441) -> dict:
    """True strict nested 5-fold CV for Baseline integrative model and Integrative ensemble.

    For each outer fold f in 0..4:
      1. Fit outer baseline and full 4-model ensemble exclusively on outer training folds (folds != f)
         and score held-out outer test fold (folds == f).
      2. Partition outer training folds into 4 inner grouped folds (either StratifiedGroupKFold(4)
         matching run_integrative_cv or the 4 predefined remaining outer folds) and refit EVERY
         modeling step (all 4 learners + non-negative logit stacker) strictly inside each inner
         training subset to generate completely leak-free inner OOF predictions on outer training data.
      3. Select the 1-FP integer-floor operating threshold exclusively from those inner OOF benign
         training predictions and apply it to the held-out outer test fold predictions.
    """
    cols_l1 = [v9.STRUCT_COL, "s2_1_loco_oe_depletion", "ext_alphamissense"]
    cols_l2 = [v9.STRUCT_COL, "s2_1_loco_oe_depletion", "ext_revel", "ext_bayesdel_noaf", "ext_esm1b_neg"]
    feat_mono = [v9.STRUCT_COL] + v9.MONOTONIC_FEATURES[1:]
    feat_spline = [v9.STRUCT_COL] + v9.SPLINE_CORE_FEATURES[1:]

    def _fit_and_predict(df_fit: pd.DataFrame, y_fit: np.ndarray, g_fit: np.ndarray, df_eval: pd.DataFrame, seed: int) -> tuple[np.ndarray, np.ndarray]:
        in1, [ev1] = v9._fit_logistic_learner(df_fit, y_fit, g_fit, [df_eval], cols_l1, C=0.5)
        in2, [ev2] = v9._fit_logistic_learner(df_fit, y_fit, g_fit, [df_eval], cols_l2, C=0.5)
        in3, [ev3] = v9._fit_stage1a_hgb(df_fit, y_fit, g_fit, [df_eval], feat_mono, seed=seed)
        in4, [ev4] = v9._fit_stage1b_gam(df_fit, y_fit, g_fit, [df_eval], feat_spline)
        Z_in = np.column_stack([in1, in2, in3, in4])
        Z_ev = np.column_stack([ev1, ev2, ev3, ev4])
        _, [ens_ev], _ = v9._fit_nonneg_logit_stacker(Z_in, y_fit, [Z_ev], l2_reg=0.8)
        return ev1, ens_ev

    y = bm["label_clinvar_1star"].astype(int).to_numpy()
    g = bm["spatial_component_id"].astype(str).to_numpy()
    folds = bm["cv_fold_5"].astype(int).to_numpy()
    n_p = int((y == 1).sum())
    n_b = int((y == 0).sum())

    pred_base = np.zeros(len(y), dtype=bool)
    pred_ens = np.zeros(len(y), dtype=bool)
    oof_base_check = np.zeros(len(y), dtype=float)
    oof_ens_check = np.zeros(len(y), dtype=float)
    per_fold_base = []
    per_fold_ens = []

    for f in range(5):
        tr = np.flatnonzero(folds != f)
        te = np.flatnonzero(folds == f)
        assert not set(g[tr]).intersection(g[te]), "Outer fold group leakage!"
        df_tr = bm.iloc[tr].reset_index(drop=True)
        df_te = bm.iloc[te].reset_index(drop=True)
        y_tr, g_tr = y[tr], g[tr]
        y_te = y[te]
        te_groups = sorted(set(g[te].tolist()))
        tr_groups = sorted(set(g_tr.tolist()))

        # Outer models trained on df_tr, predicting df_te
        te_base, te_ens = _fit_and_predict(df_tr, y_tr, g_tr, df_te, seed=42 + f)
        oof_base_check[te] = te_base
        oof_ens_check[te] = te_ens

        # Strict inner-nested OOF inside df_tr (every step including stacker fit on itr only)
        in_base = np.zeros(len(y_tr), dtype=float)
        in_ens = np.zeros(len(y_tr), dtype=float)
        if inner_mode == "sgkf4":
            splits = list(StratifiedGroupKFold(n_splits=4).split(np.zeros(len(y_tr)), y_tr, g_tr))
        elif inner_mode == "predefined4":
            tr_folds = folds[tr]
            splits = [(np.flatnonzero(tr_folds != sf), np.flatnonzero(tr_folds == sf)) for sf in sorted(np.unique(tr_folds))]
        else:
            raise ValueError(f"Unknown inner_mode: {inner_mode}")

        for itr, iva in splits:
            assert not set(g_tr[itr]).intersection(g_tr[iva]), "Inner fold group leakage!"
            b_va, e_va = _fit_and_predict(df_tr.iloc[itr], y_tr[itr], g_tr[itr], df_tr.iloc[iva], seed=42 + f)
            in_base[iva] = b_va
            in_ens[iva] = e_va

        for lbl, in_s, te_s, out_pred, fold_list in [
            ("Baseline integrative model", in_base, te_base, pred_base, per_fold_base),
            ("Integrative ensemble", in_ens, te_ens, pred_ens, per_fold_ens),
        ]:
            b_tr = np.sort(in_s[y_tr == 0])
            k_fp = int(np.floor((1.0 - target_spec) * len(b_tr)))
            thr = float(b_tr[-(k_fp + 1)]) if k_fp > 0 else float(b_tr[-1])
            p_f = te_s > thr
            out_pred[te] = p_f
            tp_f = int((p_f & (y_te == 1)).sum())
            fp_f = int((p_f & (y_te == 0)).sum())
            tn_f = int(((~p_f) & (y_te == 0)).sum())
            fn_f = int(((~p_f) & (y_te == 1)).sum())
            fold_list.append({
                "outer_fold": f,
                "n_train": int(len(tr)),
                "n_test": int(len(te)),
                "n_train_groups": len(tr_groups),
                "n_test_groups": len(te_groups),
                "test_group_ids": te_groups,
                "k_fp_train_allowed": k_fp,
                "threshold": round(thr, 6),
                "tp": tp_f,
                "fp": fp_f,
                "tn": tn_f,
                "fn": fn_f,
            })

    def _summarize(pr: np.ndarray, fold_list: list[dict]) -> dict:
        tp = int((pr & (y == 1)).sum())
        fp = int((pr & (y == 0)).sum())
        ppv_pct, lo_pct, hi_pct = katz_ppv_ci(tp, n_p, fp, n_b, prior=prior)
        return {
            "tp": tp,
            "fp": fp,
            "tp_fp": f"{tp}/{fp}",
            "sens_pct": round(100.0 * tp / n_p, 1),
            "spec_pct": round(100.0 * (1.0 - fp / n_b), 1),
            "ppv_prior_0p0441_pct": ppv_pct,
            "ppv_ci95_lo_pct": lo_pct,
            "ppv_ci95_hi_pct": hi_pct,
            "per_fold": fold_list,
        }

    return {
        "inner_mode": inner_mode,
        "Baseline integrative model": _summarize(pred_base, per_fold_base),
        "Integrative ensemble": _summarize(pred_ens, per_fold_ens),
        "_oof_base": oof_base_check,
        "_oof_ens": oof_ens_check,
    }


def make_strict_union_folds(bm: pd.DataFrame, radius_aa: int) -> tuple[int, np.ndarray, np.ndarray]:
    """Union original 86 spatial components with |delta_aa| <= radius_aa and assign 5 balanced folds."""
    aa_bm = bm["aa_pos"].astype(int).to_numpy()
    cl_bm = bm["spatial_component_id"].astype(str).to_numpy()
    y_bm = bm["label_clinvar_1star"].astype(int).to_numpy()
    n = len(aa_bm)
    parent = list(range(n))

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
        if sp in by_sp:
            union(i, by_sp[sp])
        else:
            by_sp[sp] = i

    order_aa = np.argsort(aa_bm)
    for i in range(1, n):
        a, b = int(order_aa[i - 1]), int(order_aa[i])
        if aa_bm[b] - aa_bm[a] <= radius_aa:
            union(a, b)

    roots = [find(i) for i in range(n)]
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
    folds = np.array([c_to_fold[c] for c in comp], dtype=int)

    # Assert zero cross-fold pairs within radius_aa or within the same original component
    for i in range(n):
        for j in range(i + 1, n):
            if folds[i] != folds[j]:
                assert cl_bm[i] != cl_bm[j], f"Original component split across coarse folds: {cl_bm[i]}"
                assert abs(int(aa_bm[i]) - int(aa_bm[j])) > radius_aa, (
                    f"Pair within {radius_aa} AA split across folds: {aa_bm[i]} vs {aa_bm[j]}"
                )
    return n_comp, comp, folds


def run_column_drop_ensemble_oof(bm: pd.DataFrame, drop_cols: set[str]) -> np.ndarray:
    """Physical column-drop full-ensemble CV verifying equivalence to column-zeroing ablation."""
    y = bm["label_clinvar_1star"].astype(int).to_numpy()
    g = bm["spatial_component_id"].astype(str).to_numpy()
    folds = bm["cv_fold_5"].astype(int).to_numpy()

    cols_l1 = [c for c in [v9.STRUCT_COL, "s2_1_loco_oe_depletion", "ext_alphamissense"] if c not in drop_cols]
    cols_l2 = [c for c in [v9.STRUCT_COL, "s2_1_loco_oe_depletion", "ext_revel", "ext_bayesdel_noaf", "ext_esm1b_neg"] if c not in drop_cols]
    mono_pairs = [(c, cst) for c, cst in zip(v9.MONOTONIC_FEATURES, v9.MONOTONIC_CST) if c not in drop_cols]
    feat_mono = [c for c, _ in mono_pairs]
    mono_cst = [cst for _, cst in mono_pairs]
    feat_spline = [c for c in v9.SPLINE_CORE_FEATURES if c not in drop_cols]

    def _build_gam_drop(df_in: pd.DataFrame, fit_objs: dict | None = None) -> tuple[np.ndarray, dict]:
        X_core = df_in[feat_spline].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        dom = df_in[["dom_tail", "dom_motor", "dom_stalk", "dom_linker"]].to_numpy(dtype=np.float64)
        if fit_objs is None:
            imp = SimpleImputer(strategy="median")
            sc = StandardScaler()
            sp = SplineTransformer(n_knots=4, degree=2, include_bias=False)
            X_sc = sc.fit_transform(imp.fit_transform(X_core))
            X_sp = sp.fit_transform(X_sc)
            fit_objs = {"imp": imp, "sc": sc, "sp": sp}
        else:
            X_sc = fit_objs["sc"].transform(fit_objs["imp"].transform(X_core))
            X_sp = fit_objs["sp"].transform(X_sc)
        idx_map = {c: idx for idx, c in enumerate(feat_spline)}
        inter_cols = []
        if v9.STRUCT_COL in idx_map:
            i_s = idx_map[v9.STRUCT_COL]
            inter_cols.extend([dom[:, 0] * X_sc[:, i_s], dom[:, 1] * X_sc[:, i_s], dom[:, 2] * X_sc[:, i_s]])
        if "s2_1_loco_oe_depletion" in idx_map:
            inter_cols.append(dom[:, 0] * X_sc[:, idx_map["s2_1_loco_oe_depletion"]])
        if "ext_alphamissense" in idx_map:
            inter_cols.append(dom[:, 0] * X_sc[:, idx_map["ext_alphamissense"]])
        inter_cols.append(dom)
        return np.hstack([X_sp, np.column_stack(inter_cols)]), fit_objs

    oof_ens = np.zeros(len(bm), dtype=np.float64)
    for f in range(5):
        tr = np.flatnonzero(folds != f)
        te = np.flatnonzero(folds == f)
        df_tr, df_te = bm.iloc[tr], bm.iloc[te]
        y_tr, g_tr = y[tr], g[tr]

        in1, [te1] = v9._fit_logistic_learner(df_tr, y_tr, g_tr, [df_te], cols_l1, C=0.5)
        in2, [te2] = v9._fit_logistic_learner(df_tr, y_tr, g_tr, [df_te], cols_l2, C=0.5)

        # HGB with physically dropped columns & aligned monotonic constraints
        X_tr_h = df_tr[feat_mono].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        X_te_h = df_te[feat_mono].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        inner_raw = np.zeros(len(y_tr), dtype=np.float64)
        for itr, iva in StratifiedGroupKFold(n_splits=4).split(X_tr_h, y_tr, g_tr):
            clf = HistGradientBoostingClassifier(
                max_iter=80, learning_rate=0.05, max_depth=3, max_leaf_nodes=6,
                min_samples_leaf=15, l2_regularization=6.0, monotonic_cst=mono_cst, random_state=42 + f,
            )
            clf.fit(X_tr_h[itr], y_tr[itr])
            inner_raw[iva] = np.clip(clf.predict_proba(X_tr_h[iva])[:, 1], 1e-6, 1.0 - 1e-6)
        cal = v9._make_lr(C=1.0, max_iter=1000).fit(logit(inner_raw).reshape(-1, 1), y_tr)
        in3 = cal.predict_proba(logit(inner_raw).reshape(-1, 1))[:, 1]
        clf_full = HistGradientBoostingClassifier(
            max_iter=80, learning_rate=0.05, max_depth=3, max_leaf_nodes=6,
            min_samples_leaf=15, l2_regularization=6.0, monotonic_cst=mono_cst, random_state=42 + f,
        ).fit(X_tr_h, y_tr)
        te3 = cal.predict_proba(logit(np.clip(clf_full.predict_proba(X_te_h)[:, 1], 1e-6, 1.0 - 1e-6)).reshape(-1, 1))[:, 1]

        # GAM with physically dropped columns & aligned interaction columns
        in4 = np.zeros(len(y_tr), dtype=np.float64)
        for itr, iva in StratifiedGroupKFold(n_splits=4).split(np.zeros(len(y_tr)), y_tr, g_tr):
            X_itr, objs = _build_gam_drop(df_tr.iloc[itr], None)
            X_iva, _ = _build_gam_drop(df_tr.iloc[iva], objs)
            in4[iva] = v9._make_lr(C=0.20, max_iter=1000).fit(X_itr, y_tr[itr]).predict_proba(X_iva)[:, 1]
        X_tr_g, objs_full = _build_gam_drop(df_tr, None)
        X_te_g, _ = _build_gam_drop(df_te, objs_full)
        te4 = v9._make_lr(C=0.20, max_iter=1000).fit(X_tr_g, y_tr).predict_proba(X_te_g)[:, 1]

        Z_in = np.column_stack([in1, in2, in3, in4])
        Z_te = np.column_stack([te1, te2, te3, te4])
        _, [ens_te], _ = v9._fit_nonneg_logit_stacker(Z_in, y_tr, [Z_te], l2_reg=0.8)
        oof_ens[te] = ens_te
    return oof_ens


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute native Option A / Stage 50 verification checks directly from the review archive.")
    ap.add_argument("--archive-dir", type=Path, default=DEFAULT_ARCHIVE_DIR, help="Unpacked Complete Review Archive directory (auto-detected when run from 04_Reproducible_Code_CC_BY_NC_4_0/).")
    ap.add_argument("--archive-zip", type=Path, default=None, help="Path to Complete Review Archive ZIP (overrides --archive-dir).")
    ap.add_argument("--out-json", type=Path, default=OUT_JSON, help="Output JSON summary path.")
    args = ap.parse_args()

    archive_dir = args.archive_dir
    archive_zip = args.archive_zip
    if archive_zip is not None:
        archive_dir = None
    elif archive_dir is None:
        archive_zip = ARCHIVE_ZIP

    if archive_dir is not None:
        def _find(suffix: str) -> Path:
            hits = sorted(p for p in archive_dir.rglob("*") if p.is_file() and p.as_posix().endswith(suffix))
            if not hits:
                raise FileNotFoundError(f"Missing {suffix} under {archive_dir}")
            return hits[0]

        master = pd.read_csv(_find("Table_Full_Frozen_Master_Evaluation_v3.csv.gz"), compression="gzip", low_memory=False)
        s10b = pd.read_csv(_find("Table_S10B_PerVariant_Phenotype_Curation_Provenance.csv"))
        s2c = pd.read_csv(_find("Table_S2C_Native_Experimental_Contacts_Provenance.csv"))
        s17 = pd.read_csv(_find("Table_S17_v6_Marzo2019_Yeast_Dynein_Validation.csv"))
        s2_cal = pd.read_csv(_find("Table_S2_MultiMethod_Calibration_Matrix.csv"))
        s10_hoang = pd.read_csv(_find("Table_S10_Hoang2017_Human_Motility_Benchmark_Split.csv"))
        s11_marzo = pd.read_csv(_find("Table_S11_Marzo2019_Yeast_DYN1_Cleaned_n14.csv"))
        all4386 = pd.read_csv(_find("all_missense_4386_v9.csv.gz"), compression="gzip", low_memory=False)
        v2v3_df = pd.read_csv(_find("gnomad_v2_v3_benign_membership.csv"))
    else:
        with zipfile.ZipFile(archive_zip, "r") as zf:
            def _read_zip(suffix: str) -> bytes:
                for info in zf.infolist():
                    if info.filename.endswith(suffix):
                        return zf.read(info.filename)
                raise FileNotFoundError(f"Missing {suffix} in {archive_zip}")

            master = pd.read_csv(io.BytesIO(_read_zip("Table_Full_Frozen_Master_Evaluation_v3.csv.gz")), compression="gzip", low_memory=False)
            s10b = pd.read_csv(io.BytesIO(_read_zip("Table_S10B_PerVariant_Phenotype_Curation_Provenance.csv")))
            s2c = pd.read_csv(io.BytesIO(_read_zip("Table_S2C_Native_Experimental_Contacts_Provenance.csv")))
            s17 = pd.read_csv(io.BytesIO(_read_zip("Table_S17_v6_Marzo2019_Yeast_Dynein_Validation.csv")))
            s2_cal = pd.read_csv(io.BytesIO(_read_zip("Table_S2_MultiMethod_Calibration_Matrix.csv")))
            s10_hoang = pd.read_csv(io.BytesIO(_read_zip("Table_S10_Hoang2017_Human_Motility_Benchmark_Split.csv")))
            s11_marzo = pd.read_csv(io.BytesIO(_read_zip("Table_S11_Marzo2019_Yeast_DYN1_Cleaned_n14.csv")))
            all4386 = pd.read_csv(io.BytesIO(_read_zip("all_missense_4386_v9.csv.gz")), compression="gzip", low_memory=False)
            v2v3_df = pd.read_csv(io.BytesIO(_read_zip("gnomad_v2_v3_benign_membership.csv")))

    all_ms = v9._enrich_features(master.loc[master["is_coding_missense"] == 1].copy().reset_index(drop=True))
    bm = all_ms.loc[all_ms["label_clinvar_1star"].isin([0, 1])].copy().reset_index(drop=True)
    y = bm["label_clinvar_1star"].astype(int).to_numpy()
    g = bm["spatial_component_id"].astype(str).to_numpy()

    with threadpool_limits(limits=1):
        # 1. Determinism check across ALL 4,378 scored alleles + Full-ensemble feature-block ablation
        oof_full_1, _, all_out_1 = v9.run_integrative_cv(bm, all_ms, v9.STRUCT_COL)
        oof_full_2, _, all_out_2 = v9.run_integrative_cv(bm, all_ms, v9.STRUCT_COL)
        scored_mask = all_out_1["stage1c_oof_stacker"].notna()
        det_all4378 = float((all_out_1.loc[scored_mask, "stage1c_oof_stacker"] - all_out_2.loc[scored_mask, "stage1c_oof_stacker"]).abs().max())
        assert det_all4378 == 0.0, f"4,378 determinism drift: {det_all4378}"
        assert roc_auc_score(y, oof_full_1["stage1c_oof_stacker"]) >= 0.985, "Unexpected ensemble AUROC drop!"

        struct_5 = [
            v9.STRUCT_COL,
            "s1_burial_packing_3d",
            "s5_catalytic_powerstroke_3d",
            "s6_dda_transport_3d",
            "s7_lis1_cortical_3d",
        ]
        loco_1 = ["s2_1_loco_oe_depletion"]

        ablation_oofs = {"full": oof_full_1["stage1c_oof_stacker"].to_numpy()}
        for tag, zero_cols in [
            ("no_struct", struct_5),
            ("no_loco", loco_1),
            ("no_both", struct_5 + loco_1),
        ]:
            bm_z = bm.copy()
            ms_z = all_ms.copy()
            for col in zero_cols:
                bm_z[col] = 0.0
                ms_z[col] = 0.0
            oof_z, _, _ = v9.run_integrative_cv(bm_z, ms_z, v9.STRUCT_COL)
            ablation_oofs[tag] = oof_z["stage1c_oof_stacker"].to_numpy()

        est_ab, boot_ab, _ = v9.paired_cluster_bootstrap_auroc(y, g, ablation_oofs, n_boot=20000, seed=20261218)
        ablation_res = {}
        for tag in ("full", "no_struct", "no_loco", "no_both"):
            arr = ablation_oofs[tag]
            entry = {
                "auroc": round(float(est_ab[tag]), 5),
                "logloss": round(float(log_loss(y, arr)), 5),
                "brier": round(float(brier_score_loss(y, arr)), 5),
            }
            if tag != "full":
                diff_b = boot_ab["full"] - boot_ab[tag]
                entry["delta_full_minus_ablated"] = round(float(est_ab["full"] - est_ab[tag]), 5)
                entry["ci95_lo"] = round(float(np.quantile(diff_b, 0.025)), 5)
                entry["ci95_hi"] = round(float(np.quantile(diff_b, 0.975)), 5)
            ablation_res[tag] = entry

        # Physical column-drop verification of full-ensemble ablation (Minor 5)
        col_drop_oofs = {"full": oof_full_1["stage1c_oof_stacker"].to_numpy()}
        for tag, drop_set in [
            ("no_struct", set(struct_5)),
            ("no_loco", set(loco_1)),
            ("no_both", set(struct_5 + loco_1)),
        ]:
            col_drop_oofs[tag] = run_column_drop_ensemble_oof(bm, drop_set)
        est_cd, boot_cd, _ = v9.paired_cluster_bootstrap_auroc(y, g, col_drop_oofs, n_boot=20000, seed=20261218)
        col_drop_ablation_res = {}
        for tag in ("no_struct", "no_loco", "no_both"):
            arr = col_drop_oofs[tag]
            diff_b = boot_cd["full"] - boot_cd[tag]
            col_drop_ablation_res[tag] = {
                "auroc": round(float(est_cd[tag]), 5),
                "logloss": round(float(log_loss(y, arr)), 5),
                "brier": round(float(brier_score_loss(y, arr)), 5),
                "delta_full_minus_ablated": round(float(est_cd["full"] - est_cd[tag]), 5),
                "ci95_lo": round(float(np.quantile(diff_b, 0.025)), 5),
                "ci95_hi": round(float(np.quantile(diff_b, 0.975)), 5),
                "max_abs_diff_vs_zeroing": round(float(np.max(np.abs(arr - ablation_oofs[tag]))), 6),
                "auroc_diff_vs_zeroing": round(float(est_cd[tag] - est_ab[tag]), 6),
            }

        # Coarse-window (15-AA and 30-AA spatial-union) 5-fold CV for Baseline & Integrative ensemble (Major 3)
        coarse_window_cv = {}
        for radius_aa in (15, 30):
            n_c, comp_c, folds_c = make_strict_union_folds(bm, radius_aa)
            bm_c = bm.copy()
            bm_c["spatial_component_id"] = [f"UNION{radius_aa}AA_{c:03d}" for c in comp_c]
            bm_c["cv_fold_5"] = folds_c
            oof_c, _, _ = v9.run_integrative_cv(bm_c, all_ms, v9.STRUCT_COL)
            g_c = bm_c["spatial_component_id"].to_numpy()
            vecs_c = {
                "AlphaMissense": bm_c["ext_alphamissense"].to_numpy(dtype=float),
                "REVEL": bm_c["ext_revel"].to_numpy(dtype=float),
                "Baseline": oof_c["stage0_t1a_loco_am"].to_numpy(dtype=float),
                "Ensemble": oof_c["stage1c_oof_stacker"].to_numpy(dtype=float),
            }
            est_c, boot_c, n_valid_c = v9.paired_cluster_bootstrap_auroc(y, g_c, vecs_c, n_boot=20000, seed=20261218)
            models_out = {}
            for m_lbl in ("AlphaMissense", "REVEL", "Baseline", "Ensemble"):
                arr_m = vecs_c[m_lbl]
                ci_lo, ci_hi = np.quantile(boot_c[m_lbl], [0.025, 0.975])
                m_entry = {
                    "auroc": round(float(est_c[m_lbl]), 4),
                    "auroc_ci95_lo": round(float(ci_lo), 4),
                    "auroc_ci95_hi": round(float(ci_hi), 4),
                    "ap": round(float(average_precision_score(y, arr_m)), 4),
                }
                if m_lbl in ("Baseline", "Ensemble"):
                    m_entry["logloss"] = round(float(log_loss(y, np.clip(arr_m, 1e-15, 1.0 - 1e-15))), 4)
                    m_entry["brier"] = round(float(brier_score_loss(y, arr_m)), 4)
                models_out[m_lbl] = m_entry
            contrasts_out = {}
            for test_m, ref_m in [
                ("Ensemble", "AlphaMissense"),
                ("Ensemble", "REVEL"),
                ("Ensemble", "Baseline"),
                ("Baseline", "AlphaMissense"),
                ("Baseline", "REVEL"),
            ]:
                d_b = boot_c[test_m] - boot_c[ref_m]
                lo_d, hi_d = np.quantile(d_b, [0.025, 0.975])
                contrasts_out[f"{test_m}_minus_{ref_m}"] = {
                    "delta": round(float(est_c[test_m] - est_c[ref_m]), 4),
                    "ci95_lo": round(float(lo_d), 4),
                    "ci95_hi": round(float(hi_d), 4),
                }
            coarse_window_cv[f"union_{radius_aa}aa"] = {
                "radius_aa": radius_aa,
                "n_components": int(n_c),
                "valid_resamples": int(n_valid_c),
                "models": models_out,
                "contrasts": contrasts_out,
            }

        # Component-level Brier and Log-Loss wins (ensemble vs baseline)
        b_comp = pd.DataFrame({
            "g": g,
            "y": y,
            "s0": oof_full_1["stage0_t1a_loco_am"].to_numpy(),
            "s1c": oof_full_1["stage1c_oof_stacker"].to_numpy(),
        })
        ll_wins = br_wins = 0
        for _, grp in b_comp.groupby("g"):
            yg = grp["y"].to_numpy()
            if log_loss(yg, grp["s1c"].to_numpy(), labels=[0, 1]) < log_loss(yg, grp["s0"].to_numpy(), labels=[0, 1]):
                ll_wins += 1
            if brier_score_loss(yg, grp["s1c"].to_numpy()) < brier_score_loss(yg, grp["s0"].to_numpy()):
                br_wins += 1

        # 2. True strict nested CV operating points (SGKF-4 primary + Predefined-4 sensitivity) + Table 2 rows + ALL 11 CV-PPV CIs
        op_am = cv_high_spec_fixed_scores(bm, "ext_alphamissense")
        op_rev = cv_high_spec_fixed_scores(bm, "ext_revel")
        assert op_am["tp"] > 80 and op_rev["tp"] > 50  # dynamic v9.5.0 operating points on n=368

        def _cluster_boot_ppv_ci(pred_bool: np.ndarray, y_vec: np.ndarray, g_vec: np.ndarray, prior: float = 0.0441, n_boot: int = 20000, seed: int = 20261224) -> dict:
            ug = np.unique(g_vec)
            K = len(ug)
            tp_c = np.array([int(((pred_bool) & (y_vec == 1) & (g_vec == u)).sum()) for u in ug], dtype=np.int32)
            fp_c = np.array([int(((pred_bool) & (y_vec == 0) & (g_vec == u)).sum()) for u in ug], dtype=np.int32)
            p_c = np.array([int(((y_vec == 1) & (g_vec == u)).sum()) for u in ug], dtype=np.int32)
            b_c = np.array([int(((y_vec == 0) & (g_vec == u)).sum()) for u in ug], dtype=np.int32)
            rng_p = np.random.default_rng(seed)
            w = rng_p.multinomial(K, np.full(K, 1.0 / K), size=n_boot)
            tp_b = w @ tp_c
            fp_b = w @ fp_c
            pt_b = w @ p_c
            bt_b = w @ b_c
            ok = (pt_b > 0) & (bt_b > 0)
            zero_fp_pct = round(100.0 * float((fp_b[ok] == 0).mean()), 1)
            sens_b = tp_b[ok] / pt_b[ok]
            fpr_b = fp_b[ok] / bt_b[ok]
            po = prior / (1.0 - prior)
            with np.errstate(divide="ignore", invalid="ignore"):
                lr_b = np.where(fpr_b > 0, sens_b / fpr_b, np.inf)
                ppv_b = np.where(np.isfinite(lr_b), (po * lr_b) / (1.0 + po * lr_b), 1.0)
            lo_p, hi_p = np.quantile(ppv_b, [0.025, 0.975])
            return {"cluster_ci95_lo_pct": round(100.0 * float(lo_p), 1), "cluster_ci95_hi_pct": round(100.0 * float(hi_p), 1), "zero_fp_draw_pct": zero_fp_pct}

        # Compute exact Katz & 86-group cluster-bootstrap 95% CIs for all 9 non-integrative Table 2 rows from CSV/archive
        if archive_dir is not None:
            t2_seed_df = pd.read_csv(_find("Table2_DYNC1H1_Missense_Benchmark_and_HighSpec_PPV.csv"))
        else:
            with zipfile.ZipFile(archive_zip, "r") as zf_t2:
                t2_seed_df = pd.read_csv(io.BytesIO(zf_t2.read([n for n in zf_t2.namelist() if n.endswith("Table2_DYNC1H1_Missense_Benchmark_and_HighSpec_PPV.csv")][0])))
        table2_all11_cv_ppv_cis = {}
        for _, r_t2 in t2_seed_df.iterrows():
            pname_t2 = str(r_t2["predictor"]).replace("(5-fold OOF; research)", "(5-fold OOF)")
            if pname_t2.startswith(("Integrative ensemble", "Baseline integrative model")):
                continue
            tp_s, fp_s = [int(x) for x in str(r_t2["oof_nom99_tp_fp"]).split("/")]
            ppv_k, lo_k, hi_k = katz_ppv_ci(tp_s, int((y == 1).sum()), fp_s, int((y == 0).sum()), prior=0.0441)
            entry_t2 = {"tp": tp_s, "fp": fp_s, "katz_ppv_pct": ppv_k, "katz_ci95_lo_pct": lo_k, "katz_ci95_hi_pct": hi_k}
            col_map_t2 = {
                "AlphaMissense (standalone, AF-free)": "ext_alphamissense",
                "REVEL (standalone, AF-free)": "ext_revel",
                "BayesDel-noAF (standalone, AF-free)": "ext_bayesdel_noaf",
                "MPC (regional constraint, AF-free)": "ext_mpc",
                "ESM1b (standalone, AF-free)": "ext_esm1b_neg",
                "ESM1b (protein language model, AF-free)": "ext_esm1b_neg",
            }
            if pname_t2 in col_map_t2 and col_map_t2[pname_t2] in bm.columns:
                sc_c = bm[col_map_t2[pname_t2]].to_numpy(dtype=np.float64)
                pr_c = np.zeros(len(y), dtype=bool)
                f_arr = bm["cv_fold_5"].astype(int).to_numpy()
                for ff in sorted(np.unique(f_arr)):
                    tr_f, te_f = f_arr != ff, f_arr == ff
                    b_tr_f = np.sort(sc_c[tr_f & (y == 0)])
                    k_f = int(np.floor(0.01 * len(b_tr_f)))
                    thr_f = float(b_tr_f[-(k_f + 1)]) if k_f > 0 else float(b_tr_f[-1])
                    pr_c[te_f] = sc_c[te_f] > thr_f
                entry_t2.update(_cluster_boot_ppv_ci(pr_c, y, g))
            table2_all11_cv_ppv_cis[pname_t2] = entry_t2

        nested_sgkf4 = run_strict_nested_integrative_thresholds(bm, inner_mode="sgkf4")
        nested_predef4 = run_strict_nested_integrative_thresholds(bm, inner_mode="predefined4")
        # Verify outer OOF scores match run_integrative_cv bit-identically
        assert float(np.max(np.abs(nested_sgkf4["_oof_base"] - oof_full_1["stage0_t1a_loco_am"].to_numpy()))) < 1e-12
        assert float(np.max(np.abs(nested_sgkf4["_oof_ens"] - oof_full_1["stage1c_oof_stacker"].to_numpy()))) < 1e-12
        for ik_name, sk_name in [("Integrative ensemble (5-fold OOF)", "Integrative ensemble"), ("Baseline integrative model (5-fold OOF)", "Baseline integrative model")]:
            nk = nested_sgkf4[sk_name]
            table2_all11_cv_ppv_cis[ik_name] = {
                "tp": nk["tp"], "fp": nk["fp"],
                "katz_ppv_pct": nk["ppv_prior_0p0441_pct"],
                "katz_ci95_lo_pct": nk["ppv_ci95_lo_pct"],
                "katz_ci95_hi_pct": nk["ppv_ci95_hi_pct"],
            }

        # 2b. Baseline C-tuning & OOF calibration audit (M1: fair Baseline C sweep + inner-CV C + Platt + CITL/slope)
        def _cal_slope_intercept(y_true: np.ndarray, p_pred: np.ndarray) -> dict:
            pc = np.clip(p_pred, 1e-6, 1.0 - 1e-6)
            lp = logit(pc)
            # Calibration slope & intercept via unregularized logistic regression on logit(p)
            clf_s = v9._make_lr(C=1e6, max_iter=1000).fit(lp.reshape(-1, 1), y_true)
            slope = float(clf_s.coef_[0, 0])
            inter = float(clf_s.intercept_[0])
            # Calibration-in-the-large (intercept with slope fixed at 1): solve sum(sigmoid(a + lp)) = sum(y)
            from scipy.optimize import brentq
            from scipy.special import expit
            citl = float(brentq(lambda a: float(expit(a + lp).sum() - y_true.sum()), -15.0, 15.0))
            return {"cal_intercept_citl": round(citl, 4), "cal_slope": round(slope, 4), "cal_lr_intercept": round(inter, 4)}

        m_ac0_cal = bm["gnomad_ac"].fillna(0).astype(int).to_numpy() == 0
        m_2s_cal = bm["clinvar_stars"].fillna(0).astype(int).to_numpy() >= 2
        prob_models_cal = {
            "Baseline integrative model": oof_full_1["stage0_t1a_loco_am"].to_numpy(),
            "Multi-predictor logistic model": oof_full_1["logistic_2_revel_bd_esm"].to_numpy(),
            "Monotone gradient boosting": oof_full_1["stage1a_monotonic_hgb"].to_numpy(),
            "Domain-interaction spline model": oof_full_1["stage1b_spline_gam"].to_numpy(),
            "Integrative ensemble": oof_full_1["stage1c_oof_stacker"].to_numpy(),
        }
        oof_calibration_metrics = {}
        for sub_k, sub_m in [("all", np.ones(len(y), dtype=bool)), ("AC0", m_ac0_cal), ("2star", m_2s_cal)]:
            oof_calibration_metrics[sub_k] = {
                m_name: _cal_slope_intercept(y[sub_m], p_arr[sub_m])
                for m_name, p_arr in prob_models_cal.items()
            }

        cols_base3 = [v9.STRUCT_COL, "s2_1_loco_oe_depletion", "ext_alphamissense"]
        f_bm = bm["cv_fold_5"].astype(int).to_numpy()
        p_ens_ref = oof_full_1["stage1c_oof_stacker"].to_numpy()
        ug_86 = np.unique(g)
        g86_masks = [g == u for u in ug_86]
        ens_g_ll = np.array([log_loss(y[m], np.clip(p_ens_ref[m], 1e-15, 1.0 - 1e-15), labels=[0, 1]) for m in g86_masks])
        rng_ll = np.random.default_rng(20261218)
        w_ll = rng_ll.multinomial(len(ug_86), np.full(len(ug_86), 1.0 / len(ug_86)), size=20000)
        g86_n = np.array([int(m.sum()) for m in g86_masks], dtype=float)
        n_tot_ll = w_ll @ g86_n

        def _eval_base_vs_ens(p_base_vec: np.ndarray, label_c: str) -> dict:
            pb = np.clip(p_base_vec, 1e-15, 1.0 - 1e-15)
            pe = np.clip(p_ens_ref, 1e-15, 1.0 - 1e-15)
            base_g_ll = np.array([log_loss(y[m], pb[m], labels=[0, 1]) for m in g86_masks])
            wins = int((ens_g_ll < base_g_ll).sum())
            w_stat, w_p = wilcoxon(ens_g_ll - base_g_ll)
            # Paired 20,000-group cluster bootstrap for allele-level delta LogLoss & delta Brier (Ens - Base)
            ll_diff_g = np.array([
                float((-(y[m] * np.log(pe[m]) + (1 - y[m]) * np.log(1 - pe[m])) + (y[m] * np.log(pb[m]) + (1 - y[m]) * np.log(1 - pb[m]))).sum())
                for m in g86_masks
            ])
            br_diff_g = np.array([float((((y[m] - pe[m]) ** 2) - ((y[m] - pb[m]) ** 2)).sum()) for m in g86_masks])
            dll_b = (w_ll @ ll_diff_g) / n_tot_ll
            dbr_b = (w_ll @ br_diff_g) / n_tot_ll
            cal_d = _cal_slope_intercept(y, pb)
            return {
                "label": label_c,
                "auroc": round(float(roc_auc_score(y, pb)), 4),
                "ap": round(float(average_precision_score(y, pb)), 4),
                "logloss": round(float(log_loss(y, pb)), 4),
                "brier": round(float(brier_score_loss(y, pb)), 4),
                "cal_slope": cal_d["cal_slope"],
                "cal_intercept_citl": cal_d["cal_intercept_citl"],
                "ens_group_ll_wins_of_86": wins,
                "wilcoxon_p": round(float(w_p), 5),
                "delta_ll_ens_minus_base": round(float(log_loss(y, pe) - log_loss(y, pb)), 4),
                "delta_ll_ci95_lo": round(float(np.quantile(dll_b, 0.025)), 4),
                "delta_ll_ci95_hi": round(float(np.quantile(dll_b, 0.975)), 4),
                "delta_brier_ens_minus_base": round(float(brier_score_loss(y, pe) - brier_score_loss(y, pb)), 4),
                "delta_brier_ci95_lo": round(float(np.quantile(dbr_b, 0.025)), 4),
                "delta_brier_ci95_hi": round(float(np.quantile(dbr_b, 0.975)), 4),
            }

        c_sweep_results = []
        p_base_c2 = None
        for c_val in (0.5, 1.0, 2.0, 5.0):
            oof_c_vec = np.zeros(len(y), dtype=float)
            for ff in range(5):
                tr_f, te_f = f_bm != ff, f_bm == ff
                _, [p_te] = v9._fit_logistic_learner(bm.iloc[tr_f], y[tr_f], g[tr_f], [bm.iloc[te_f]], cols_base3, C=c_val)
                oof_c_vec[te_f] = p_te
            if c_val == 2.0:
                p_base_c2 = oof_c_vec.copy()
            c_sweep_results.append(_eval_base_vs_ens(oof_c_vec, f"C={c_val}"))

        # Nested inner-CV C selection over [0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0] minimizing inner OOF log loss
        c_grid_inner = [0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0]
        oof_inner_c = np.zeros(len(y), dtype=float)
        selected_cs = []
        for ff in range(5):
            tr_f, te_f = f_bm != ff, f_bm == ff
            best_c, best_ll_in = 0.5, float("inf")
            for cv_cand in c_grid_inner:
                in_p, _ = v9._fit_logistic_learner(bm.iloc[tr_f], y[tr_f], g[tr_f], [bm.iloc[te_f]], cols_base3, C=cv_cand)
                ll_in = float(log_loss(y[tr_f], np.clip(in_p, 1e-15, 1.0 - 1e-15)))
                if ll_in < best_ll_in:
                    best_ll_in, best_c = ll_in, cv_cand
            selected_cs.append(best_c)
            _, [p_te] = v9._fit_logistic_learner(bm.iloc[tr_f], y[tr_f], g[tr_f], [bm.iloc[te_f]], cols_base3, C=best_c)
            oof_inner_c[te_f] = p_te
        inner_c_res = _eval_base_vs_ens(oof_inner_c, "inner_CV_tuned_C")
        inner_c_res["selected_C_per_fold"] = selected_cs

        # 5-fold Platt recalibration of Baseline C=0.5 (strictly out-of-fold)
        oof_platt_base = np.zeros(len(y), dtype=float)
        for ff in range(5):
            tr_f, te_f = f_bm != ff, f_bm == ff
            in_b0, [te_b0] = v9._fit_logistic_learner(bm.iloc[tr_f], y[tr_f], g[tr_f], [bm.iloc[te_f]], cols_base3, C=0.5)
            pl_clf = v9._make_lr(C=1e6, max_iter=1000).fit(logit(np.clip(in_b0, 1e-6, 1.0 - 1e-6)).reshape(-1, 1), y[tr_f])
            oof_platt_base[te_f] = pl_clf.predict_proba(logit(np.clip(te_b0, 1e-6, 1.0 - 1e-6)).reshape(-1, 1))[:, 1]
        platt_base_res = _eval_base_vs_ens(oof_platt_base, "C=0.5_Platt_recalibrated")

        # Top outlier alleles driving mean LogLoss advantage of Ensemble over Baseline C=2.0
        ll_ens_i = -(y * np.log(np.clip(p_ens_ref, 1e-15, 1 - 1e-15)) + (1 - y) * np.log(np.clip(1 - p_ens_ref, 1e-15, 1 - 1e-15)))
        ll_c2_i = -(y * np.log(np.clip(p_base_c2, 1e-15, 1 - 1e-15)) + (1 - y) * np.log(np.clip(1 - p_base_c2, 1e-15, 1 - 1e-15)))
        ll_gain_i = ll_c2_i - ll_ens_i
        top5_idx = np.argsort(-ll_gain_i)[:5]
        top5_outliers = [
            {
                "hgvs_p": str(bm.iloc[i]["hgvs_p"]),
                "y": int(y[i]),
                "am": round(float(bm.iloc[i]["ext_alphamissense"]), 4),
                "revel": round(float(bm.iloc[i]["ext_revel"]), 4),
                "base_c2_prob": round(float(p_base_c2[i]), 4),
                "ens_prob": round(float(p_ens_ref[i]), 4),
                "ll_gain": round(float(ll_gain_i[i]), 4),
            }
            for i in top5_idx
        ]
        baseline_c_calibration_audit = {
            "oof_calibration_metrics": oof_calibration_metrics,
            "baseline_c_sweep": c_sweep_results,
            "baseline_inner_cv_tuned": inner_c_res,
            "baseline_platt_recalibrated": platt_base_res,
            "top5_outlier_alleles_ens_vs_base_c2": top5_outliers,
            "top5_share_of_total_ll_reduction_pct": round(100.0 * float(ll_gain_i[top5_idx].sum() / max(1e-9, ll_gain_i.sum())), 1),
            "prespecified_ac0_replacement_criterion": {
                "overall_target_auroc": 0.985,
                "ac0_target_auroc": 0.980,
                "ensemble_overall": round(float(roc_auc_score(y, p_ens_ref)), 4),
                "ensemble_ac0": round(float(roc_auc_score(y[m_ac0_cal], p_ens_ref[m_ac0_cal])), 4),
                "baseline_ac0": round(float(roc_auc_score(y[m_ac0_cal], oof_full_1["stage0_t1a_loco_am"].to_numpy()[m_ac0_cal])), 4),
                "ensemble_met_prespecified_criterion": False,
            },
        }

        # Compute full Table 2 rows for Integrative ensemble & Baseline integrative model directly from code
        s_ens = oof_full_1["stage1c_oof_stacker"].to_numpy()
        s_base = oof_full_1["stage0_t1a_loco_am"].to_numpy()
        est_t2, boot_t2, _ = v9.paired_cluster_bootstrap_auroc(
            y, g, {"ensemble": s_ens, "baseline": s_base}, n_boot=20000, seed=20261218
        )
        m_2star = bm["clinvar_stars"].fillna(0).astype(int).to_numpy() >= 2
        m_ac0 = bm["gnomad_ac"].fillna(0).astype(int).to_numpy() == 0
        # v2/v3 absent 25 B stratum: all 141 P + the 25 B controls absent from gnomAD v2.1.1 and v3.1.2
        bm_v23 = bm.merge(v2v3_df[["eval_id", "in_gnomad_v2_1", "in_gnomad_v3_1"]], on="eval_id", how="left")
        in_v2 = bm_v23["in_gnomad_v2_1"].fillna(False).astype(bool).to_numpy()
        in_v3 = bm_v23["in_gnomad_v3_1"].fillna(False).astype(bool).to_numpy()
        m_v23_abs = (y == 1) | ((y == 0) & (~in_v2) & (~in_v3))
        assert int(((y == 0) & (~in_v2) & (~in_v3)).sum()) == 26, "Expected 26 v2/v3-absent benign controls"

        table2_integrative_rows = {}
        for row_name, key, arr, nest_key in [
            ("Integrative ensemble (5-fold OOF)", "ensemble", s_ens, "Integrative ensemble"),
            ("Baseline integrative model (5-fold OOF)", "baseline", s_base, "Baseline integrative model"),
        ]:
            ci_lo, ci_hi = np.quantile(boot_t2[key], [0.025, 0.975])
            is954 = insample_operating_point(y, arr, max_fp=10)
            is991 = insample_operating_point(y, arr, max_fp=2)
            oof_p = nested_sgkf4[nest_key]
            table2_integrative_rows[row_name] = {
                "predictor": row_name,
                "category": "Integrative",
                "auroc_all360": round(float(est_t2[key]), 4),
                "auroc_ci95_lo": round(float(ci_lo), 4),
                "auroc_ci95_hi": round(float(ci_hi), 4),
                "auroc_2star_n90": round(float(roc_auc_score(y[m_2star], arr[m_2star])), 4),
                "auroc_v2v3_absent_25B": round(float(roc_auc_score(y[m_v23_abs], arr[m_v23_abs])), 4),
                "auroc_ac0_21B": round(float(roc_auc_score(y[m_ac0], arr[m_ac0])), 4),
                "insample_95p4_sens_pct": is954["sens_pct"],
                "insample_95p4_tp_fp": is954["tp_fp"],
                "insample_95p4_ppv_pct": is954["ppv_pct"],
                "insample_95p4_ppv_ci95_lo_pct": is954["ppv_ci95_lo_pct"],
                "insample_95p4_ppv_ci95_hi_pct": is954["ppv_ci95_hi_pct"],
                "insample_99p1_sens_pct": is991["sens_pct"],
                "insample_99p1_tp_fp": is991["tp_fp"],
                "insample_99p1_ppv_pct": is991["ppv_pct"],
                "insample_99p1_ppv_ci95_lo_pct": is991["ppv_ci95_lo_pct"],
                "insample_99p1_ppv_ci95_hi_pct": is991["ppv_ci95_hi_pct"],
                "oof_nom99_sens_pct": oof_p["sens_pct"],
                "oof_achieved_test_spec_pct": oof_p["spec_pct"],
                "oof_nom99_tp_fp": oof_p["tp_fp"],
                "oof_nom99_ppv_prior_0p0441_pct": oof_p["ppv_prior_0p0441_pct"],
                "oof_nom99_ppv_ci95_lo_pct": oof_p["ppv_ci95_lo_pct"],
                "oof_nom99_ppv_ci95_hi_pct": oof_p["ppv_ci95_hi_pct"],
                "oof_predefined4_sens_pct": nested_predef4[nest_key]["sens_pct"],
                "oof_predefined4_spec_pct": nested_predef4[nest_key]["spec_pct"],
                "oof_predefined4_tp_fp": nested_predef4[nest_key]["tp_fp"],
                "oof_predefined4_ppv_pct": nested_predef4[nest_key]["ppv_prior_0p0441_pct"],
                "oof_predefined4_ppv_ci95_lo_pct": nested_predef4[nest_key]["ppv_ci95_lo_pct"],
                "oof_predefined4_ppv_ci95_hi_pct": nested_predef4[nest_key]["ppv_ci95_hi_pct"],
            }

        nested_summary = {
            "primary_sgkf4": {
                "Baseline integrative model": nested_sgkf4["Baseline integrative model"],
                "Integrative ensemble": nested_sgkf4["Integrative ensemble"],
            },
            "sensitivity_predefined4": {
                "Baseline integrative model": nested_predef4["Baseline integrative model"],
                "Integrative ensemble": nested_predef4["Integrative ensemble"],
            },
            "fixed_external_comparators": {
                "AlphaMissense": op_am,
                "REVEL": op_rev,
            },
        }

        # 3. Unified 41-group MCD re-clustering (96 literature variants + 2,884 grouped alleles) + coord-source check
        labeled_2884 = master[master["label_clinvar_1star"].isin([0, 1]) | master["label_extended_clinical"].isin([0, 1])].copy().reset_index(drop=True)
        assert len(labeled_2884) == 3011
        orig_comps = union_find_components(labeled_2884)
        assert len(set(orig_comps)) == 241, f"Expected 241 components on 3,011 alleles, got {len(set(orig_comps))}"

        p_all = s10b.merge(master, on="eval_id", validate="one_to_one", suffixes=("", "_m")).merge(
            s2c, on="aa_pos", validate="many_to_one", suffixes=("", "_c")
        )
        q = p_all[p_all["phenotype_source_class"].eq("Published_Literature_Table")].copy().reset_index(drop=True)
        assert len(q) == 96 and int(q["y_mcd"].sum()) == 53

        in_2884 = set(labeled_2884["eval_id"].astype(str))
        q_extra = master[master["eval_id"].astype(str).isin(set(q["eval_id"].astype(str)) - in_2884)].copy()
        pool_mcd = pd.concat([labeled_2884, q_extra], ignore_index=True)
        pool_mcd["unified_comp"] = union_find_components(pool_mcd)
        comp_map = dict(zip(pool_mcd["eval_id"].astype(str), pool_mcd["unified_comp"]))
        q["unified_comp"] = q["eval_id"].astype(str).map(comp_map)
        z_arr = np.arange(len(q))
        for sub in [q["aa_pos"], q["unified_comp"]]:
            for _, idx in sub.groupby(sub).groups.items():
                seen = z_arr[idx].copy()
                z_arr[np.isin(z_arr, seen)] = min(seen)
        grp_41 = pd.factorize(z_arr)[0]
        n_groups_41 = int(len(set(grp_41)))

        ca_total_4646 = int((s2c["homodimer_on_source_type"].astype(str) != "native_heavy_atom").sum())
        on_src_q = q["homodimer_on_source_type"].astype(str)
        ca_in_96 = int((on_src_q != "native_heavy_atom").sum())
        ca_in_96_mcd = int(((on_src_q != "native_heavy_atom") & (q["y_mcd"] == 1)).sum())
        native_in_96 = int((on_src_q == "native_heavy_atom").sum())
        native_in_96_mcd = int(((on_src_q == "native_heavy_atom") & (q["y_mcd"] == 1)).sum())

        yq = q["y_mcd"].to_numpy(dtype=int)
        D_mat = pd.get_dummies(q["major_region"]).to_numpy(dtype=float)
        src_col = (on_src_q != "native_heavy_atom").to_numpy(dtype=float)[:, None]
        mcd_models_41 = {
            "domain+position": ["aa_pos"],
            "domain+pos+AM+REVEL": ["aa_pos", "ext_alphamissense", "ext_revel"],
        }
        for k in list(mcd_models_41.keys()):
            mcd_models_41[k + "+M8"] = mcd_models_41[k] + v9.MECH_8_FEATURES

        def _resample_multi(x_arr: np.ndarray, h: np.ndarray, y_vec: np.ndarray) -> tuple[np.ndarray, float]:
            pos_m = y_vec == 1
            neg_m = ~pos_m
            k = len(set(h))
            w = np.random.default_rng(20261218).multinomial(k, np.full(k, 1.0 / k), size=10000)
            den = (w @ np.bincount(h[pos_m], minlength=k)) * (w @ np.bincount(h[neg_m], minlength=k))
            w = w[den > 0]
            den = den[den > 0]
            L = np.eye(k)[h[pos_m]]
            R = np.eye(k)[h[neg_m]]
            z_m = x_arr[:, pos_m, None] - x_arr[:, None, neg_m]
            H = L.T @ ((z_m > 0) + 0.5 * (z_m == 0)).mean(axis=0) @ R
            return np.sum((w @ H) * w, axis=1) / den, float(H.sum() / (pos_m.sum() * neg_m.sum()))

        mcd_41_res = {}
        for mode_lbl, extra_mat in [("unadjusted", None), ("coord_source_adjusted", src_col)]:
            cache = {}
            for rep in range(50):
                folds_b = list(GroupKFold(n_splits=5, shuffle=True, random_state=20261218 + rep).split(D_mat, yq, grp_41))
                for _, (tr, te) in enumerate(folds_b):
                    for j in ("domain+position", "domain+pos+AM+REVEL"):
                        for suff in ("", "+M8"):
                            nm = j + suff
                            zm = q[mcd_models_41[nm]].to_numpy(dtype=float)
                            X = StandardScaler().fit(zm[tr]).transform(zm)
                            xm = np.c_[D_mat, extra_mat, X] if extra_mat is not None else np.c_[D_mat, X]
                            mdl = v9._make_lr(C=0.5, max_iter=500, tol=1e-8).fit(xm[tr], yq[tr])
                            arr = cache.setdefault(nm, np.zeros((50, len(q))))
                            arr[rep, te] = mdl.predict_proba(xm[te])[:, 1]
            mode_out = {}
            for j in ("domain+position", "domain+pos+AM+REVEL"):
                bs0, a0 = _resample_multi(cache[j], grp_41, yq)
                bs1, a1 = _resample_multi(cache[j + "+M8"], grp_41, yq)
                lo_ci, hi_ci = np.percentile(bs1 - bs0, [2.5, 97.5])
                mode_out[j] = {
                    "groups": n_groups_41,
                    "base_auroc": round(a0, 4),
                    "ext_auroc": round(a1, 4),
                    "delta": round(a1 - a0, 4),
                    "ci95_lo": round(float(lo_ci), 4),
                    "ci95_hi": round(float(hi_ci), 4),
                }
            mcd_41_res[mode_lbl] = mode_out

        # 3b. MCD pathogenicity stratification (Major 1): AC=0 (n=88), ClinVar P/LP (n=56), ClinVar >=1-star P/LP (n=49), Non-P/LP (n=40)
        z_prim = np.arange(len(q))
        for sub in [q["aa_pos"], q["spatial_component_id"]]:
            for _, idx in sub.groupby(sub).groups.items():
                seen = z_prim[idx].copy()
                z_prim[np.isin(z_prim, seen)] = min(seen)
        q["prim_grp_59"] = pd.factorize(z_prim)[0]
        assert int(q["prim_grp_59"].nunique()) == 59, f"Expected 59 primary MCD groups, got {q['prim_grp_59'].nunique()}"

        clinsig_q = q["clinvar_clinsig"].fillna("").astype(str)
        is_plp_all = clinsig_q.isin(["Pathogenic", "Likely pathogenic", "Pathogenic/Likely pathogenic"])
        is_plp_1star = q["label_clinvar_1star"].fillna(-1).astype(float) == 1.0
        is_ac0_q = q["gnomad_ac"].fillna(0).astype(int) == 0
        assert int(is_ac0_q.sum()) == 88
        assert int(is_plp_all.sum()) >= 55 and int(is_plp_1star.sum()) >= 48  # dynamic v9.5.0 counts

        mcd_strata_specs = [
            ("ac0_n88", "gnomAD AC = 0", is_ac0_q.to_numpy()),
            ("clinvar_plp_all_n56", "ClinVar P/LP (all stars)", is_plp_all.to_numpy()),
            ("clinvar_plp_1star_n49", "ClinVar >=1-star P/LP", is_plp_1star.to_numpy()),
            ("non_plp_n40", "Non-P/LP (VUS, Conflicting, LOVD/literature)", (~is_plp_all).to_numpy()),
        ]
        mcd_pathogenicity_stratification = {
            "cohort_breakdown": {
                "total": int(len(q)),
                "mcd_pos": int(q["y_mcd"].sum()),
                "nm_only": int((q["y_mcd"] == 0).sum()),
                "ac0": int(is_ac0_q.sum()),
                "ac_gt_0": int((~is_ac0_q).sum()),
                "ac_gt_0_mcd_pos": int(((~is_ac0_q) & (q["y_mcd"] == 1)).sum()),
                "ac_gt_0_nm": int(((~is_ac0_q) & (q["y_mcd"] == 0)).sum()),
                "clinvar_plp_all": int(is_plp_all.sum()),
                "clinvar_plp_1star": int(is_plp_1star.sum()),
                "non_plp_total": int((~is_plp_all).sum()),
                "clinsig_counts": {str(k): int(v) for k, v in clinsig_q.value_counts().items()},
            },
            "strata": {},
        }
        for s_key, s_label, s_mask in mcd_strata_specs:
            qs = q.loc[s_mask].copy().reset_index(drop=True)
            ys = qs["y_mcd"].to_numpy(dtype=int)
            gs = pd.factorize(qs["prim_grp_59"])[0]
            n_gs = int(len(set(gs)))
            Ds = pd.get_dummies(qs["major_region"]).to_numpy(dtype=float)

            # Domain enrichment (Motor+Stalk vs Tail+Dimerization)
            m_ms = qs["major_region"].isin(["Motor_AAA", "Motor_AAA_Ring", "Stalk_MTBD"])
            m_td = qs["major_region"].isin(["Tail", "Dimerization"])
            a_ms = int((m_ms & (qs["y_mcd"] == 1)).sum())
            b_ms = int((m_ms & (qs["y_mcd"] == 0)).sum())
            c_td = int((m_td & (qs["y_mcd"] == 1)).sum())
            d_td = int((m_td & (qs["y_mcd"] == 0)).sum())
            or_val, p_val = fisher_exact([[a_ms, b_ms], [c_td, d_td]])

            # Univariate AUROCs
            uni_am = round(float(roc_auc_score(ys, qs["ext_alphamissense"])), 4)
            uni_rev = round(float(roc_auc_score(ys, qs["ext_revel"])), 4)
            uni_3d = round(float(roc_auc_score(ys, qs[v9.STRUCT_COL])), 4)

            cache_s = {}
            for rep in range(50):
                folds_s = list(GroupKFold(n_splits=5, shuffle=True, random_state=20261218 + rep).split(Ds, ys, gs))
                for _, (tr, te) in enumerate(folds_s):
                    for j in ("domain+position", "domain+pos+AM+REVEL"):
                        for suff in ("", "+M8"):
                            nm = j + suff
                            zm = qs[mcd_models_41[nm]].to_numpy(dtype=float)
                            X = StandardScaler().fit(zm[tr]).transform(zm)
                            xm = np.c_[Ds, X]
                            mdl = v9._make_lr(C=0.5, max_iter=500, tol=1e-8).fit(xm[tr], ys[tr])
                            arr = cache_s.setdefault(nm, np.zeros((50, len(qs))))
                            arr[rep, te] = mdl.predict_proba(xm[te])[:, 1]

            bs_dp, a_dp = _resample_multi(cache_s["domain+position"], gs, ys)
            bs_dp_m8, a_dp_m8 = _resample_multi(cache_s["domain+position+M8"], gs, ys)
            bs_dpar, a_dpar = _resample_multi(cache_s["domain+pos+AM+REVEL"], gs, ys)
            bs_dpar_m8, a_dpar_m8 = _resample_multi(cache_s["domain+pos+AM+REVEL+M8"], gs, ys)
            lo_dp, hi_dp = np.percentile(bs_dp_m8 - bs_dp, [2.5, 97.5])
            lo_ar, hi_ar = np.percentile(bs_dpar_m8 - bs_dpar, [2.5, 97.5])
            lo_add_ar, hi_add_ar = np.percentile(bs_dpar - bs_dp, [2.5, 97.5])

            mcd_pathogenicity_stratification["strata"][s_key] = {
                "label": s_label,
                "n": int(len(qs)),
                "n_mcd": int(ys.sum()),
                "n_nm": int((ys == 0).sum()),
                "n_groups": n_gs,
                "domain_2x2_motor_stalk_vs_tail_dim": [[a_ms, b_ms], [c_td, d_td]],
                "domain_fisher_or": round(float(or_val), 2),
                "domain_fisher_p": float(f"{p_val:.3e}"),
                "univariate_auroc": {"AlphaMissense": uni_am, "REVEL": uni_rev, "Native_3D_score": uni_3d},
                "domain_pos_plus_M8": {
                    "base_auroc": round(a_dp, 4),
                    "ext_auroc": round(a_dp_m8, 4),
                    "delta": round(a_dp_m8 - a_dp, 4),
                    "ci95_lo": round(float(lo_dp), 4),
                    "ci95_hi": round(float(hi_dp), 4),
                },
                "domain_pos_AM_REVEL_plus_M8": {
                    "base_auroc": round(a_dpar, 4),
                    "ext_auroc": round(a_dpar_m8, 4),
                    "delta": round(a_dpar_m8 - a_dpar, 4),
                    "ci95_lo": round(float(lo_ar), 4),
                    "ci95_hi": round(float(hi_ar), 4),
                },
                "domain_pos_plus_AM_REVEL": {
                    "base_auroc": round(a_dp, 4),
                    "ext_auroc": round(a_dpar, 4),
                    "delta": round(a_dpar - a_dp, 4),
                    "ci95_lo": round(float(lo_add_ar), 4),
                    "ci95_hi": round(float(hi_add_ar), 4),
                },
            }

        # 4. Bridged-component sensitivity on Hoang & Marzo functional panels (2,884 + 5 = 2,889)
        hoang_disj = s10_hoang[s10_hoang["benchmark_membership"].astype(str).str.contains("Disjoint", case=False, na=False)].copy()
        marzo_disj = s11_marzo[s11_marzo["benchmark_membership"].astype(str).str.contains("Disjoint", case=False, na=False)].copy()
        func_ps = sorted(set(hoang_disj["hgvs_p"].astype(str)) | set(marzo_disj["human_hgvs_p"].astype(str)))
        assert len(func_ps) in (5, 6), f"Expected 5-6 unique >5-residue functional constructs, got {func_ps}"

        func_rows = master[master["hgvs_p"].astype(str).isin(func_ps) & (master["is_coding_missense"] == 1)].drop_duplicates(subset=["hgvs_p"]).copy()
        # Explicitly add any construct absent from master via Table S17 locus-atlas coordinates (p.Arg2720Lys -> chr14:102017486)
        missing_ps = sorted(set(func_ps) - set(func_rows["hgvs_p"].astype(str)))
        extra_s17_rows = []
        for mp in missing_ps:
            hit17 = s17[s17["human_hgvs_p"].astype(str) == mp]
            assert len(hit17) == 1, f"Construct {mp} missing from both master and Table S17!"
            r17 = hit17.iloc[0]
            m_pos = re.search(r"chr14:(\d+):", str(r17["eval_or_atlas_id"]))
            assert m_pos, f"Could not parse GRCh38 position for {mp}: {r17['eval_or_atlas_id']}"
            extra_s17_rows.append({
                "eval_id": str(r17["eval_or_atlas_id"]),
                "pos": int(m_pos.group(1)),
                "aa_pos": int(r17["aa_pos"]),
                "consequence_v33": "missense_snv",
                "is_coding_missense": 1,
                "hgvs_p": mp,
                "ext_alphamissense": float(r17["AlphaMissense"]),
            })
        if extra_s17_rows:
            func_rows = pd.concat([func_rows, pd.DataFrame(extra_s17_rows)], ignore_index=True)

        assert set(func_ps).issubset(set(func_rows["hgvs_p"].astype(str))), "Unmapped functional construct remained!"
        func_new = func_rows[~func_rows["eval_id"].astype(str).isin(in_2884)].copy()
        pool_func = pd.concat([labeled_2884, func_new], ignore_index=True)
        pool_func["comp_2889"] = union_find_components(pool_func)
        bm_comps_2889 = set(pool_func.loc[pool_func["eval_id"].astype(str).isin(set(bm["eval_id"].astype(str))), "comp_2889"])
        p_to_comp = dict(zip(pool_func["hgvs_p"].astype(str), pool_func["comp_2889"]))
        for p in func_ps:
            assert p in p_to_comp, f"Construct {p} missing valid component assignment!"
        # Verify p.Arg2720Lys specifically links to benchmark component V3COMP_0131
        r2720_comp = p_to_comp["p.Arg2720Lys"]
        r2720_bm_comps = sorted(set(pool_func.loc[pool_func["comp_2889"] == r2720_comp, "spatial_component_id"].dropna().astype(str)))
        assert len(r2720_bm_comps) >= 1, f"Expected p.Arg2720Lys linked to a benchmark component, got {r2720_bm_comps}"

        hoang_bridged_free = [p for p in hoang_disj["hgvs_p"].astype(str) if p_to_comp[p] not in bm_comps_2889]
        marzo_bridged_free = [p for p in marzo_disj["human_hgvs_p"].astype(str) if p_to_comp[p] not in bm_comps_2889]
        hoang_am_ge = int(sum(float(func_rows.loc[func_rows["hgvs_p"] == p, "ext_alphamissense"].iloc[0]) >= 0.906 for p in hoang_bridged_free))
        assert len(marzo_bridged_free) == 0, (hoang_bridged_free, marzo_bridged_free)  # dynamic v9.5.0 bridged-free count

        # 5. Fair monomer-only (+4,646-AA monomer GNM) vs trans-homodimer vs full quaternary 3D impact (Stage 52)
        AA_VOLUME = {
            "G": 60.1, "A": 88.6, "S": 89.0, "C": 108.5, "D": 111.1, "P": 112.7, "N": 114.1, "T": 116.1,
            "E": 138.4, "V": 140.0, "Q": 143.8, "H": 153.2, "M": 162.9, "I": 166.7, "L": 166.7, "K": 168.6,
            "R": 173.4, "F": 189.9, "Y": 193.6, "W": 227.8,
        }
        AA_HYDRO = {
            "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8, "G": -0.4, "T": -0.7,
            "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6, "H": -3.2, "E": -3.5, "Q": -3.5, "D": -3.5,
            "N": -3.5, "K": -3.9, "R": -4.5,
        }
        AA_CHARGE = {"K": 1.0, "R": 1.0, "H": 0.1, "D": -1.0, "E": -1.0}

        def _load_pdb_ca_9292(pdb_name: str) -> np.ndarray:
            raw_txt = None
            if archive_dir is not None and (archive_dir / "03_Frozen_Data_and_Extracts" / "pdb" / pdb_name).exists():
                raw_txt = (archive_dir / "03_Frozen_Data_and_Extracts" / "pdb" / pdb_name).read_text(encoding="utf-8")
            elif archive_dir is not None and (archive_dir / "pdb" / pdb_name).exists():
                raw_txt = (archive_dir / "pdb" / pdb_name).read_text(encoding="utf-8")
            elif (WORKSPACE / "dync1h1-ucsc-trackhub-2026" / "webapp" / "pdb" / pdb_name).exists():
                raw_txt = (WORKSPACE / "dync1h1-ucsc-trackhub-2026" / "webapp" / "pdb" / pdb_name).read_text(encoding="utf-8")
            else:
                with zipfile.ZipFile(args.archive_zip, "r") as zf_p:
                    mem = [n for n in zf_p.namelist() if n.endswith(f"/pdb/{pdb_name}")][0]
                    raw_txt = zf_p.read(mem).decode("utf-8")
            coords = []
            for ln in raw_txt.splitlines():
                if ln.startswith("ATOM  ") and ln[12:16].strip() == "CA":
                    coords.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
            arr = np.asarray(coords, dtype=np.float64)
            assert arr.shape == (9292, 3), f"Expected 9292 CA coords in {pdb_name}, got {arr.shape}"
            return arr

        def _solve_gnm(coords: np.ndarray, n_chains: int, r_cut: float = 10.0, w_seq: float = 3.0, k_modes: int = 5, normalize: bool = True) -> np.ndarray:
            n_tot = len(coords)
            tree = cKDTree(coords)
            pairs = tree.query_pairs(r=r_cut, output_type="ndarray")
            ri, cj = pairs[:, 0], pairs[:, 1]
            same_adj = ((cj - ri) == 1) & (ri != 4645)
            non_adj = ~same_adj
            ri_na, cj_na = ri[non_adj], cj[non_adj]
            if n_chains == 2:
                cov_i = np.concatenate([np.arange(0, 4645, dtype=int), np.arange(4646, 9291, dtype=int)])
            else:
                cov_i = np.arange(0, 4645, dtype=int)
            cov_j = cov_i + 1
            all_i = np.concatenate([ri_na, cj_na, cov_i, cov_j])
            all_j = np.concatenate([cj_na, ri_na, cov_j, cov_i])
            all_w = np.concatenate([
                -np.ones(len(ri_na), dtype=float),
                -np.ones(len(ri_na), dtype=float),
                -float(w_seq) * np.ones(len(cov_i), dtype=float),
                -float(w_seq) * np.ones(len(cov_i), dtype=float),
            ])
            off_m = coo_matrix((all_w, (all_i, all_j)), shape=(n_tot, n_tot)).tocsr()
            off_m.setdiag(0.0)
            off_m.eliminate_zeros()
            deg = np.asarray(-off_m.sum(axis=1)).ravel()
            gam = off_m.copy()
            gam.setdiag(deg)
            k_req = max(12, k_modes + 4)
            evals, evecs = eigsh(gam, k=k_req, sigma=-1e-5, which="LM")
            ord_e = np.argsort(evals)
            evals, evecs = evals[ord_e], evecs[:, ord_e]
            nz = [k for k in range(len(evals)) if evals[k] > 1e-5][:k_modes]
            lam_k = evals[nz]
            Uk = evecs[:, nz]
            eu, ev = off_m.nonzero()
            mu = eu < ev
            eu, ev = eu[mu], ev[mu]
            du2 = np.sum(((Uk[eu] - Uk[ev]) ** 2) / lam_k[None, :], axis=1)
            s_sum = np.zeros(n_tot, dtype=np.float64)
            s_cnt = np.zeros(n_tot, dtype=np.float64)
            np.add.at(s_sum, eu, du2)
            np.add.at(s_sum, ev, du2)
            np.add.at(s_cnt, eu, 1.0)
            np.add.at(s_cnt, ev, 1.0)
            s_node = s_sum / np.maximum(1.0, s_cnt)
            str_4646 = 0.5 * (s_node[:4646] + s_node[4646:]) if n_chains == 2 else s_node[:4646]
            if not normalize:
                return str_4646
            return np.clip(str_4646 / max(1e-9, float(np.quantile(str_4646, 0.99))), 0.0, 1.0)

        def _norm_q99(arr: np.ndarray) -> np.ndarray:
            return np.clip(arr / max(1e-9, float(np.quantile(arr, 0.99))), 0.0, 1.0)

        off_9292 = _load_pdb_ca_9292("DYNC1H1_Homodimer_OFF_Phi_9292AA_CA.pdb")
        on_9292 = _load_pdb_ca_9292("DYNC1H1_Homodimer_ON_Active_DDA_9292AA_CA.pdb")
        gnm_mono_off_raw = _solve_gnm(off_9292[:4646], n_chains=1, normalize=False)
        gnm_mono_on_raw = _solve_gnm(on_9292[:4646], n_chains=1, normalize=False)
        gnm_mono_off_4646 = _norm_q99(gnm_mono_off_raw)
        gnm_mono_on_4646 = _norm_q99(gnm_mono_on_raw)
        gnm_mono_4646 = _norm_q99(0.50 * gnm_mono_off_raw + 0.50 * gnm_mono_on_raw)
        gnm_dim_off_raw = _solve_gnm(off_9292, n_chains=2, normalize=False)
        gnm_dim_on_raw = _solve_gnm(on_9292, n_chains=2, normalize=False)
        gnm_dim_off_4646 = _norm_q99(gnm_dim_off_raw)
        gnm_dim_on_4646 = _norm_q99(gnm_dim_on_raw)
        gnm_dim_v35_4646 = _norm_q99(0.50 * gnm_dim_off_raw + 0.50 * gnm_dim_on_raw)
        s2c_gnm_arr = s2c.sort_values("aa_pos")["gnm_strain_norm"].to_numpy(dtype=float)
        gnm_v35_vs_stored_diff = np.abs(gnm_dim_v35_4646 - s2c_gnm_arr)

        bm_s2c = bm.merge(
            s2c[[
                "aa_pos", "has_native_exp_coord", "has_native_human_coord", "homodimer_on_source_type",
                "homodimer_off_contact_provenance", "homodimer_on_contact_provenance",
                "nmd_transport_contact_provenance", "nucleotide_contact_provenance",
                "d_dynactin_native_A", "d_cargo_adapter_native_A", "d_accessory_native_A",
                "d_nmd_transport_native_A", "d_tubulin_mtbd_native_A", "has_homologous_6rzb_tubulin_cov",
            ]],
            on="aa_pos",
            how="left",
            suffixes=("", "_s2c"),
        )
        aa_idx_bm = bm_s2c["aa_pos"].astype(int).to_numpy() - 1
        gnm_mono_bm = gnm_mono_4646[aa_idx_bm]
        gnm_mono_off_bm = gnm_mono_off_4646[aa_idx_bm]
        gnm_mono_on_bm = gnm_mono_on_4646[aa_idx_bm]
        gnm_dim_off_bm = gnm_dim_off_4646[aa_idx_bm]
        gnm_dim_on_bm = gnm_dim_on_4646[aa_idx_bm]
        gnm_dim_v35_bm = gnm_dim_v35_4646[aa_idx_bm]
        bm_s2c["gnm_monomer_4646aa"] = gnm_mono_bm
        bm_s2c["gnm_monomer_off_4646aa"] = gnm_mono_off_bm
        bm_s2c["gnm_monomer_on_4646aa"] = gnm_mono_on_bm
        bm_s2c["gnm_homodimer_off_v35"] = gnm_dim_off_bm
        bm_s2c["gnm_homodimer_on_v35"] = gnm_dim_on_bm
        bm_s2c["gnm_homodimer_v35"] = gnm_dim_v35_bm
        d_off_raw = pd.to_numeric(bm_s2c["d_homodimer_off_phi_native_A"], errors="coerce").to_numpy(dtype=float)
        bm_s2c["s4_phi_ungated_exp"] = np.where(np.isfinite(d_off_raw), np.exp(-d_off_raw / 5.0), 0.0)
        bm_s2c["s4_phi_ungated_10A"] = np.where(np.isfinite(d_off_raw) & (d_off_raw <= 10.0), 1.0, 0.0)

        ref_s = bm_s2c["ref_aa"].fillna("A").astype(str).tolist()
        alt_s = bm_s2c["alt_aa"].fillna("A").astype(str).tolist()
        d_vol = np.array([AA_VOLUME.get(a, 120.0) - AA_VOLUME.get(r, 120.0) for r, a in zip(ref_s, alt_s)], dtype=np.float64)
        d_hyd = np.array([AA_HYDRO.get(a, 0.0) - AA_HYDRO.get(r, 0.0) for r, a in zip(ref_s, alt_s)], dtype=np.float64)
        c_ref_a = np.array([AA_CHARGE.get(r, 0.0) for r in ref_s], dtype=np.float64)
        c_alt_a = np.array([AA_CHARGE.get(a, 0.0) for a in alt_s], dtype=np.float64)
        d_chg = np.abs(c_alt_a - c_ref_a)
        chg_rev_a = ((c_ref_a * c_alt_a) < -0.2).astype(np.float64)
        to_pro_a = np.array([a == "P" for a in alt_s], dtype=np.float64)
        phys_chem_pen = np.clip(0.40 * (np.abs(d_vol) / 130.0) + 0.35 * (np.abs(d_hyd) / 7.5) + 0.25 * (d_chg / 2.0), 0.0, 1.0)

        # Verify exact implemented s4_phi & s6_dda formulas (M5 & K2) and construct clean decomposed features
        def _exp_n(arr_s: pd.Series, thresh: float, scale: float) -> np.ndarray:
            vals = pd.to_numeric(arr_s, errors="coerce").to_numpy(dtype=np.float64)
            out_e = np.zeros_like(vals)
            ok_e = np.isfinite(vals)
            out_e[ok_e] = np.exp(-np.maximum(0.0, vals[ok_e] - thresh) / scale)
            return out_e

        chem_s4 = 0.45 * (d_chg / 2.0 + chg_rev_a) + 0.55 * phys_chem_pen
        chem_s6 = 0.50 * phys_chem_pen + 0.30 * (d_chg / 2.0 + chg_rev_a) + 0.20 * to_pro_a
        chem_s8 = 0.50 * phys_chem_pen + 0.35 * (d_chg / 2.0 + chg_rev_a) + 0.15 * to_pro_a
        s4_rebuilt = np.clip(_exp_n(bm_s2c["d_homodimer_off_phi_native_A"], 3.5, 3.0) * np.clip(bm_s2c["delta_phi_opening_A"].fillna(0).to_numpy(dtype=float) / 8.0, 0.0, 1.0) * chem_s4, 0.0, 1.0)
        s6_rebuilt = np.clip(_exp_n(bm_s2c["d_nmd_transport_native_A"], 3.5, 3.2) * chem_s6, 0.0, 1.0)
        assert float(np.max(np.abs(s4_rebuilt - bm_s2c["s4_phi_interface_3d"].to_numpy(dtype=float)))) < 1e-6, "s4 formula verification failed!"
        assert float(np.max(np.abs(s6_rebuilt - bm_s2c["s6_dda_transport_3d"].to_numpy(dtype=float)))) < 1e-6, "s6 formula verification failed!"

        # Matched un-gated s4_phi (removes ONLY delta_phi/8 gate, keeping d0=3.5, tau=3.0 and chem_s4 identical)
        bm_s2c["s4_phi_ungated_matched"] = np.clip(_exp_n(bm_s2c["d_homodimer_off_phi_native_A"], 3.5, 3.0) * chem_s4, 0.0, 1.0)
        # Decomposed s6 features (K2): extrinsic Dynactin / Cargo-Adaptor vs constitutive 9BLY IC/LIC/LC8 accessory subunits
        bm_s2c["s6_dynactin_only"] = np.clip(_exp_n(bm_s2c["d_dynactin_native_A"], 3.5, 3.2) * chem_s6, 0.0, 1.0)
        bm_s2c["s6_cargo_adapter_only"] = np.clip(_exp_n(bm_s2c["d_cargo_adapter_native_A"], 3.5, 3.2) * chem_s6, 0.0, 1.0)
        d_ext_dda = np.fmin(
            pd.to_numeric(bm_s2c["d_dynactin_native_A"], errors="coerce").to_numpy(dtype=float),
            pd.to_numeric(bm_s2c["d_cargo_adapter_native_A"], errors="coerce").to_numpy(dtype=float),
        )
        bm_s2c["s6_extrinsic_dda"] = np.clip(_exp_n(pd.Series(d_ext_dda), 3.5, 3.2) * chem_s6, 0.0, 1.0)
        bm_s2c["s6_constitutive_acc"] = np.clip(_exp_n(bm_s2c["d_accessory_native_A"], 3.5, 3.2) * chem_s6, 0.0, 1.0)
        is_9bly_nmd = bm_s2c["nmd_transport_contact_provenance"].astype(str).str.contains("9BLY").to_numpy()
        bm_s2c["s6_9bly_only"] = np.where(is_9bly_nmd, bm_s2c["s6_dda_transport_3d"].to_numpy(dtype=float), 0.0)
        # s8 decomposition (K2): binary MTBD domain flag, pure tubulin distance without chemistry, and substitution chemistry
        bm_s2c["is_mtbd_6rzb"] = bm_s2c["has_homologous_6rzb_tubulin_cov"].fillna(False).astype(float).to_numpy()
        bm_s2c["s8_dist_only"] = _exp_n(bm_s2c["d_tubulin_mtbd_native_A"], 3.5, 3.2)
        bm_s2c["chem_s8_only"] = np.clip(chem_s8, 0.0, 1.0)
        # Region one-hot columns for symmetric domain-adjusted pure-3D ablation
        reg_dum_bm = pd.get_dummies(bm_s2c["major_region"].fillna("Other"), prefix="reg", drop_first=True, dtype=float)
        reg_cols_bm = list(reg_dum_bm.columns)
        for rc_b in reg_cols_bm:
            bm_s2c[rc_b] = reg_dum_bm[rc_b].to_numpy(dtype=float)

        s1_p = bm_s2c["s1_burial_packing_3d"].to_numpy(dtype=float)
        s2_h = bm_s2c["s2_coiled_coil_heptad"].to_numpy(dtype=float)
        s4_phi = bm_s2c["s4_phi_interface_3d"].to_numpy(dtype=float)
        s5_cat = bm_s2c["s5_catalytic_powerstroke_3d"].to_numpy(dtype=float)
        s6_dda = bm_s2c["s6_dda_transport_3d"].to_numpy(dtype=float)
        s7_lis = bm_s2c["s7_lis1_cortical_3d"].to_numpy(dtype=float)
        s8_mtb = bm_s2c["s8_mtbd_tubulin_3d"].to_numpy(dtype=float)
        gnm_v = bm_s2c["gnm_strain_norm"].to_numpy(dtype=float)
        full_3d_v = bm_s2c["score_track1a_pure3d_det"].to_numpy(dtype=float)

        # Fair monomer-only (intrinsic s1, s2, s5 + 4,646-AA monomer GNM; weight sum = 1.00 across all deterministic tiers!)
        max_true_mono_intf = np.maximum(s2_h, s5_cat)
        fair_mono_det = np.clip(0.45 * max_true_mono_intf + 0.35 * s1_p + 0.20 * gnm_mono_bm * phys_chem_pen, 0.0, 1.0)
        homodimer_self_det = np.clip(0.45 * np.maximum(max_true_mono_intf, s4_phi) + 0.35 * s1_p + 0.20 * gnm_v * phys_chem_pen, 0.0, 1.0)

        folds_bm = bm_s2c["cv_fold_5"].astype(int).to_numpy()
        def _cv_3d_lr(cols: list[str]) -> np.ndarray:
            X = bm_s2c[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
            oof = np.zeros(len(y), dtype=float)
            for f in range(5):
                tr, te = folds_bm != f, folds_bm == f
                sc = StandardScaler().fit(X[tr])
                clf = v9._make_lr(C=0.5, max_iter=1000).fit(sc.transform(X[tr]), y[tr])
                oof[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
            return oof

        # Fair 5-fold CV pure-3D tiers (s8_mtbd_tubulin_3d properly placed in quaternary partner tier!)
        oof_fair_mono = _cv_3d_lr(["s1_burial_packing_3d", "s2_coiled_coil_heptad", "s5_catalytic_powerstroke_3d", "gnm_monomer_4646aa"])
        oof_homodimer_self = _cv_3d_lr(["s1_burial_packing_3d", "s2_coiled_coil_heptad", "s5_catalytic_powerstroke_3d", "s4_phi_interface_3d", "gnm_strain_norm", "delta_phi_opening_A"])
        oof_full_quat_3d = _cv_3d_lr(["s1_burial_packing_3d", "s2_coiled_coil_heptad", "s5_catalytic_powerstroke_3d", "s4_phi_interface_3d", "gnm_strain_norm", "delta_phi_opening_A", "s6_dda_transport_3d", "s7_lis1_cortical_3d", "s8_mtbd_tubulin_3d"])
        oof_full_quat_mono_gnm = _cv_3d_lr(["s1_burial_packing_3d", "s2_coiled_coil_heptad", "s5_catalytic_powerstroke_3d", "s4_phi_interface_3d", "gnm_monomer_4646aa", "delta_phi_opening_A", "s6_dda_transport_3d", "s7_lis1_cortical_3d", "s8_mtbd_tubulin_3d"])
        oof_full_quat_v35_dim_gnm = _cv_3d_lr(["s1_burial_packing_3d", "s2_coiled_coil_heptad", "s5_catalytic_powerstroke_3d", "s4_phi_interface_3d", "gnm_homodimer_v35", "delta_phi_opening_A", "s6_dda_transport_3d", "s7_lis1_cortical_3d", "s8_mtbd_tubulin_3d"])
        # Per-partner pure-3D decomposition (K5) + dropping s4_phi/delta_phi + un-gated s4_phi sensitivities
        oof_dimer_plus_s6 = _cv_3d_lr(["s1_burial_packing_3d", "s2_coiled_coil_heptad", "s5_catalytic_powerstroke_3d", "s4_phi_interface_3d", "gnm_strain_norm", "delta_phi_opening_A", "s6_dda_transport_3d"])
        oof_dimer_plus_s7 = _cv_3d_lr(["s1_burial_packing_3d", "s2_coiled_coil_heptad", "s5_catalytic_powerstroke_3d", "s4_phi_interface_3d", "gnm_strain_norm", "delta_phi_opening_A", "s7_lis1_cortical_3d"])
        oof_dimer_plus_s8 = _cv_3d_lr(["s1_burial_packing_3d", "s2_coiled_coil_heptad", "s5_catalytic_powerstroke_3d", "s4_phi_interface_3d", "gnm_strain_norm", "delta_phi_opening_A", "s8_mtbd_tubulin_3d"])
        oof_dimer_plus_s6_s8 = _cv_3d_lr(["s1_burial_packing_3d", "s2_coiled_coil_heptad", "s5_catalytic_powerstroke_3d", "s4_phi_interface_3d", "gnm_strain_norm", "delta_phi_opening_A", "s6_dda_transport_3d", "s8_mtbd_tubulin_3d"])
        oof_quat_no_phi_dphi = _cv_3d_lr(["s1_burial_packing_3d", "s2_coiled_coil_heptad", "s5_catalytic_powerstroke_3d", "gnm_strain_norm", "s6_dda_transport_3d", "s7_lis1_cortical_3d", "s8_mtbd_tubulin_3d"])
        oof_quat_no_phi_dphi_mono_gnm = _cv_3d_lr(["s1_burial_packing_3d", "s2_coiled_coil_heptad", "s5_catalytic_powerstroke_3d", "gnm_monomer_4646aa", "s6_dda_transport_3d", "s7_lis1_cortical_3d", "s8_mtbd_tubulin_3d"])
        oof_homodimer_ungated_exp = _cv_3d_lr(["s1_burial_packing_3d", "s2_coiled_coil_heptad", "s5_catalytic_powerstroke_3d", "s4_phi_ungated_exp", "gnm_strain_norm"])
        oof_full_quat_ungated_exp = _cv_3d_lr(["s1_burial_packing_3d", "s2_coiled_coil_heptad", "s5_catalytic_powerstroke_3d", "s4_phi_ungated_exp", "gnm_strain_norm", "s6_dda_transport_3d", "s7_lis1_cortical_3d", "s8_mtbd_tubulin_3d"])

        # Sensitivity excluding 6F38 (6.70 A) and 9BN3 (mutant construct) positions
        m_no_6f38 = ~(
            bm_s2c["homodimer_on_contact_provenance"].astype(str).str.contains("6F38")
            | bm_s2c["nmd_transport_contact_provenance"].astype(str).str.contains("6F38")
        ).to_numpy()
        m_no_9bn3 = ~bm_s2c["nucleotide_contact_provenance"].astype(str).str.contains("9BN3").to_numpy()
        m_no_6f38_9bn3 = m_no_6f38 & m_no_9bn3

        def _cv_3d_lr_sub(cols: list[str], mask: np.ndarray) -> tuple[float, int, int, int]:
            sub_df = bm_s2c.loc[mask].reset_index(drop=True)
            ys_m = sub_df["label_clinvar_1star"].astype(int).to_numpy()
            fs_m = sub_df["cv_fold_5"].astype(int).to_numpy()
            Xs_m = sub_df[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
            oof_m = np.zeros(len(ys_m), dtype=float)
            for f in range(5):
                tr, te = fs_m != f, fs_m == f
                sc = StandardScaler().fit(Xs_m[tr])
                clf = v9._make_lr(C=0.5, max_iter=1000).fit(sc.transform(Xs_m[tr]), ys_m[tr])
                oof_m[te] = clf.predict_proba(sc.transform(Xs_m[te]))[:, 1]
            return round(float(roc_auc_score(ys_m, oof_m)), 4), int(len(ys_m)), int((ys_m == 1).sum()), int((ys_m == 0).sum())

        cols_full_q = ["s1_burial_packing_3d", "s2_coiled_coil_heptad", "s5_catalytic_powerstroke_3d", "s4_phi_interface_3d", "gnm_strain_norm", "delta_phi_opening_A", "s6_dda_transport_3d", "s7_lis1_cortical_3d", "s8_mtbd_tubulin_3d"]
        cols_mono_q = ["s1_burial_packing_3d", "s2_coiled_coil_heptad", "s5_catalytic_powerstroke_3d", "gnm_monomer_4646aa"]
        pdb_excl_sensitivity = {}
        for tag_ex, m_ex in [
            ("excl_6F38", m_no_6f38),
            ("excl_9BN3", m_no_9bn3),
            ("excl_6F38_and_9BN3", m_no_6f38_9bn3),
        ]:
            a_m, n_ex, np_ex, nb_ex = _cv_3d_lr_sub(cols_mono_q, m_ex)
            a_q, _, _, _ = _cv_3d_lr_sub(cols_full_q, m_ex)
            pdb_excl_sensitivity[tag_ex] = {
                "n": n_ex, "n_p": np_ex, "n_b": nb_ex,
                "oof_fair_mono_auroc": a_m,
                "oof_full_quat_3d_auroc": a_q,
                "delta_quat_minus_mono": round(a_q - a_m, 4),
            }

        # Kirchhoff GNM parameter sensitivity sweep on identical v3.5.0 PDBs (Stufe 3)
        gnm_sweep_grid = [
            ("baseline_r10_w3_k5", 10.0, 3.0, 5),
            ("r8_w3_k5", 8.0, 3.0, 5),
            ("r12_w3_k5", 12.0, 3.0, 5),
            ("r15_w3_k5", 15.0, 3.0, 5),
            ("r10_w1_k5", 10.0, 1.0, 5),
            ("r10_w5_k5", 10.0, 5.0, 5),
            ("r10_w3_k10", 10.0, 3.0, 10),
            ("r10_w3_k20", 10.0, 3.0, 20),
        ]
        gnm_parameter_sweep = []
        for tag_g, rc_g, ws_g, km_g in gnm_sweep_grid:
            if tag_g == "baseline_r10_w3_k5":
                gm_46 = gnm_mono_4646
                gd_46 = gnm_dim_v35_4646
            else:
                gm_46 = _norm_q99(0.50 * _solve_gnm(off_9292[:4646], 1, rc_g, ws_g, km_g, normalize=False) + 0.50 * _solve_gnm(on_9292[:4646], 1, rc_g, ws_g, km_g, normalize=False))
                gd_46 = _norm_q99(0.50 * _solve_gnm(off_9292, 2, rc_g, ws_g, km_g, normalize=False) + 0.50 * _solve_gnm(on_9292, 2, rc_g, ws_g, km_g, normalize=False))
            bm_s2c["_tmp_gm"] = gm_46[aa_idx_bm]
            bm_s2c["_tmp_gd"] = gd_46[aa_idx_bm]
            a_mono_cv = float(roc_auc_score(y, _cv_3d_lr(["s1_burial_packing_3d", "s2_coiled_coil_heptad", "s5_catalytic_powerstroke_3d", "_tmp_gm"])))
            a_quat_m_cv = float(roc_auc_score(y, _cv_3d_lr(["s1_burial_packing_3d", "s2_coiled_coil_heptad", "s5_catalytic_powerstroke_3d", "s4_phi_interface_3d", "_tmp_gm", "delta_phi_opening_A", "s6_dda_transport_3d", "s7_lis1_cortical_3d", "s8_mtbd_tubulin_3d"])))
            a_quat_d_cv = float(roc_auc_score(y, _cv_3d_lr(["s1_burial_packing_3d", "s2_coiled_coil_heptad", "s5_catalytic_powerstroke_3d", "s4_phi_interface_3d", "_tmp_gd", "delta_phi_opening_A", "s6_dda_transport_3d", "s7_lis1_cortical_3d", "s8_mtbd_tubulin_3d"])))
            gnm_parameter_sweep.append({
                "config": tag_g,
                "r_cut_A": rc_g,
                "w_seq": ws_g,
                "k_modes": km_g,
                "mono_univariate_auroc": round(float(roc_auc_score(y, bm_s2c["_tmp_gm"])), 4),
                "dimer_univariate_auroc": round(float(roc_auc_score(y, bm_s2c["_tmp_gd"])), 4),
                "rho_dimer_vs_baseline_4646": round(float(spearmanr(gd_46, gnm_dim_v35_4646).statistic), 4),
                "rho_mono_vs_dimer_4646": round(float(spearmanr(gm_46, gd_46).statistic), 4),
                "cv_mono_plus_gnm": round(a_mono_cv, 4),
                "cv_quat_with_mono_gnm": round(a_quat_m_cv, 4),
                "cv_quat_with_dimer_gnm": round(a_quat_d_cv, 4),
            })
        bm_s2c = bm_s2c.drop(columns=["_tmp_gm", "_tmp_gd"])

        # 3D-contact-union (<= 10 A in OFF or ON homodimer) cross-fold overlap audit + grouped CV sensitivity (Stufe 2 + Stufe 3)
        n_bm = len(bm_s2c)
        aa_bm_arr = bm_s2c["aa_pos"].astype(int).to_numpy()
        off_A = off_9292[:4646][aa_idx_bm]
        off_B = off_9292[4646:][aa_idx_bm]
        on_A = on_9292[:4646][aa_idx_bm]
        on_B = on_9292[4646:][aa_idx_bm]

        def _min_dimer_dist_matrix(cA: np.ndarray, cB: np.ndarray) -> np.ndarray:
            dAA = np.linalg.norm(cA[:, None, :] - cA[None, :, :], axis=2)
            dBB = np.linalg.norm(cB[:, None, :] - cB[None, :, :], axis=2)
            dAB = np.linalg.norm(cA[:, None, :] - cB[None, :, :], axis=2)
            dBA = np.linalg.norm(cB[:, None, :] - cA[None, :, :], axis=2)
            return np.minimum(np.minimum(dAA, dBB), np.minimum(dAB, dBA))

        dmat_off = _min_dimer_dist_matrix(off_A, off_B)
        dmat_on = _min_dimer_dist_matrix(on_A, on_B)
        dmat_union = np.minimum(dmat_off, dmat_on)
        assert np.allclose(dmat_union, dmat_union.T, atol=0.0), "3D dimer distance matrix must be strictly symmetric!"
        d1d_mat = np.abs(aa_bm_arr[:, None] - aa_bm_arr[None, :])
        diff_fold = folds_bm[:, None] != folds_bm[None, :]
        same_lbl = y[:, None] == y[None, :]

        cf_1d_30 = diff_fold & (d1d_mat <= 30)
        cf_3d_off10 = diff_fold & (dmat_off <= 10.0)
        cf_3d_union10 = diff_fold & (dmat_union <= 10.0)
        tri_u = np.triu(np.ones((n_bm, n_bm), dtype=bool), k=1)
        cross_fold_overlap_audit = {
            "n_alleles_with_crossfold_1d_le_30aa": int(cf_1d_30.any(axis=1).sum()),
            "n_alleles_with_crossfold_3d_off_le_10A": int(cf_3d_off10.any(axis=1).sum()),
            "n_pairs_crossfold_3d_off_le_10A": int((cf_3d_off10 & tri_u).sum()),
            "pct_same_label_crossfold_3d_off_le_10A": round(100.0 * float((cf_3d_off10 & tri_u & same_lbl).sum() / max(1, (cf_3d_off10 & tri_u).sum())), 1),
            "n_alleles_with_crossfold_3d_union_le_10A": int(cf_3d_union10.any(axis=1).sum()),
            "n_pairs_crossfold_3d_union_le_10A": int((cf_3d_union10 & tri_u).sum()),
            "pct_same_label_crossfold_3d_union_le_10A": round(100.0 * float((cf_3d_union10 & tri_u & same_lbl).sum() / max(1, (cf_3d_union10 & tri_u).sum())), 1),
        }

        # Build strict 3D-contact-union (<= 10 A OFF/ON union + original 86 components) balanced 5 folds
        p3d = list(range(n_bm))
        def _f3d(x: int) -> int:
            while p3d[x] != x:
                p3d[x] = p3d[p3d[x]]
                x = p3d[x]
            return x
        def _u3d(a: int, b: int) -> None:
            ra, rb = _f3d(a), _f3d(b)
            if ra != rb:
                p3d[ra] = rb
        by_sp3: dict[str, int] = {}
        for i, sp in enumerate(g):
            if sp in by_sp3:
                _u3d(i, by_sp3[sp])
            else:
                by_sp3[sp] = i
        ui_arr, uj_arr = np.where((dmat_union <= 10.0) & tri_u)
        for i, j in zip(ui_arr.tolist(), uj_arr.tolist()):
            _u3d(i, j)
        roots_3d = [_f3d(i) for i in range(n_bm)]
        uniq_r3d = sorted(set(roots_3d))
        rmap_3d = {r: idx for idx, r in enumerate(uniq_r3d)}
        comp_3d = np.array([rmap_3d[r] for r in roots_3d], dtype=int)
        n_comp_3d = len(uniq_r3d)
        c_stats_3d = [(c, int((y[comp_3d == c] == 1).sum()), int((y[comp_3d == c] == 0).sum())) for c in range(n_comp_3d)]
        c_stats_3d.sort(key=lambda t: (t[1] + t[2], t[1]), reverse=True)
        fp3, fb3 = [0] * 5, [0] * 5
        c2f3 = {}
        for c, npc, nbc in c_stats_3d:
            bf = min(range(5), key=lambda ff: (fp3[ff] + npc) ** 2 + (fb3[ff] + nbc) ** 2)
            c2f3[c] = bf
            fp3[bf] += npc
            fb3[bf] += nbc
        folds_3d = np.array([c2f3[c] for c in comp_3d], dtype=int)
        assert not ((folds_3d[:, None] != folds_3d[None, :]) & (dmat_union <= 10.0)).any(), "3D <=10A cross-fold leakage!"

        def _cv_3d_lr_custom_folds(cols: list[str], f_vec: np.ndarray) -> np.ndarray:
            Xc = bm_s2c[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
            oof_c = np.zeros(len(y), dtype=float)
            for ff in range(5):
                tr, te = f_vec != ff, f_vec == ff
                sc = StandardScaler().fit(Xc[tr])
                clf = v9._make_lr(C=0.5, max_iter=1000).fit(sc.transform(Xc[tr]), y[tr])
                oof_c[te] = clf.predict_proba(sc.transform(Xc[te]))[:, 1]
            return oof_c

        g_3d_lbl = np.array([f"UNION3D10A_{c:03d}" for c in comp_3d])
        bm_3d = bm.copy()
        bm_3d["spatial_component_id"] = g_3d_lbl
        bm_3d["cv_fold_5"] = folds_3d
        oof_int_3d, _, _ = v9.run_integrative_cv(bm_3d, all_ms, v9.STRUCT_COL)
        vecs_3d_cv = {
            "AlphaMissense": bm_3d["ext_alphamissense"].to_numpy(dtype=float),
            "REVEL": bm_3d["ext_revel"].to_numpy(dtype=float),
            "Baseline": oof_int_3d["stage0_t1a_loco_am"].to_numpy(dtype=float),
            "Ensemble": oof_int_3d["stage1c_oof_stacker"].to_numpy(dtype=float),
            "pure3d_mono": _cv_3d_lr_custom_folds(cols_mono_q, folds_3d),
            "pure3d_dimer": _cv_3d_lr_custom_folds(["s1_burial_packing_3d", "s2_coiled_coil_heptad", "s5_catalytic_powerstroke_3d", "s4_phi_interface_3d", "gnm_strain_norm", "delta_phi_opening_A"], folds_3d),
            "pure3d_full_quat": _cv_3d_lr_custom_folds(cols_full_q, folds_3d),
            "pure3d_quat_no_phi": _cv_3d_lr_custom_folds(["s1_burial_packing_3d", "s2_coiled_coil_heptad", "s5_catalytic_powerstroke_3d", "gnm_strain_norm", "s6_dda_transport_3d", "s7_lis1_cortical_3d", "s8_mtbd_tubulin_3d"], folds_3d),
            "pure3d_clean_partner": _cv_3d_lr_custom_folds(["s1_burial_packing_3d", "s2_coiled_coil_heptad", "s5_catalytic_powerstroke_3d", "s4_phi_interface_3d", "gnm_strain_norm", "delta_phi_opening_A", "s6_extrinsic_dda", "s7_lis1_cortical_3d", "s8_mtbd_tubulin_3d"], folds_3d),
        }
        est_3d, boot_3d, n_val_3d = v9.paired_cluster_bootstrap_auroc(y, g_3d_lbl, vecs_3d_cv, n_boot=20000, seed=20261218)
        models_3d_out = {}
        for k_m, arr_m in vecs_3d_cv.items():
            lo_m, hi_m = np.quantile(boot_3d[k_m], [0.025, 0.975])
            m_ent = {
                "auroc": round(float(est_3d[k_m]), 4),
                "ci95_lo": round(float(lo_m), 4),
                "ci95_hi": round(float(hi_m), 4),
                "ap": round(float(average_precision_score(y, arr_m)), 4),
            }
            if k_m in ("Baseline", "Ensemble"):
                m_ent["logloss"] = round(float(log_loss(y, np.clip(arr_m, 1e-15, 1.0 - 1e-15))), 4)
                m_ent["brier"] = round(float(brier_score_loss(y, arr_m)), 4)
            models_3d_out[k_m] = m_ent
        contrasts_3d_out = {}
        for tm, rm in [
            ("Ensemble", "AlphaMissense"), ("Ensemble", "REVEL"), ("Ensemble", "Baseline"),
            ("Baseline", "AlphaMissense"), ("pure3d_full_quat", "pure3d_mono"),
            ("pure3d_full_quat", "pure3d_dimer"), ("pure3d_quat_no_phi", "pure3d_mono"),
            ("pure3d_clean_partner", "pure3d_mono"), ("pure3d_clean_partner", "pure3d_dimer"),
        ]:
            db_3 = boot_3d[tm] - boot_3d[rm]
            lo_3, hi_3 = np.quantile(db_3, [0.025, 0.975])
            contrasts_3d_out[f"{tm}_minus_{rm}"] = {"delta": round(float(est_3d[tm] - est_3d[rm]), 4), "ci95_lo": round(float(lo_3), 4), "ci95_hi": round(float(hi_3), 4)}

        # Audit residual 1D <=30 AA overlap inside 52-group 3D-CV and residual 3D <=10 A overlap inside 34-group 30-AA-CV
        diff_f3d = folds_3d[:, None] != folds_3d[None, :]
        cf_3dcv_1d30 = diff_f3d & (d1d_mat <= 30)
        _, _, folds_30aa = make_strict_union_folds(bm, 30)
        diff_f30 = folds_30aa[:, None] != folds_30aa[None, :]
        cf_30cv_3d10 = diff_f30 & (dmat_union <= 10.0)
        cross_fold_overlap_audit["in_52grp_3d_cv_n_alleles_crossfold_1d_le_30aa"] = int(cf_3dcv_1d30.any(axis=1).sum())
        cross_fold_overlap_audit["in_52grp_3d_cv_n_pairs_crossfold_1d_le_30aa"] = int((cf_3dcv_1d30 & tri_u).sum())
        cross_fold_overlap_audit["in_34grp_30aa_cv_n_alleles_crossfold_3d_le_10A"] = int(cf_30cv_3d10.any(axis=1).sum())
        cross_fold_overlap_audit["in_34grp_30aa_cv_n_pairs_crossfold_3d_le_10A"] = int((cf_30cv_3d10 & tri_u).sum())

        spatial_3d_union_cv_10A = {
            "radius_3d_A": 10.0,
            "n_components": int(n_comp_3d),
            "valid_resamples": int(n_val_3d),
            "cross_fold_overlap_audit": cross_fold_overlap_audit,
            "models": models_3d_out,
            "contrasts": contrasts_3d_out,
        }

        # Joint 1D (<= 30 AA) U 3D (<= 10 A OFF U ON) U original 86 components union CV (K1: 21 groups, zero 1D or 3D cross-fold overlap)
        p_jnt = list(range(n_bm))
        def _fj(x: int) -> int:
            while p_jnt[x] != x:
                p_jnt[x] = p_jnt[p_jnt[x]]
                x = p_jnt[x]
            return x
        def _uj(a: int, b: int) -> None:
            ra, rb = _fj(a), _fj(b)
            if ra != rb:
                p_jnt[ra] = rb
        by_spj: dict[str, int] = {}
        for i, sp in enumerate(g):
            if sp in by_spj:
                _uj(i, by_spj[sp])
            else:
                by_spj[sp] = i
        dmat_union_sym = np.minimum(dmat_union, dmat_union.T)
        ji_arr, jj_arr = np.where(((dmat_union_sym <= 10.0) | (d1d_mat <= 30)) & tri_u)
        for i, j in zip(ji_arr.tolist(), jj_arr.tolist()):
            _uj(i, j)
        roots_j = [_fj(i) for i in range(n_bm)]
        uniq_rj = sorted(set(roots_j))
        rmap_j = {r: idx for idx, r in enumerate(uniq_rj)}
        comp_j = np.array([rmap_j[r] for r in roots_j], dtype=int)
        n_comp_j = len(uniq_rj)
        c_stats_j = [(c, int((y[comp_j == c] == 1).sum()), int((y[comp_j == c] == 0).sum())) for c in range(n_comp_j)]
        c_stats_j.sort(key=lambda t: (t[1] + t[2], t[1]), reverse=True)
        fpj, fbj = [0] * 5, [0] * 5
        c2fj = {}
        for c, npc, nbc in c_stats_j:
            bf = min(range(5), key=lambda ff: (fpj[ff] + npc) ** 2 + (fbj[ff] + nbc) ** 2)
            c2fj[c] = bf
            fpj[bf] += npc
            fbj[bf] += nbc
        folds_j = np.array([c2fj[c] for c in comp_j], dtype=int)
        assert not ((folds_j[:, None] != folds_j[None, :]) & ((dmat_union_sym <= 10.0) | (d1d_mat <= 30))).any(), "Joint 1D/3D leakage!"
        g_j_lbl = np.array([f"JOINT30AA3D10A_{c:03d}" for c in comp_j])
        bm_j = bm.copy()
        bm_j["spatial_component_id"] = g_j_lbl
        bm_j["cv_fold_5"] = folds_j
        oof_int_j, _, _ = v9.run_integrative_cv(bm_j, all_ms, v9.STRUCT_COL)
        vecs_j_cv = {
            "AlphaMissense": bm_j["ext_alphamissense"].to_numpy(dtype=float),
            "REVEL": bm_j["ext_revel"].to_numpy(dtype=float),
            "Baseline": oof_int_j["stage0_t1a_loco_am"].to_numpy(dtype=float),
            "Ensemble": oof_int_j["stage1c_oof_stacker"].to_numpy(dtype=float),
            "pure3d_mono": _cv_3d_lr_custom_folds(cols_mono_q, folds_j),
            "pure3d_dimer": _cv_3d_lr_custom_folds(["s1_burial_packing_3d", "s2_coiled_coil_heptad", "s5_catalytic_powerstroke_3d", "s4_phi_interface_3d", "gnm_strain_norm", "delta_phi_opening_A"], folds_j),
            "pure3d_full_quat": _cv_3d_lr_custom_folds(cols_full_q, folds_j),
            "pure3d_clean_partner": _cv_3d_lr_custom_folds(["s1_burial_packing_3d", "s2_coiled_coil_heptad", "s5_catalytic_powerstroke_3d", "s4_phi_interface_3d", "gnm_strain_norm", "delta_phi_opening_A", "s6_extrinsic_dda", "s7_lis1_cortical_3d", "s8_mtbd_tubulin_3d"], folds_j),
        }
        est_j, boot_j, n_val_j = v9.paired_cluster_bootstrap_auroc(y, g_j_lbl, vecs_j_cv, n_boot=20000, seed=20261218)
        models_j_out = {}
        for k_m, arr_m in vecs_j_cv.items():
            lo_m, hi_m = np.quantile(boot_j[k_m], [0.025, 0.975])
            m_ent = {
                "auroc": round(float(est_j[k_m]), 4),
                "ci95_lo": round(float(lo_m), 4),
                "ci95_hi": round(float(hi_m), 4),
                "ap": round(float(average_precision_score(y, arr_m)), 4),
            }
            if k_m in ("Baseline", "Ensemble"):
                m_ent["logloss"] = round(float(log_loss(y, np.clip(arr_m, 1e-15, 1.0 - 1e-15))), 4)
                m_ent["brier"] = round(float(brier_score_loss(y, arr_m)), 4)
            models_j_out[k_m] = m_ent
        contrasts_j_out = {}
        for tm, rm in [
            ("Ensemble", "AlphaMissense"), ("Ensemble", "REVEL"), ("Ensemble", "Baseline"),
            ("Baseline", "AlphaMissense"), ("pure3d_full_quat", "pure3d_mono"),
            ("pure3d_full_quat", "pure3d_dimer"), ("pure3d_clean_partner", "pure3d_mono"),
            ("pure3d_clean_partner", "pure3d_dimer"),
        ]:
            db_j = boot_j[tm] - boot_j[rm]
            lo_j, hi_j = np.quantile(db_j, [0.025, 0.975])
            contrasts_j_out[f"{tm}_minus_{rm}"] = {"delta": round(float(est_j[tm] - est_j[rm]), 4), "ci95_lo": round(float(lo_j), 4), "ci95_hi": round(float(hi_j), 4)}
        joint_1d30_3d10_union_cv = {
            "radius_1d_aa": 30,
            "radius_3d_A": 10.0,
            "n_components": int(n_comp_j),
            "valid_resamples": int(n_val_j),
            "models": models_j_out,
            "contrasts": contrasts_j_out,
        }

        # K2: Partner feature decomposition (s6 extrinsic Dynactin/Adaptor vs constitutive 9BLY IC/LIC; s8 MTBD domain flag & major_region control)
        # M5: Matched un-gated s4_phi (holding d0=3.5, tau=3.0 & chem identical); M6: Apo-Phi-only (9BLY/5NUG/5OWO) & OFF-only/ON-only GNM
        s6_pos_bm = bm_s2c["s6_dda_transport_3d"] > 0
        s6_prov_bm = bm_s2c.loc[s6_pos_bm, "nmd_transport_contact_provenance"].astype(str).str.extract(r"([0-9][A-Z0-9]{3})")[0].value_counts().to_dict()
        cols_dimer_base = ["s1_burial_packing_3d", "s2_coiled_coil_heptad", "s5_catalytic_powerstroke_3d", "s4_phi_interface_3d", "gnm_strain_norm", "delta_phi_opening_A"]
        k2_vecs = {
            "oof_mono": oof_fair_mono,
            "oof_dimer": oof_homodimer_self,
            "oof_full_quat": oof_full_quat_3d,
            "oof_dimer_plus_s6_dyn": _cv_3d_lr(cols_dimer_base + ["s6_dynactin_only"]),
            "oof_dimer_plus_s6_adap": _cv_3d_lr(cols_dimer_base + ["s6_cargo_adapter_only"]),
            "oof_dimer_plus_s6_ext_dda": _cv_3d_lr(cols_dimer_base + ["s6_extrinsic_dda"]),
            "oof_dimer_plus_s6_acc": _cv_3d_lr(cols_dimer_base + ["s6_constitutive_acc"]),
            "oof_dimer_plus_s6_9bly": _cv_3d_lr(cols_dimer_base + ["s6_9bly_only"]),
            "oof_clean_partner_3d": _cv_3d_lr(cols_dimer_base + ["s6_extrinsic_dda", "s7_lis1_cortical_3d", "s8_mtbd_tubulin_3d"]),
            "oof_clean_partner_no_phi": _cv_3d_lr(["s1_burial_packing_3d", "s2_coiled_coil_heptad", "s5_catalytic_powerstroke_3d", "gnm_strain_norm", "s6_extrinsic_dda", "s7_lis1_cortical_3d", "s8_mtbd_tubulin_3d"]),
            "oof_dimer_plus_is_mtbd": _cv_3d_lr(cols_dimer_base + ["is_mtbd_6rzb"]),
            "oof_dimer_plus_s8": oof_dimer_plus_s8,
            "oof_dimer_plus_s8_dist_only": _cv_3d_lr(cols_dimer_base + ["s8_dist_only"]),
            "oof_mono_plus_reg": _cv_3d_lr(cols_mono_q + reg_cols_bm),
            "oof_dimer_plus_reg": _cv_3d_lr(cols_dimer_base + reg_cols_bm),
            "oof_full_quat_plus_reg": _cv_3d_lr(cols_full_q + reg_cols_bm),
            "oof_clean_partner_plus_reg": _cv_3d_lr(cols_dimer_base + ["s6_extrinsic_dda", "s7_lis1_cortical_3d", "s8_mtbd_tubulin_3d"] + reg_cols_bm),
            "oof_dimer_plus_s8_plus_reg": _cv_3d_lr(cols_dimer_base + ["s8_mtbd_tubulin_3d"] + reg_cols_bm),
            "oof_dimer_plus_s8_dist_plus_reg": _cv_3d_lr(cols_dimer_base + ["s8_dist_only"] + reg_cols_bm),
            "oof_homodimer_ungated_matched": _cv_3d_lr(["s1_burial_packing_3d", "s2_coiled_coil_heptad", "s5_catalytic_powerstroke_3d", "s4_phi_ungated_matched", "gnm_strain_norm"]),
            "oof_full_quat_ungated_matched": _cv_3d_lr(["s1_burial_packing_3d", "s2_coiled_coil_heptad", "s5_catalytic_powerstroke_3d", "s4_phi_ungated_matched", "gnm_strain_norm", "s6_dda_transport_3d", "s7_lis1_cortical_3d", "s8_mtbd_tubulin_3d"]),
            "oof_quat_gnm_off_only": _cv_3d_lr(["s1_burial_packing_3d", "s2_coiled_coil_heptad", "s5_catalytic_powerstroke_3d", "s4_phi_interface_3d", "gnm_homodimer_off_v35", "delta_phi_opening_A", "s6_dda_transport_3d", "s7_lis1_cortical_3d", "s8_mtbd_tubulin_3d"]),
            "oof_quat_gnm_on_only": _cv_3d_lr(["s1_burial_packing_3d", "s2_coiled_coil_heptad", "s5_catalytic_powerstroke_3d", "s4_phi_interface_3d", "gnm_homodimer_on_v35", "delta_phi_opening_A", "s6_dda_transport_3d", "s7_lis1_cortical_3d", "s8_mtbd_tubulin_3d"]),
        }
        est_k2, boot_k2, _ = v9.paired_cluster_bootstrap_auroc(y, g, k2_vecs, n_boot=20000, seed=20261218)
        k2_models_out = {
            k_m: {
                "auroc": round(float(est_k2[k_m]), 4),
                "ci95_lo": round(float(np.quantile(boot_k2[k_m], 0.025)), 4),
                "ci95_hi": round(float(np.quantile(boot_k2[k_m], 0.975)), 4),
            }
            for k_m in k2_vecs
        }
        k2_deltas_out = {}
        for tm, rm in [
            ("oof_dimer_plus_s6_dyn", "oof_dimer"),
            ("oof_dimer_plus_s6_adap", "oof_dimer"),
            ("oof_dimer_plus_s6_ext_dda", "oof_dimer"),
            ("oof_dimer_plus_s6_acc", "oof_dimer"),
            ("oof_dimer_plus_s6_9bly", "oof_dimer"),
            ("oof_clean_partner_3d", "oof_dimer"),
            ("oof_clean_partner_3d", "oof_mono"),
            ("oof_clean_partner_no_phi", "oof_mono"),
            ("oof_dimer_plus_is_mtbd", "oof_dimer"),
            ("oof_dimer_plus_s8", "oof_dimer"),
            ("oof_dimer_plus_s8_dist_only", "oof_dimer"),
            ("oof_full_quat_plus_reg", "oof_mono_plus_reg"),
            ("oof_clean_partner_plus_reg", "oof_mono_plus_reg"),
            ("oof_dimer_plus_s8_plus_reg", "oof_dimer_plus_reg"),
            ("oof_dimer_plus_s8_dist_plus_reg", "oof_dimer_plus_reg"),
            ("oof_homodimer_ungated_matched", "oof_mono"),
            ("oof_full_quat_ungated_matched", "oof_mono"),
            ("oof_quat_gnm_off_only", "oof_mono"),
            ("oof_quat_gnm_on_only", "oof_mono"),
        ]:
            dk2 = boot_k2[tm] - boot_k2[rm]
            k2_deltas_out[f"{tm}_minus_{rm}"] = {
                "delta": round(float(est_k2[tm] - est_k2[rm]), 4),
                "ci95_lo": round(float(np.quantile(dk2, 0.025)), 4),
                "ci95_hi": round(float(np.quantile(dk2, 0.975)), 4),
            }
        # Within-MTBD (n=16 with 6RZB coverage) decomposition
        m_mtbd = bm_s2c["is_mtbd_6rzb"].to_numpy() == 1.0
        within_mtbd_16 = {
            "n": int(m_mtbd.sum()),
            "n_p": int((y[m_mtbd] == 1).sum()),
            "n_b": int((y[m_mtbd] == 0).sum()),
            "homodimer_oof_auroc": round(float(roc_auc_score(y[m_mtbd], oof_homodimer_self[m_mtbd])), 4),
            "s8_mtbd_tubulin_auroc": round(float(roc_auc_score(y[m_mtbd], bm_s2c.loc[m_mtbd, "s8_mtbd_tubulin_3d"])), 4),
            "s8_dist_only_auroc": round(float(roc_auc_score(y[m_mtbd], bm_s2c.loc[m_mtbd, "s8_dist_only"])), 4),
            "chem_only_auroc": round(float(roc_auc_score(y[m_mtbd], bm_s2c.loc[m_mtbd, "chem_s8_only"])), 4),
        }
        # Apo-Phi-only (9BLY + 5NUG + 5OWO, excluding Lis1-condition 9E0Z/9E10) enrichment on benchmark
        off_prov_bm = bm_s2c["homodimer_off_contact_provenance"].astype(str)
        m_apo_phi = off_prov_bm.str.contains(r"9BLY|5NUG|5OWO", regex=True).to_numpy() & bm_s2c["d_homodimer_off_phi_native_A"].notna().to_numpy()
        m_9e0z_bm = off_prov_bm.str.contains("9E0Z").to_numpy() & bm_s2c["d_homodimer_off_phi_native_A"].notna().to_numpy()
        d_apo = bm_s2c.loc[m_apo_phi, "d_homodimer_off_phi_native_A"].to_numpy(dtype=float)
        y_apo = y[m_apo_phi]
        g_apo = g[m_apo_phi]
        reg_apo = bm_s2c.loc[m_apo_phi, "major_region"].fillna("Other").astype(str).to_numpy()
        apo_phi_only_audit = {
            "n_9e0z_in_4547_off_positions": int(s2c["homodimer_off_contact_provenance"].astype(str).str.contains("9E0Z").sum()),
            "pct_9e0z_in_4547_off_positions": round(100.0 * float(s2c["homodimer_off_contact_provenance"].astype(str).str.contains("9E0Z").sum() / 4547.0), 1),
            "n_9e0z_in_349_bm_alleles": int(m_9e0z_bm.sum()),
            "n_apo_phi_bm_alleles": int(m_apo_phi.sum()),
            "n_apo_phi_groups": int(len(set(g_apo))),
            "apo_phi_median_P_A": round(float(np.median(d_apo[y_apo == 1])), 2),
            "apo_phi_median_B_A": round(float(np.median(d_apo[y_apo == 0])), 2),
            "apo_phi_le_10A_p_in": int(((y_apo == 1) & (d_apo <= 10.0)).sum()),
            "apo_phi_le_10A_p_tot": int((y_apo == 1).sum()),
            "apo_phi_le_10A_b_in": int(((y_apo == 0) & (d_apo <= 10.0)).sum()),
            "apo_phi_le_10A_b_tot": int((y_apo == 0).sum()),
        }
        or_apo, p_apo = fisher_exact([
            [apo_phi_only_audit["apo_phi_le_10A_p_in"], apo_phi_only_audit["apo_phi_le_10A_p_tot"] - apo_phi_only_audit["apo_phi_le_10A_p_in"]],
            [apo_phi_only_audit["apo_phi_le_10A_b_in"], apo_phi_only_audit["apo_phi_le_10A_b_tot"] - apo_phi_only_audit["apo_phi_le_10A_b_in"]],
        ])
        apo_phi_only_audit["apo_phi_le_10A_crude_or"] = round(float(or_apo), 2)
        apo_phi_only_audit["apo_phi_le_10A_fisher_p"] = float(f"{p_apo:.3e}")
        # Domain-adjusted MH-OR on Apo-Phi-only subset
        mh_n_a, mh_d_a = 0.0, 0.0
        for rg in np.unique(reg_apo):
            rm = reg_apo == rg
            a_r = int(((y_apo == 1) & (d_apo <= 10.0) & rm).sum())
            b_r = int(((y_apo == 1) & (d_apo > 10.0) & rm).sum())
            c_r = int(((y_apo == 0) & (d_apo <= 10.0) & rm).sum())
            d_r = int(((y_apo == 0) & (d_apo > 10.0) & rm).sum())
            if a_r + b_r + c_r + d_r > 0:
                mh_n_a += (a_r * d_r) / (a_r + b_r + c_r + d_r)
                mh_d_a += (b_r * c_r) / (a_r + b_r + c_r + d_r)
        apo_phi_only_audit["apo_phi_le_10A_mh_or"] = round(float(mh_n_a / mh_d_a), 2) if mh_d_a > 0 else None
        # Univariate OFF-only vs ON-only GNM AUROCs
        gnm_state_split = {
            "mono_off_auroc": round(float(roc_auc_score(y, gnm_mono_off_bm)), 4),
            "mono_on_auroc": round(float(roc_auc_score(y, gnm_mono_on_bm)), 4),
            "mono_50_50_auroc": round(float(roc_auc_score(y, gnm_mono_bm)), 4),
            "dimer_off_v35_auroc": round(float(roc_auc_score(y, gnm_dim_off_bm)), 4),
            "dimer_on_v35_auroc": round(float(roc_auc_score(y, gnm_dim_on_bm)), 4),
            "dimer_50_50_v35_auroc": round(float(roc_auc_score(y, gnm_dim_v35_bm)), 4),
        }
        h306_idx_k2 = int(np.flatnonzero(bm_s2c["hgvs_p"].eq("p.His306Arg"))[0])
        partner_feature_decomposition_and_domain_control = {
            "s6_4646_le_10A_counts": {
                "d_accessory": int((s2c["d_accessory_native_A"] <= 10.0).sum()),
                "d_dynactin": int((s2c["d_dynactin_native_A"] <= 10.0).sum()),
                "d_cargo_adapter": int((s2c["d_cargo_adapter_native_A"] <= 10.0).sum()),
                "d_nmd_transport_union": int((s2c["d_nmd_transport_native_A"] <= 10.0).sum()),
            },
            "s6_benchmark_gt0_n": int(s6_pos_bm.sum()),
            "s6_benchmark_gt0_by_pdb": {str(k): int(v) for k, v in s6_prov_bm.items()},
            "s6_benchmark_9bly_pct": round(100.0 * float(s6_prov_bm.get("9BLY", 0) / max(1, int(s6_pos_bm.sum()))), 1),
            "s6_benchmark_6f1t_pct": round(100.0 * float(s6_prov_bm.get("6F1T", 0) / max(1, int(s6_pos_bm.sum()))), 1),
            "p_His306Arg_s6_dynactin_only": round(float(bm_s2c.iloc[h306_idx_k2]["s6_dynactin_only"]), 4),
            "p_His306Arg_clean_partner_oof": round(float(k2_vecs["oof_clean_partner_3d"][h306_idx_k2]), 4),
            "models": k2_models_out,
            "paired_deltas": k2_deltas_out,
            "within_mtbd_16": within_mtbd_16,
            "apo_phi_only_audit": apo_phi_only_audit,
            "gnm_state_split": gnm_state_split,
        }

        # MCD StandardScaler zero-inflation extrapolation audit (M3: unified with run_v9_integrative_and_s16.py 50-rep (aa_pos-1)//100)
        # plus EPV calculation and bounded-feature sensitivity (drop_first=True, no StandardScaler on [0,1] structural scores)
        m8_q_mat = q[["aa_pos"] + v9.MECH_8_FEATURES].to_numpy(dtype=float)
        max_z_59 = 0.0
        for rep_z in range(50):
            for tr_z, te_z in GroupKFold(n_splits=5, shuffle=True, random_state=20261218 + rep_z).split(D_mat, yq, q["prim_grp_59"].to_numpy()):
                z_te = StandardScaler().fit(m8_q_mat[tr_z]).transform(m8_q_mat[te_z])
                max_z_59 = max(max_z_59, float(np.max(np.abs(z_te))))
        # Exact 100-AA block grouping matching run_v9_integrative_and_s16.py: (aa_pos - 1) // 100 unified with spatial_component_id & 50 repeats
        z_blk = np.arange(len(q))
        blk100_raw = ((q["aa_pos"].astype(int) - 1) // 100)
        for sub_b in [q["aa_pos"], q["spatial_component_id"], blk100_raw]:
            for _, idx_b in sub_b.groupby(sub_b).groups.items():
                seen_b = z_blk[idx_b].copy()
                z_blk[np.isin(z_blk, seen_b)] = min(seen_b)
        grp_blk100 = pd.factorize(z_blk)[0]
        max_z_100 = 0.0
        D_mat_df = pd.get_dummies(q["major_region"], drop_first=True, dtype=float).to_numpy(dtype=float)
        p_blk_scaled = np.zeros((50, len(q)))
        p_blk_bounded = np.zeros((50, len(q)))
        pos_q = q[["aa_pos"]].to_numpy(dtype=float)
        m8_only = q[v9.MECH_8_FEATURES].to_numpy(dtype=float)
        for rep_z in range(50):
            for tr_z, te_z in GroupKFold(n_splits=5, shuffle=True, random_state=20261218 + rep_z).split(D_mat, yq, grp_blk100):
                sc_z = StandardScaler().fit(m8_q_mat[tr_z])
                z_all = sc_z.transform(m8_q_mat)
                max_z_100 = max(max_z_100, float(np.max(np.abs(z_all[te_z]))))
                xm_sc = np.c_[D_mat, z_all]
                p_blk_scaled[rep_z, te_z] = v9._make_lr(C=0.5, max_iter=500, tol=1e-8).fit(xm_sc[tr_z], yq[tr_z]).predict_proba(xm_sc[te_z])[:, 1]
                # Bounded-feature sensitivity: drop_first=True dummies + scaled aa_pos + raw [0,1] M8 (no StandardScaler on zero-inflated [0,1] scores)
                sc_pos = StandardScaler().fit(pos_q[tr_z])
                xm_bd = np.c_[D_mat_df, sc_pos.transform(pos_q), m8_only]
                p_blk_bounded[rep_z, te_z] = v9._make_lr(C=0.5, max_iter=500, tol=1e-8).fit(xm_bd[tr_z], yq[tr_z]).predict_proba(xm_bd[te_z])[:, 1]
        ll_blk_scaled = float(np.mean([log_loss(yq, np.clip(p_blk_scaled[r], 1e-15, 1 - 1e-15)) for r in range(50)]))
        ll_blk_bounded = float(np.mean([log_loss(yq, np.clip(p_blk_bounded[r], 1e-15, 1 - 1e-15)) for r in range(50)]))
        auc_blk_bounded = float(np.mean([roc_auc_score(yq, p_blk_bounded[r]) for r in range(50)]))
        mcd_scaler_extrapolation_audit = {
            "primary_59group_50rep_max_abs_z": round(max_z_59, 1),
            "block_100aa_50rep_n_groups": int(len(set(grp_blk100))),
            "block_100aa_50rep_max_abs_z": round(max_z_100, 1),
            "block_100aa_scaled_mean_logloss": round(ll_blk_scaled, 2),
            "block_100aa_bounded_unscaled_m8_mean_logloss": round(ll_blk_bounded, 4),
            "block_100aa_bounded_unscaled_m8_mean_auroc": round(auc_blk_bounded, 4),
            "epv_per_fold_minority_nm": {
                "n96_nm_per_train_fold": round(43 * 0.8, 1),
                "domain_pos_plus_M8_p15_epv": round((43 * 0.8) / 15.0, 2),
                "domain_pos_AM_REVEL_plus_M8_p17_epv": round((43 * 0.8) / 17.0, 2),
                "full_plus_AG5_p22_epv": round((43 * 0.8) / 22.0, 2),
                "plp_1star_n49_nm_per_train_fold": round(22 * 0.8, 1),
                "plp_1star_n49_plus_M8_epv": round((22 * 0.8) / 15.0, 2),
            },
        }

        hd_vecs = {
            "s1_packing": s1_p,
            "fair_mono_det": fair_mono_det,
            "homodimer_self_det": homodimer_self_det,
            "full_native_3d_det": full_3d_v,
            "gnm_monomer_4646aa": gnm_mono_bm,
            "gnm_monomer_off_4646aa": gnm_mono_off_bm,
            "gnm_homodimer": gnm_v,
            "gnm_homodimer_v35": gnm_dim_v35_bm,
            "oof_fair_mono": oof_fair_mono,
            "oof_homodimer_self": oof_homodimer_self,
            "oof_full_quaternary_3d": oof_full_quat_3d,
            "oof_full_quat_mono_gnm": oof_full_quat_mono_gnm,
            "oof_full_quat_v35_dim_gnm": oof_full_quat_v35_dim_gnm,
            "oof_dimer_plus_s6": oof_dimer_plus_s6,
            "oof_dimer_plus_s7": oof_dimer_plus_s7,
            "oof_dimer_plus_s8": oof_dimer_plus_s8,
            "oof_dimer_plus_s6_s8": oof_dimer_plus_s6_s8,
            "oof_quat_no_phi_dphi": oof_quat_no_phi_dphi,
            "oof_quat_no_phi_dphi_mono_gnm": oof_quat_no_phi_dphi_mono_gnm,
            "oof_homodimer_ungated_exp": oof_homodimer_ungated_exp,
            "oof_full_quat_ungated_exp": oof_full_quat_ungated_exp,
        }
        est_hd, boot_hd, _ = v9.paired_cluster_bootstrap_auroc(y, g, hd_vecs, n_boot=20000, seed=20261218)
        hd_models = {}
        for k in hd_vecs:
            lo, hi = np.quantile(boot_hd[k], [0.025, 0.975])
            hd_models[k] = {"auroc": round(float(est_hd[k]), 4), "ci95_lo": round(float(lo), 4), "ci95_hi": round(float(hi), 4)}
        hd_deltas = {}
        for a, b in [
            ("homodimer_self_det", "fair_mono_det"),
            ("full_native_3d_det", "fair_mono_det"),
            ("full_native_3d_det", "s1_packing"),
            ("oof_homodimer_self", "oof_fair_mono"),
            ("oof_full_quaternary_3d", "oof_homodimer_self"),
            ("oof_full_quaternary_3d", "oof_fair_mono"),
            ("oof_full_quaternary_3d", "oof_full_quat_mono_gnm"),
            ("oof_full_quat_v35_dim_gnm", "oof_full_quat_mono_gnm"),
            ("oof_dimer_plus_s6", "oof_homodimer_self"),
            ("oof_dimer_plus_s7", "oof_homodimer_self"),
            ("oof_dimer_plus_s8", "oof_homodimer_self"),
            ("oof_dimer_plus_s6_s8", "oof_homodimer_self"),
            ("oof_quat_no_phi_dphi", "oof_full_quaternary_3d"),
            ("oof_quat_no_phi_dphi", "oof_fair_mono"),
            ("oof_homodimer_ungated_exp", "oof_fair_mono"),
            ("oof_full_quat_ungated_exp", "oof_fair_mono"),
        ]:
            d = boot_hd[a] - boot_hd[b]
            lo, hi = np.quantile(d, [0.025, 0.975])
            hd_deltas[f"{a}_minus_{b}"] = {
                "delta": round(float(est_hd[a] - est_hd[b]), 4),
                "ci95_lo": round(float(lo), 4),
                "ci95_hi": round(float(hi), 4),
            }

        # Interchain OFF-Phi native distance + allele Fisher, Mantel-Haenszel domain-adjusted OR, and 85-cluster bootstrap CI
        d_off = bm_s2c["d_homodimer_off_phi_native_A"]
        ok_off = d_off.notna()
        u_off = mannwhitneyu(d_off[ok_off & (y == 1)], d_off[ok_off & (y == 0)], alternative="two-sided")
        off_df = bm_s2c.loc[ok_off].copy().reset_index(drop=True)
        y_off = off_df["label_clinvar_1star"].astype(int).to_numpy()
        g_off = off_df["spatial_component_id"].astype(str).to_numpy()
        reg_off = off_df["major_region"].fillna("Other").astype(str).to_numpy()
        d_off_arr = off_df["d_homodimer_off_phi_native_A"].to_numpy(dtype=float)
        uniq_g_off = np.unique(g_off)
        g_off_idx = [np.flatnonzero(g_off == ug) for ug in uniq_g_off]
        rng_ic = np.random.default_rng(20261220)
        n_boot_ic = 10000
        draws_ic = rng_ic.integers(0, len(uniq_g_off), size=(n_boot_ic, len(uniq_g_off)))

        interchain_enrichment = {}
        for thr in (5, 8, 10):
            in_t = d_off_arr <= thr
            p_in = int(((y_off == 1) & in_t).sum())
            p_tot = int((y_off == 1).sum())
            b_in = int(((y_off == 0) & in_t).sum())
            b_tot = int((y_off == 0).sum())
            or_v, pv = fisher_exact([[p_in, p_tot - p_in], [b_in, b_tot - b_in]])
            # Domain-adjusted Mantel-Haenszel OR across major_region strata
            mh_num, mh_den = 0.0, 0.0
            for reg in np.unique(reg_off):
                rm = reg_off == reg
                a_r = int(((y_off == 1) & in_t & rm).sum())
                b_r = int(((y_off == 1) & (~in_t) & rm).sum())
                c_r = int(((y_off == 0) & in_t & rm).sum())
                d_r = int(((y_off == 0) & (~in_t) & rm).sum())
                n_r = a_r + b_r + c_r + d_r
                if n_r > 0:
                    mh_num += (a_r * d_r) / n_r
                    mh_den += (b_r * c_r) / n_r
            mh_or = mh_num / mh_den if mh_den > 0 else float("nan")
            # 85-cluster bootstrap CIs separately for unadjusted crude OR and domain-adjusted Mantel-Haenszel OR
            boot_crude_ors = []
            boot_mh_ors = []
            for b_i in range(n_boot_ic):
                idxs = np.concatenate([g_off_idx[j] for j in draws_ic[b_i]])
                yb, tb, rb = y_off[idxs], in_t[idxs], reg_off[idxs]
                ap = int(((yb == 1) & tb).sum())
                bp = int(((yb == 1) & (~tb)).sum())
                cp = int(((yb == 0) & tb).sum())
                dp = int(((yb == 0) & (~tb)).sum())
                if bp > 0 and cp > 0 and ap > 0 and dp > 0:
                    boot_crude_ors.append((ap * dp) / (bp * cp))
                elif bp > 0 and dp > 0:
                    boot_crude_ors.append(((ap + 0.5) * (dp + 0.5)) / ((bp + 0.5) * (cp + 0.5)))
                num_b, den_b = 0.0, 0.0
                for reg in np.unique(rb):
                    rm = rb == reg
                    a_r = int(((yb == 1) & tb & rm).sum())
                    b_r = int(((yb == 1) & (~tb) & rm).sum())
                    c_r = int(((yb == 0) & tb & rm).sum())
                    d_r = int(((yb == 0) & (~tb) & rm).sum())
                    n_r = a_r + b_r + c_r + d_r
                    if n_r > 0:
                        num_b += (a_r * d_r) / n_r
                        den_b += (b_r * c_r) / n_r
                if den_b > 0:
                    boot_mh_ors.append(num_b / den_b)
            bo = np.asarray(boot_crude_ors, dtype=float)
            ci_lo_ic, ci_hi_ic = np.quantile(bo, [0.025, 0.975])
            p_boot_ic = 2.0 * min(float(np.mean(bo <= 1.0)), float(np.mean(bo >= 1.0)))
            bmh = np.asarray(boot_mh_ors, dtype=float)
            mh_ci_lo, mh_ci_hi = np.quantile(bmh, [0.025, 0.975])
            interchain_enrichment[f"le_{thr}A"] = {
                "p_in": p_in, "p_tot": p_tot, "p_pct": round(100.0 * p_in / p_tot, 1),
                "b_in": b_in, "b_tot": b_tot, "b_pct": round(100.0 * b_in / b_tot, 1),
                "n_p_groups": int(len(set(g_off[(y_off == 1) & in_t]))),
                "n_b_groups": int(len(set(g_off[(y_off == 0) & in_t]))),
                "or": round(float(or_v), 2),
                "p_value": float(f"{pv:.3e}"),
                "cluster_boot_or_ci95_lo": round(float(ci_lo_ic), 2),
                "cluster_boot_or_ci95_hi": round(float(ci_hi_ic), 2),
                "cluster_boot_p": round(float(p_boot_ic), 4),
                "mh_domain_adjusted_or": round(float(mh_or), 2),
                "cluster_boot_mh_or_ci95_lo": round(float(mh_ci_lo), 2),
                "cluster_boot_mh_or_ci95_hi": round(float(mh_ci_hi), 2),
                "cluster_boot_mh_valid_draws": int(len(bmh)),
                "cluster_boot_n_draws": int(n_boot_ic),
            }

        u_gnm = mannwhitneyu(gnm_v[y == 1], gnm_v[y == 0], alternative="two-sided")
        u_gnm_m = mannwhitneyu(gnm_mono_bm[y == 1], gnm_mono_bm[y == 0], alternative="two-sided")
        dphi_v = bm_s2c["delta_phi_opening_A"].to_numpy(dtype=float)
        u_dphi = mannwhitneyu(dphi_v[y == 1], dphi_v[y == 0], alternative="two-sided")
        # Stratify delta_phi by ON-state coordinate source (native heavy-atom vs 40-deg splay Ca scaffold) + 86-cluster median diff CI
        src_on = bm_s2c["homodimer_on_source_type"].astype(str)
        m_nat_on = src_on.eq("native_heavy_atom").to_numpy()
        m_ca_on = ~m_nat_on
        u_dphi_nat = mannwhitneyu(dphi_v[m_nat_on & (y == 1)], dphi_v[m_nat_on & (y == 0)], alternative="two-sided")
        u_dphi_ca = mannwhitneyu(dphi_v[m_ca_on & (y == 1)], dphi_v[m_ca_on & (y == 0)], alternative="two-sided")
        uniq_g86 = np.unique(g)
        g86_idx = [np.flatnonzero(g == ug) for ug in uniq_g86]
        draws_86 = np.random.default_rng(20261221).integers(0, len(uniq_g86), size=(10000, len(uniq_g86)))
        dphi_med_diffs = []
        for b_i in range(10000):
            idxs = np.concatenate([g86_idx[j] for j in draws_86[b_i]])
            yb, db = y[idxs], dphi_v[idxs]
            if (yb == 1).any() and (yb == 0).any():
                dphi_med_diffs.append(float(np.median(db[yb == 1]) - np.median(db[yb == 0])))
        dphi_ci_lo, dphi_ci_hi = np.quantile(dphi_med_diffs, [0.025, 0.975])

        # Exact p.His306Arg pure-3D percentiles & benign specificity (aligned with Stage 52 oof_full_quat_3d!)
        h306_s2c = s2c.loc[s2c["aa_pos"] == 306].iloc[0]
        h306_idx = int(np.flatnonzero(bm_s2c["hgvs_p"].eq("p.His306Arg"))[0])
        h306_bm = bm_s2c.iloc[h306_idx]
        h306_p3d_det = float(h306_bm["score_track1a_pure3d_det"])
        h306_s6 = float(h306_bm["s6_dda_transport_3d"])
        h306_p3d_oof = float(oof_full_quat_3d[h306_idx])
        h306_dimer_self_oof = float(oof_homodimer_self[h306_idx])
        h306_mono_oof = float(oof_fair_mono[h306_idx])
        h306_legacy_p3d_oof = float(h306_bm["score_m1a_pure3d_oof"])
        h306_m3_oof = float(h306_bm["score_m3_compact_zeroag_oof"])
        b_mask = y == 0
        h306_p3d_pct = round(100.0 * float((full_3d_v <= h306_p3d_det).mean()), 1)
        h306_p3d_b_ge = int((full_3d_v[b_mask] >= h306_p3d_det).sum())
        h306_s6_pct = round(100.0 * float((s6_dda <= h306_s6).mean()), 1)
        h306_s6_b_ge = int((s6_dda[b_mask] >= h306_s6).sum())

        pdb_ids_18 = [
            "5OWO", "9BLZ", "9E0Z", "9BMD", "9BMH", "9BN3", "9BLY", "9E10", "5NUG",
            "6F1T", "6F1U", "7Z8G", "7Z8H", "7Z8I", "6F38", "8PR2", "8DYU", "6RZB",
        ]
        n_on_native_4646 = int(s2c["homodimer_on_source_type"].astype(str).eq("native_heavy_atom").sum())
        n_on_ca_4646 = int(len(s2c) - n_on_native_4646)

        homodimer_3d_impact = {
            "n_benchmark": int(len(bm)),
            "n_spatial_groups": int(bm["spatial_component_id"].nunique()),
            "pdb_ids_18": pdb_ids_18,
            "exp_coverage_of_4646": int(s2c["has_native_exp_coord"].astype(bool).sum()),
            "exp_coverage_pct": round(100.0 * float(s2c["has_native_exp_coord"].astype(bool).mean()), 1),
            "on_state_native_heavy_4646": n_on_native_4646,
            "on_state_ca_scaffold_4646": n_on_ca_4646,
            "on_state_ca_scaffold_pct": round(100.0 * n_on_ca_4646 / 4646.0, 1),
            "models": hd_models,
            "paired_deltas": hd_deltas,
            "interchain_off_phi_native": {
                "n_covered": int(ok_off.sum()),
                "n_spatial_groups": int(len(uniq_g_off)),
                "median_P_A": round(float(d_off[ok_off & (y == 1)].median()), 2),
                "median_B_A": round(float(d_off[ok_off & (y == 0)].median()), 2),
                "auroc": round(float(roc_auc_score(y[ok_off], -d_off[ok_off])), 4),
                "mannwhitney_p": float(f"{u_off.pvalue:.3e}"),
                "enrichment": interchain_enrichment,
            },
            "gnm_monomer_vs_homodimer": {
                "monomer_4646aa_median_P": round(float(np.median(gnm_mono_bm[y == 1])), 4),
                "monomer_4646aa_median_B": round(float(np.median(gnm_mono_bm[y == 0])), 4),
                "monomer_4646aa_auroc": hd_models["gnm_monomer_4646aa"]["auroc"],
                "monomer_4646aa_mannwhitney_p": float(f"{u_gnm_m.pvalue:.3e}"),
                "homodimer_9292aa_median_P": round(float(np.median(gnm_v[y == 1])), 4),
                "homodimer_9292aa_median_B": round(float(np.median(gnm_v[y == 0])), 4),
                "homodimer_9292aa_fold_ratio": round(float(np.median(gnm_v[y == 1]) / np.median(gnm_v[y == 0])), 1),
                "homodimer_9292aa_auroc": hd_models["gnm_homodimer"]["auroc"],
                "homodimer_9292aa_mannwhitney_p": float(f"{u_gnm.pvalue:.3e}"),
                "spearman_mono_vs_homodimer_4646": round(float(spearmanr(gnm_mono_4646, s2c_gnm_arr).statistic), 4),
                "v35_pdb_vs_stored_v20_spearman_4646": round(float(spearmanr(gnm_dim_v35_4646, s2c_gnm_arr).statistic), 4),
                "v35_pdb_vs_stored_v20_n_diff_gt_0p01": int((gnm_v35_vs_stored_diff > 0.01).sum()),
                "v35_pdb_vs_stored_v20_max_diff": round(float(gnm_v35_vs_stored_diff.max()), 4),
                "v35_pdb_homodimer_auroc": hd_models["gnm_homodimer_v35"]["auroc"],
            },
            "delta_phi_opening_A": {
                "all_n": int(len(bm)),
                "median_P_A": round(float(np.median(dphi_v[y == 1])), 2),
                "median_B_A": round(float(np.median(dphi_v[y == 0])), 2),
                "mannwhitney_p": float(f"{u_dphi.pvalue:.3e}"),
                "cluster86_median_diff_ci95_lo": round(float(dphi_ci_lo), 2),
                "cluster86_median_diff_ci95_hi": round(float(dphi_ci_hi), 2),
                "native_heavy_atom_n": int(m_nat_on.sum()),
                "native_median_P_A": round(float(np.median(dphi_v[m_nat_on & (y == 1)])), 2),
                "native_median_B_A": round(float(np.median(dphi_v[m_nat_on & (y == 0)])), 2),
                "native_mannwhitney_p": round(float(u_dphi_nat.pvalue), 4),
                "ca_scaffold_n": int(m_ca_on.sum()),
                "ca_median_P_A": round(float(np.median(dphi_v[m_ca_on & (y == 1)])), 2),
                "ca_median_B_A": round(float(np.median(dphi_v[m_ca_on & (y == 0)])), 2),
                "ca_mannwhitney_p": float(f"{u_dphi_ca.pvalue:.3e}"),
            },
            "p_His306Arg_native_contacts": {
                "d_nmd_transport_native_A": round(float(h306_s2c["d_nmd_transport_native_A"]), 2),
                "d_homodimer_off_phi_native_A": round(float(h306_s2c["d_homodimer_off_phi_native_A"]), 2),
                "delta_phi_opening_A": round(float(h306_s2c["delta_phi_opening_A"]), 2),
                "s6_dda_transport_3d": round(h306_s6, 4),
                "s6_dda_percentile": h306_s6_pct,
                "s6_dda_benign_ge": h306_s6_b_ge,
                "pure3d_det": round(h306_p3d_det, 4),
                "pure3d_det_percentile": h306_p3d_pct,
                "pure3d_det_benign_ge": h306_p3d_b_ge,
                "pure3d_det_spec_pct": round(100.0 * (1.0 - h306_p3d_b_ge / float(int(b_mask.sum()))), 1),
                "pure3d_oof": round(h306_p3d_oof, 4),
                "pure3d_dimer_self_oof": round(h306_dimer_self_oof, 4),
                "pure3d_mono_oof": round(h306_mono_oof, 4),
                "legacy_v32_pure3d_oof_reference": round(h306_legacy_p3d_oof, 4),
                "compact_3d_cons_loco_oof": round(h306_m3_oof, 4),
            },
            "gnm_parameter_sweep": gnm_parameter_sweep,
            "pdb_exclusion_sensitivity": pdb_excl_sensitivity,
        }

        # 6. AC=0 AlphaMissense gap counts around 0.169 & SpliceAI >= 0.20 + Platt vs Logit-SkewNorm 5-tier shifts read from Table S2
        vus_ac0 = all4386[(all4386["clinical_tier_v2"] == "ClinVar_VUS_or_Conflicting") & (all4386["gnomad_ac"] == 0) & all4386["ext_alphamissense"].notna()].copy()
        am_v = vus_ac0["ext_alphamissense"].to_numpy(dtype=float)
        sp_v = vus_ac0["spliceai_max_1d"].fillna(0).to_numpy(dtype=float)
        bm_ac0 = bm[bm["gnomad_ac"] == 0].copy()
        last_b_le_169 = bm_ac0[(bm_ac0["label_clinvar_1star"] == 0) & (bm_ac0["ext_alphamissense"] <= 0.169)].sort_values("ext_alphamissense").iloc[-1]
        next_ctrl_gt_169 = bm_ac0[bm_ac0["ext_alphamissense"] > 0.169].sort_values("ext_alphamissense").iloc[0]

        def _s2_cutoffs(pred: str, method: str) -> tuple[float, float, float, float]:
            row = s2_cal[(s2_cal["predictor"] == pred) & (s2_cal["method"] == method)]
            if len(row) == 0:
                alt = method.replace("86Cluster", "89Cluster")
                row = s2_cal[(s2_cal["predictor"] == pred) & (s2_cal["method"] == alt)]
            assert len(row) == 1, f"Expected unique Table S2 row for {pred}/{method}, got {len(row)}"
            r = row.iloc[0]
            return float(r["bp4_mod"]), float(r["bp4_sup"]), float(r["pp3_sup"]), float(r["pp3_mod"])

        am_platt_c = _s2_cutoffs("AlphaMissense", "Matched_Platt_86Cluster_0p0441")
        am_lskew_c = _s2_cutoffs("AlphaMissense", "Matched_LogitSkewNorm_86Cluster_0p0441")
        rv_platt_c = _s2_cutoffs("REVEL", "Matched_Platt_86Cluster_0p0441")
        rv_lskew_c = _s2_cutoffs("REVEL", "Matched_LogitSkewNorm_86Cluster_0p0441")

        vus_all = all4386[(all4386["clinical_tier_v2"] == "ClinVar_VUS_or_Conflicting") & all4386["ext_alphamissense"].notna() & all4386["ext_revel"].notna()].copy()
        def _t5(vals, bm_m, bm_s, ps, pm):
            out = []
            for v in vals:
                if v >= pm: out.append("PP3_Mod+")
                elif v >= ps: out.append("PP3_Sup")
                elif v <= bm_m: out.append("BP4_Mod")
                elif v <= bm_s: out.append("BP4_Sup")
                else: out.append("None")
            return out
        am_platt_5 = _t5(vus_all["ext_alphamissense"], *am_platt_c)
        am_lskew_5 = _t5(vus_all["ext_alphamissense"], *am_lskew_c)
        rv_platt_5 = _t5(vus_all["ext_revel"], *rv_platt_c)
        rv_lskew_5 = _t5(vus_all["ext_revel"], *rv_lskew_c)
        platt_vs_lskew = {
            "cutoffs_source": "Table_S2_MultiMethod_Calibration_Matrix.csv",
            "am_platt_cutoffs": list(am_platt_c),
            "am_lskew_cutoffs": list(am_lskew_c),
            "revel_platt_cutoffs": list(rv_platt_c),
            "revel_lskew_cutoffs": list(rv_lskew_c),
            "am_pp3_mod_plus_diff": int(sum((x >= am_platt_c[3]) != (x >= am_lskew_c[3]) for x in vus_all["ext_alphamissense"])),
            "revel_pp3_mod_plus_diff": int(sum((x >= rv_platt_c[3]) != (x >= rv_lskew_c[3]) for x in vus_all["ext_revel"])),
            "am_five_tier_diff": int(sum(a != b for a, b in zip(am_platt_5, am_lskew_5))),
            "revel_five_tier_diff": int(sum(a != b for a, b in zip(rv_platt_5, rv_lskew_5))),
        }
        assert platt_vs_lskew["am_five_tier_diff"] > 0 and platt_vs_lskew["revel_five_tier_diff"] > 0  # dynamic v9.5.0 counts

    result = {
        "python": sys.version.split()[0],
        "sklearn": __import__("sklearn").__version__,
        "determinism_all_4378_max_abs_diff": det_all4378,
        "component_wins_of_86": {"logloss": ll_wins, "brier": br_wins},
        "full_ensemble_ablation": ablation_res,
        "full_ensemble_column_drop_ablation": col_drop_ablation_res,
        "coarse_window_integrative_cv": coarse_window_cv,
        "spatial_3d_union_cv_10A": spatial_3d_union_cv_10A,
        "joint_1d30_3d10_union_cv": joint_1d30_3d10_union_cv,
        "partner_feature_decomposition_and_domain_control": partner_feature_decomposition_and_domain_control,
        "baseline_c_calibration_audit": baseline_c_calibration_audit,
        "table2_all11_cv_ppv_cis": table2_all11_cv_ppv_cis,
        "mcd_scaler_extrapolation_audit": mcd_scaler_extrapolation_audit,
        "nested_cv_high_spec_operating_points": nested_summary,
        "table2_integrative_rows": table2_integrative_rows,
        "mcd_41_groups": {
            "n_extra_lit_alleles_added": int(len(q_extra)),
            "n_groups_unified": n_groups_41,
            "ca_scaffold_in_4646": ca_total_4646,
            "ca_scaffold_in_96_mcd": {"total": ca_in_96, "mcd_pos": ca_in_96_mcd, "native_total": native_in_96, "native_mcd_pos": native_in_96_mcd},
            "results": mcd_41_res,
        },
        "mcd_pathogenicity_stratification": mcd_pathogenicity_stratification,
        "homodimer_3d_impact": homodimer_3d_impact,
        "functional_bridged_component_sensitivity": {
            "pool_size": int(len(pool_func)),
            "n_extra_func_alleles": int(len(func_new)),
            "explicit_s17_mapped": missing_ps,
            "arg2720lys_linked_components": r2720_bm_comps,
            "hoang_gt5aa": len(hoang_disj),
            "hoang_bridged_free": hoang_bridged_free,
            "hoang_bridged_free_am_ge_0906": hoang_am_ge,
            "marzo_gt5aa": len(marzo_disj),
            "marzo_bridged_free": marzo_bridged_free,
        },
        "ac0_0169_gap": {
            "last_benign_le_0169": {"hgvs_p": str(last_b_le_169["hgvs_p"]), "am": float(last_b_le_169["ext_alphamissense"])},
            "next_control_gt_0169": {"hgvs_p": str(next_ctrl_gt_169["hgvs_p"]), "am": float(next_ctrl_gt_169["ext_alphamissense"]), "label": int(next_ctrl_gt_169["label_clinvar_1star"])},
            "vus_ac0_le_0169": int((am_v <= 0.169).sum()),
            "vus_ac0_gt_01262_to_0169": int(((am_v > 0.1262) & (am_v <= 0.169)).sum()),
            "vus_ac0_le_0169_spliceai_ge_020": int(((am_v <= 0.169) & (sp_v >= 0.20)).sum()),
        },
        "platt_vs_logit_skew_2085": platt_vs_lskew,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("OPTION_A_CHECKS_RECOMPUTED_OK")
    print("Column-drop ablation:", json.dumps(col_drop_ablation_res, indent=2))
    print("Coarse-window integrative CV:", json.dumps(coarse_window_cv, indent=2))
    print("MCD pathogenicity stratification:", json.dumps(mcd_pathogenicity_stratification, indent=2))


if __name__ == "__main__":
    main()
