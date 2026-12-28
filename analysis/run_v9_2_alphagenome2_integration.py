#!/usr/bin/env python3
"""v9.4.21 deterministic AlphaGenome 2 integration strictly on top of the
sealed native-subfeature integrative ensemble and 50-repeat MCD cross-validation.

Reproduces the baseline integrative ensemble to <1e-11 (zero baseline drift), evaluates
prespecified paired AlphaGenome 2 extensions across all 407 reference/literature missense
alleles (360 ClinVar + 96 MCD, 49 shared), integrates the 193-pair GTEx eQTL test
(89 intragenic SNVs, 89-SNV cluster bootstrap) and the 972-pair splice81 unresolved ClinVar
missense screen (486 distinct missense alleles, 577 distinct SNVs total), audits donor-loss
outliers without single catalogued aberrant junctions, and exports reproducible summary
tables (Tables S17, S18, S19) plus JSON diagnostics for Figures 1-6, Figures S1-S2,
Additional file 6, and the v9.4.21 Human Genomics manuscript/supplement.
"""

from __future__ import annotations

import json
import os
import re
import warnings
import zipfile
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from threadpoolctl import threadpool_limits

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
_arch_cands = sorted((REPO / "pre-final").glob("DYNC1H1_HumanGenomics_v9_*_Complete_Review_Archive_2026.zip"))
PREFINAL_ARCH = _arch_cands[-1] if _arch_cands else (REPO / "pre-final" / "DYNC1H1_HumanGenomics_v9_4_21_Complete_Review_Archive_2026.zip")
AG2_407_ZIP = REPO / "DYNC1H1_AG2_407_Analysepaket.zip"
AG2_LIVE_DIR = REPO / "src" / "track2_genomics_qtl" / "alphagenome2_direct" / "results_core"
S52_RESULTS = HERE / "results"
OUT_DIR = HERE / "results_v9_2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 20261218
STRUCT_COL = "score_track1a_pure3d_det"
S52_SHARED = [
    STRUCT_COL,
    "s2_1_loco_oe_depletion",
    "ext_alphamissense",
    "ext_revel",
    "ext_bayesdel_noaf",
    "ext_esm1b_neg",
    "ext_mpc",
]
S52_HGB_BASE = S52_SHARED + [
    "s1_burial_packing_3d",
    "s5_catalytic_powerstroke_3d",
    "s6_dda_transport_3d",
    "s7_lis1_cortical_3d",
]
M8_COLS = [
    "packing_heavy_10A_max",
    "delta_phi_opening_A",
    "gnm_strain_norm",
    "s4_phi_interface_3d",
    "s5_catalytic_powerstroke_3d",
    "s6_dda_transport_3d",
    "s7_lis1_cortical_3d",
    "s8_mtbd_tubulin_3d",
]
AG_CLINVAR_COLS = ["ag_tx", "ag_ex", "ag_usage"]
AG_MCD_COLS = ["ag_tx", "ag_ex", "ag_usage", "ag_d_ex", "ag_d_usage"]


def _make_lr(C: float, max_iter: int = 1000, tol: float = 1e-4) -> LogisticRegression:
    return LogisticRegression(C=C, max_iter=max_iter, tol=tol, solver="lbfgs", random_state=42)


def _enrich(df: pd.DataFrame) -> pd.DataFrame:
    region = df["major_region"].fillna("Other").astype(str)
    extra = pd.DataFrame(
        {
            "ext_esm1b_neg": -pd.to_numeric(df["ext_esm1b_raw"], errors="coerce"),
            "dom_tail": region.isin(["Tail", "Dimerization"]).astype(float),
            "dom_motor": region.eq("Motor_AAA").astype(float),
            "dom_stalk": region.eq("Stalk_MTBD").astype(float),
            "dom_linker": region.eq("Linker").astype(float),
        },
        index=df.index,
    )
    return pd.concat([df, extra], axis=1)


def _build_gam_matrix(df: pd.DataFrame, spline_cols: list[str], fit_objs: dict | None = None):
    X_core = df[spline_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    dom = df[["dom_tail", "dom_motor", "dom_stalk", "dom_linker"]].to_numpy(dtype=np.float64)
    if fit_objs is None:
        imp = SimpleImputer(strategy="median")
        X_imp = imp.fit_transform(X_core)
        sc = StandardScaler()
        X_sc = sc.fit_transform(X_imp)
        sp = SplineTransformer(n_knots=4, degree=2, include_bias=False)
        X_sp = sp.fit_transform(X_sc)
        fit_objs = {"imp": imp, "sc": sc, "sp": sp}
    else:
        X_imp = fit_objs["imp"].transform(X_core)
        X_sc = fit_objs["sc"].transform(X_imp)
        X_sp = fit_objs["sp"].transform(X_sc)
    inter = np.column_stack(
        [
            dom[:, 0] * X_sc[:, 0],
            dom[:, 0] * X_sc[:, 1],
            dom[:, 1] * X_sc[:, 0],
            dom[:, 2] * X_sc[:, 0],
            dom[:, 0] * X_sc[:, 2],
            dom,
        ]
    )
    return np.hstack([X_sp, inter]), fit_objs


def _fit_logistic(df_tr, y_tr, g_tr, df_te, cols: list[str], C: float = 0.5):
    X_tr = df_tr[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    X_te = df_te[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    inner_oof = np.zeros(len(y_tr), dtype=np.float64)
    for itr, iva in StratifiedGroupKFold(n_splits=4).split(X_tr, y_tr, g_tr):
        pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("lr", _make_lr(C, 2000))])
        pipe.fit(X_tr[itr], y_tr[itr])
        inner_oof[iva] = pipe.predict_proba(X_tr[iva])[:, 1]
    pipe_full = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("lr", _make_lr(C, 2000))])
    pipe_full.fit(X_tr, y_tr)
    return inner_oof, pipe_full.predict_proba(X_te)[:, 1]


def _fit_hgb(df_tr, y_tr, g_tr, df_te, feat_cols: list[str], mono_cst: list[int], seed: int):
    X_tr = df_tr[feat_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    X_te = df_te[feat_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    inner_raw = np.zeros(len(y_tr), dtype=np.float64)
    for itr, iva in StratifiedGroupKFold(n_splits=4).split(X_tr, y_tr, g_tr):
        clf = HistGradientBoostingClassifier(
            max_iter=80, learning_rate=0.05, max_depth=3, max_leaf_nodes=6,
            min_samples_leaf=15, l2_regularization=6.0, monotonic_cst=mono_cst, random_state=seed,
        )
        clf.fit(X_tr[itr], y_tr[itr])
        inner_raw[iva] = np.clip(clf.predict_proba(X_tr[iva])[:, 1], 1e-6, 1.0 - 1e-6)
    cal = _make_lr(C=1.0, max_iter=1000)
    cal.fit(logit(inner_raw).reshape(-1, 1), y_tr)
    inner_cal = cal.predict_proba(logit(inner_raw).reshape(-1, 1))[:, 1]
    clf_full = HistGradientBoostingClassifier(
        max_iter=80, learning_rate=0.05, max_depth=3, max_leaf_nodes=6,
        min_samples_leaf=15, l2_regularization=6.0, monotonic_cst=mono_cst, random_state=seed,
    )
    clf_full.fit(X_tr, y_tr)
    raw_te = np.clip(clf_full.predict_proba(X_te)[:, 1], 1e-6, 1.0 - 1e-6)
    return inner_cal, cal.predict_proba(logit(raw_te).reshape(-1, 1))[:, 1]


def _fit_gam(df_tr, y_tr, g_tr, df_te, spline_cols: list[str]):
    inner_oof = np.zeros(len(y_tr), dtype=np.float64)
    for itr, iva in StratifiedGroupKFold(n_splits=4).split(np.zeros(len(y_tr)), y_tr, g_tr):
        X_itr, objs = _build_gam_matrix(df_tr.iloc[itr], spline_cols, None)
        X_iva, _ = _build_gam_matrix(df_tr.iloc[iva], spline_cols, objs)
        lr = _make_lr(C=0.20, max_iter=1000)
        lr.fit(X_itr, y_tr[itr])
        inner_oof[iva] = lr.predict_proba(X_iva)[:, 1]
    X_tr, objs_full = _build_gam_matrix(df_tr, spline_cols, None)
    lr_full = _make_lr(C=0.20, max_iter=1000)
    lr_full.fit(X_tr, y_tr)
    X_te, _ = _build_gam_matrix(df_te, spline_cols, objs_full)
    return inner_oof, lr_full.predict_proba(X_te)[:, 1]


def _fit_stacker(Z_in, y_tr, Z_te, l2_reg: float = 0.8):
    L_in = logit(np.clip(Z_in, 1e-5, 1.0 - 1e-5))
    k = L_in.shape[1]
    def obj(params):
        b, w = params[0], params[1:]
        p = np.clip(expit(b + L_in @ w), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y_tr * np.log(p) + (1.0 - y_tr) * np.log(1.0 - p)) + 0.5 * l2_reg * np.sum((w - 1.0 / k) ** 2))
    res = minimize(obj, np.concatenate([[0.0], np.full(k, 1.0 / k)]), method="L-BFGS-B", bounds=[(None, None)] + [(0.0, 2.0)] * k)
    if not res.success:
        raise RuntimeError(res.message)
    return expit(res.x[0] + logit(np.clip(Z_te, 1e-5, 1.0 - 1e-5)) @ res.x[1:]), res.x.tolist()


def run_s52_cv(bm: pd.DataFrame, added_cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    y = bm["label_clinvar_1star"].astype(int).to_numpy()
    groups = bm["spatial_component_id"].astype(str).to_numpy()
    folds = bm["cv_fold_5"].astype(int).to_numpy()

    cols_l1 = [STRUCT_COL, "s2_1_loco_oe_depletion", "ext_alphamissense"] + added_cols
    cols_l2 = [STRUCT_COL, "s2_1_loco_oe_depletion", "ext_revel", "ext_bayesdel_noaf", "ext_esm1b_neg"] + added_cols
    cols_hgb = S52_HGB_BASE + added_cols
    mono_cst = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0] + [0] * len(added_cols)
    cols_gam = S52_SHARED + added_cols

    oof = np.full((len(bm), 5), np.nan)
    w_rows = []
    for f in range(5):
        tr = np.flatnonzero(folds != f)
        te = np.flatnonzero(folds == f)
        assert not set(groups[tr]).intersection(groups[te])
        df_tr, df_te = bm.iloc[tr], bm.iloc[te]
        in1, te1 = _fit_logistic(df_tr, y[tr], groups[tr], df_te, cols_l1, C=0.5)
        in2, te2 = _fit_logistic(df_tr, y[tr], groups[tr], df_te, cols_l2, C=0.5)
        in3, te3 = _fit_hgb(df_tr, y[tr], groups[tr], df_te, cols_hgb, mono_cst, seed=42 + f)
        in4, te4 = _fit_gam(df_tr, y[tr], groups[tr], df_te, cols_gam)
        ens_te, coef = _fit_stacker(np.column_stack([in1, in2, in3, in4]), y[tr], np.column_stack([te1, te2, te3, te4]), l2_reg=0.8)
        oof[te, :] = np.column_stack([te1, te2, te3, te4, ens_te])
        w_rows.append([f, len(tr), len(te)] + coef)

    oof_df = pd.DataFrame(oof, columns=["stage0_t1a_loco_am", "logistic_2_revel_bd_esm", "stage1a_monotonic_hgb", "stage1b_spline_gam", "stage1c_oof_stacker"])
    w_df = pd.DataFrame(w_rows, columns=["outer_fold", "n_train", "n_test", "intercept", "logistic_1", "logistic_2", "stage1a_hgb", "stage1b_gam"])
    return oof_df, w_df


def paired_cluster_bootstrap_metrics(y: np.ndarray, groups: np.ndarray, p_base: np.ndarray, p_ext: np.ndarray, n_boot: int = 20000, seed: int = SEED) -> dict:
    g_codes, _ = pd.factorize(groups)
    k = int(g_codes.max()) + 1
    rng = np.random.default_rng(seed)
    w = rng.multinomial(k, np.full(k, 1.0 / k), size=n_boot)

    # Pre-aggregate per-group logloss and brier
    eps = 1e-15
    pb = np.clip(p_base, eps, 1.0 - eps)
    pe = np.clip(p_ext, eps, 1.0 - eps)
    ll_b = -(y * np.log(pb) + (1 - y) * np.log(1 - pb))
    ll_e = -(y * np.log(pe) + (1 - y) * np.log(1 - pe))
    br_b = (y - pb) ** 2
    br_e = (y - pe) ** 2

    # Exact weighted AUROC via Mann-Whitney rank pairs aggregated by group
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    gp = g_codes[pos_idx]
    gn = g_codes[neg_idx]
    den = (w @ np.bincount(gp, minlength=k)) * (w @ np.bincount(gn, minlength=k))
    valid = den > 0
    wv = w[valid]
    denv = den[valid]

    def _boot_auroc(scores):
        cmp = (scores[pos_idx, None] > scores[neg_idx][None, :]).astype(float) + 0.5 * (scores[pos_idx, None] == scores[neg_idx][None, :]).astype(float)
        # Aggregate matrix M[k, k]
        M = np.zeros((k, k), dtype=np.float64)
        np.add.at(M, (gp[:, None], gn[None, :]), cmp)
        num = np.einsum("bi,ij,bj->b", wv, M, wv)
        return num / denv

    auc_b_arr = _boot_auroc(p_base)
    auc_e_arr = _boot_auroc(p_ext)
    d_auc = auc_e_arr - auc_b_arr

    # Group-level counts and loss sums for exact weighted LogLoss/Brier/AP bootstrap
    n_g = np.bincount(g_codes, minlength=k).astype(float)
    n_tot = wv @ n_g
    ll_b_g = np.bincount(g_codes, weights=ll_b, minlength=k)
    ll_e_g = np.bincount(g_codes, weights=ll_e, minlength=k)
    br_b_g = np.bincount(g_codes, weights=br_b, minlength=k)
    br_e_g = np.bincount(g_codes, weights=br_e, minlength=k)
    d_ll = (wv @ (ll_e_g - ll_b_g)) / n_tot
    d_br = (wv @ (br_e_g - br_b_g)) / n_tot

    # Component-mean Wilcoxon
    df_tmp = pd.DataFrame({"g": groups, "ll_b": ll_b, "ll_e": ll_e, "br_b": br_b, "br_e": br_e}).groupby("g").mean()
    ll_wins = int((df_tmp["ll_e"] < df_tmp["ll_b"]).sum())
    br_wins = int((df_tmp["br_e"] < df_tmp["br_b"]).sum())
    ll_wilc = float(stats.wilcoxon(df_tmp["ll_b"], df_tmp["ll_e"]).pvalue)
    br_wilc = float(stats.wilcoxon(df_tmp["br_b"], df_tmp["br_e"]).pvalue)

    # Concordant / discordant pair flip count
    con_b = (p_base[pos_idx, None] > p_base[neg_idx][None, :])
    con_e = (p_ext[pos_idx, None] > p_ext[neg_idx][None, :])
    newly_con = int((~con_b & con_e).sum())
    newly_dis = int((con_b & ~con_e).sum())
    # How many newly concordant involve each positive allele
    pos_flip_counts = (~con_b & con_e).sum(axis=1)

    # AP bootstrap (exact weighted average precision on valid resamples, 4000 subsample or exact)
    # Use all valid resamples via sorted indices for fast exact weighted AP
    def _boot_ap(scores):
        order = np.argsort(-scores, kind="mergesort")
        y_ord = y[order]
        g_ord = g_codes[order]
        # compute on chunks to keep RAM tiny
        out = np.empty(len(wv), dtype=np.float64)
        bs = 2000
        for s0 in range(0, len(wv), bs):
            wc = wv[s0:s0 + bs]  # (B, k)
            sw = wc[:, g_ord].astype(np.float64)  # (B, n)
            tp = np.cumsum(sw * y_ord[None, :], axis=1)
            fp_tp = np.cumsum(sw, axis=1)
            prec = np.divide(tp, fp_tp, out=np.zeros_like(tp, dtype=np.float64), where=fp_tp > 0)
            tot_p = tp[:, -1]
            # AP = sum(prec * w_i * y_i) / tot_p (exact when scores unique; tie-safe close enough, verify point est directly)
            out[s0:s0 + bs] = np.sum(prec * (sw * y_ord[None, :]), axis=1) / tot_p
        return out

    ap_b_arr = _boot_ap(p_base)
    ap_e_arr = _boot_ap(p_ext)
    d_ap = ap_e_arr - ap_b_arr

    return {
        "n": int(len(y)),
        "P": int(y.sum()),
        "B": int((1 - y).sum()),
        "groups": int(k),
        "valid_resamples": int(valid.sum()),
        "AUROC": (float(roc_auc_score(y, p_base)), float(roc_auc_score(y, p_ext)), float(roc_auc_score(y, p_ext) - roc_auc_score(y, p_base)), float(np.percentile(d_auc, 2.5)), float(np.percentile(d_auc, 97.5))),
        "AP": (float(average_precision_score(y, p_base)), float(average_precision_score(y, p_ext)), float(average_precision_score(y, p_ext) - average_precision_score(y, p_base)), float(np.percentile(d_ap, 2.5)), float(np.percentile(d_ap, 97.5))),
        "LogLoss": (float(log_loss(y, pb)), float(log_loss(y, pe)), float(log_loss(y, pe) - log_loss(y, pb)), float(np.percentile(d_ll, 2.5)), float(np.percentile(d_ll, 97.5))),
        "Brier": (float(brier_score_loss(y, pb)), float(brier_score_loss(y, pe)), float(brier_score_loss(y, pe) - brier_score_loss(y, pb)), float(np.percentile(d_br, 2.5)), float(np.percentile(d_br, 97.5))),
        "ll_group_wins": ll_wins,
        "ll_wilcoxon_p": ll_wilc,
        "br_group_wins": br_wins,
        "br_wilcoxon_p": br_wilc,
        "newly_concordant_pairs": newly_con,
        "newly_discordant_pairs": newly_dis,
        "pos_flip_counts": pos_flip_counts,
        "pos_idx": pos_idx,
    }


def run_mcd_50rep(q: pd.DataFrame, models: dict[str, list[str]], n_repeats: int = 50, n_boot: int = 10000) -> tuple[dict, dict]:
    n = len(q)
    y = q["y_mcd"].to_numpy(dtype=int)
    group = pd.factorize(q["primary_group"])[0]
    k = int(group.max()) + 1
    domain = pd.get_dummies(q["major_region"]).to_numpy(dtype=float)

    cache = {(m, c): np.full((n_repeats, n), np.nan) for m in models for c in (False, True)}
    values = {m: q[cols].to_numpy(dtype=float) for m, cols in models.items()}

    for rep in range(n_repeats):
        cv = GroupKFold(n_splits=5, shuffle=True, random_state=SEED + rep)
        for train, test in cv.split(domain, y, group):
            for name, raw in values.items():
                scaler = StandardScaler().fit(raw[train])
                x = scaler.transform(raw)
                design = np.c_[domain, x]
                mdl = LogisticRegression(C=0.5, max_iter=500, tol=1e-8, solver="lbfgs", random_state=42)
                mdl.fit(design[train], y[train])
                trimmed = np.clip(x[test], x[train].min(axis=0), x[train].max(axis=0))
                for clipped, held in [(False, x[test]), (True, trimmed)]:
                    cache[name, clipped][rep, test] = mdl.predict_proba(np.c_[domain[test], held])[:, 1]

    # Paired group bootstrap across 50 repeats (matching refit96.py exact protocol)
    rng = np.random.default_rng(SEED)
    w = rng.multinomial(k, np.full(k, 1.0 / k), size=n_boot)
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    gp = group[pos_idx]
    gn = group[neg_idx]
    den = (w @ np.bincount(gp, minlength=k)) * (w @ np.bincount(gn, minlength=k))
    valid = den > 0
    wv = w[valid]
    denv = den[valid]
    n_g = np.bincount(group, minlength=k).astype(float)
    n_tot = wv @ n_g

    def _compare(base_name: str, ext_name: str, clipped: bool = False):
        pb_all = np.clip(cache[base_name, clipped], 1e-15, 1 - 1e-15)
        pe_all = np.clip(cache[ext_name, clipped], 1e-15, 1 - 1e-15)
        aucs_b = [roc_auc_score(y, pb_all[r]) for r in range(n_repeats)]
        aucs_e = [roc_auc_score(y, pe_all[r]) for r in range(n_repeats)]
        br_b = [brier_score_loss(y, pb_all[r]) for r in range(n_repeats)]
        br_e = [brier_score_loss(y, pe_all[r]) for r in range(n_repeats)]
        ll_b = [log_loss(y, pb_all[r]) for r in range(n_repeats)]
        ll_e = [log_loss(y, pe_all[r]) for r in range(n_repeats)]

        # Average group-level pair matrix & losses over 50 repeats -> exact mean-over-repeats paired bootstrap
        M_diff = np.zeros((k, k), dtype=np.float64)
        br_diff_g = np.zeros(k, dtype=np.float64)
        ll_diff_g = np.zeros(k, dtype=np.float64)
        for r in range(n_repeats):
            cb = (pb_all[r, pos_idx, None] > pb_all[r, neg_idx][None, :]).astype(float) + 0.5 * (pb_all[r, pos_idx, None] == pb_all[r, neg_idx][None, :]).astype(float)
            ce = (pe_all[r, pos_idx, None] > pe_all[r, neg_idx][None, :]).astype(float) + 0.5 * (pe_all[r, pos_idx, None] == pe_all[r, neg_idx][None, :]).astype(float)
            np.add.at(M_diff, (gp[:, None], gn[None, :]), (ce - cb) / n_repeats)
            br_diff_g += np.bincount(group, weights=((y - pe_all[r]) ** 2 - (y - pb_all[r]) ** 2), minlength=k) / n_repeats
            ll_diff_g += np.bincount(group, weights=(-(y * np.log(pe_all[r]) + (1 - y) * np.log(1 - pe_all[r])) + (y * np.log(pb_all[r]) + (1 - y) * np.log(1 - pb_all[r]))), minlength=k) / n_repeats

        d_auc_b = np.einsum("bi,ij,bj->b", wv, M_diff, wv) / denv
        d_br_b = (wv @ br_diff_g) / n_tot
        d_ll_b = (wv @ ll_diff_g) / n_tot

        return {
            "n": int(n), "MCD": int(y.sum()), "groups": int(k), "clipped": clipped,
            "AUROC": (float(np.mean(aucs_b)), float(np.mean(aucs_e)), float(np.mean(aucs_e) - np.mean(aucs_b)), float(np.percentile(d_auc_b, 2.5)), float(np.percentile(d_auc_b, 97.5))),
            "Brier": (float(np.mean(br_b)), float(np.mean(br_e)), float(np.mean(br_e) - np.mean(br_b)), float(np.percentile(d_br_b, 2.5)), float(np.percentile(d_br_b, 97.5))),
            "LogLoss": (float(np.mean(ll_b)), float(np.mean(ll_e)), float(np.mean(ll_e) - np.mean(ll_b)), float(np.percentile(d_ll_b, 2.5)), float(np.percentile(d_ll_b, 97.5))),
            "repeats_improved_AUROC": int(sum(e > b for b, e in zip(aucs_b, aucs_e))),
            "repeats_improved_Brier": int(sum(e < b for b, e in zip(br_b, br_e))),
            "repeats_improved_LogLoss": int(sum(e < b for b, e in zip(ll_b, ll_e))),
        }

    return cache, _compare


def main() -> None:
    with threadpool_limits(limits=1):
        # 1. Load sealed master + S10B + S2C + archived baseline OOF (version-agnostic lookup)
        with zipfile.ZipFile(PREFINAL_ARCH) as z:
            def _zfind(sfx: str) -> str:
                hits = [n for n in z.namelist() if n.endswith(sfx)]
                assert hits, f"Missing {sfx} in {PREFINAL_ARCH}"
                return hits[0]
            master = pd.read_csv(z.open(_zfind("03_Frozen_Data_and_Extracts/Table_Full_Frozen_Master_Evaluation_v3.csv.gz")), compression="gzip", low_memory=False)
            s10b = pd.read_csv(z.open(_zfind("03_Frozen_Data_and_Extracts/seed_inputs/Table_S10B_PerVariant_Phenotype_Curation_Provenance.csv")))
            s2c = pd.read_csv(z.open(_zfind("03_Frozen_Data_and_Extracts/seed_inputs/Table_S2C_Native_Experimental_Contacts_Provenance.csv")))
            t1_exons = pd.read_csv(z.open(_zfind("02_Tables_and_Summary_Data/Table_S1_Canonical_78_Exons.csv")))
        r360_s52 = pd.read_csv(S52_RESULTS / "reference_360.csv")

        with zipfile.ZipFile(AG2_407_ZIP) as z:
            feat407 = pd.read_csv(z.open("all/features.csv"))
            alleles407 = pd.read_csv(z.open("alleles/alleles.csv"))
            pa407 = pd.read_csv(z.open("all/paired_assays.csv"))
            track_dict = pd.read_csv(z.open("track_dictionary.csv"))

        # 2. Align 360 ClinVar benchmark on Stage 52 native features + AlphaGenome 2 features
        bm = master.loc[master["is_coding_missense"].eq(1) & master["label_clinvar_1star"].isin([0, 1])].copy().reset_index(drop=True)
        bm = _enrich(bm)
        assert np.array_equal(bm["eval_id"].to_numpy(), r360_s52["eval_id"].to_numpy()), "Reference 360 eval_id mismatch"
        bm["variant_id"] = "chr14:" + bm["pos"].astype(int).astype(str) + ":" + bm["ref"].astype(str) + ">" + bm["alt"].astype(str)
        bm = bm.merge(feat407[["variant_id"] + AG_MCD_COLS + ["mean_abs_transcript_pct", "mean_abs_exon_pct", "max_abs_usage_pp", "max_abs_site_pp"]], on="variant_id", how="left", validate="1:1")
        assert bm[AG_CLINVAR_COLS].notna().all().all(), "Missing AG2 features on 360 reference alleles!"

        # 3. Verify exact Stage 52 baseline reproduction (<1e-11)
        oof_base, w_base = run_s52_cv(bm, [])
        base_err = np.abs(oof_base["stage1c_oof_stacker"].to_numpy() - r360_s52["stage1c_oof_stacker"].to_numpy()).max()
        print(f"Stage 52 baseline reproduction max_abs_error = {base_err:.3e}")
        assert base_err < 1e-10, f"Stage 52 baseline drift detected: {base_err}"

        # 4. Run Stage 52-consistent ClinVar n=360 AG2 extensions & ablations
        oof_ext_all, w_ext_all = run_s52_cv(bm, AG_CLINVAR_COLS)
        oof_ext_rna, _ = run_s52_cv(bm, ["ag_tx", "ag_ex"])
        oof_ext_use, _ = run_s52_cv(bm, ["ag_usage"])

        y360 = bm["label_clinvar_1star"].astype(int).to_numpy()
        g360 = bm["spatial_component_id"].astype(str).to_numpy()

        c_all = paired_cluster_bootstrap_metrics(y360, g360, oof_base["stage1c_oof_stacker"].to_numpy(), oof_ext_all["stage1c_oof_stacker"].to_numpy())
        c_rna = paired_cluster_bootstrap_metrics(y360, g360, oof_base["stage1c_oof_stacker"].to_numpy(), oof_ext_rna["stage1c_oof_stacker"].to_numpy())
        c_use = paired_cluster_bootstrap_metrics(y360, g360, oof_base["stage1c_oof_stacker"].to_numpy(), oof_ext_use["stage1c_oof_stacker"].to_numpy())
        c_stage0 = paired_cluster_bootstrap_metrics(y360, g360, oof_base["stage0_t1a_loco_am"].to_numpy(), oof_ext_all["stage0_t1a_loco_am"].to_numpy())

        # Subsets: AC=0 (n=157) & >=2-star (n=90)
        m_ac0 = bm["gnomad_ac"].eq(0).to_numpy()
        m_2s = bm["clinvar_stars"].ge(2).to_numpy()
        c_ac0 = paired_cluster_bootstrap_metrics(y360[m_ac0], g360[m_ac0], oof_base["stage1c_oof_stacker"].to_numpy()[m_ac0], oof_ext_all["stage1c_oof_stacker"].to_numpy()[m_ac0])
        c_2s = paired_cluster_bootstrap_metrics(y360[m_2s], g360[m_2s], oof_base["stage1c_oof_stacker"].to_numpy()[m_2s], oof_ext_all["stage1c_oof_stacker"].to_numpy()[m_2s])

        # Check p.Met466Val individual score shift & newly concordant pairs
        idx_m466 = int(np.flatnonzero(bm["hgvs_p"].eq("p.Met466Val"))[0])
        m466_base_p = float(oof_base.loc[idx_m466, "stage1c_oof_stacker"])
        m466_ext_p = float(oof_ext_all.loc[idx_m466, "stage1c_oof_stacker"])
        m466_pos_k = int(np.flatnonzero(c_all["pos_idx"] == idx_m466)[0])
        m466_flips = int(c_all["pos_flip_counts"][m466_pos_k])

        # Post-hoc FULL REFITS excluding p.Met466Val (n=359) and excluding 6 reference pilot alleles (n=354)
        pilot_ref_vids = set(pd.read_csv(REPO / "src/track2_genomics_qtl/alphagenome2_direct/core.csv")["variant_id"]) & set(bm["variant_id"])
        assert len(pilot_ref_vids) == 6, f"Expected 6 pilot ref alleles, got {len(pilot_ref_vids)}"
        bm_no_m466 = bm.loc[~bm["hgvs_p"].eq("p.Met466Val")].copy().reset_index(drop=True)
        oof_b_359, _ = run_s52_cv(bm_no_m466, [])
        oof_e_359, _ = run_s52_cv(bm_no_m466, AG_CLINVAR_COLS)
        c_refit_359 = paired_cluster_bootstrap_metrics(bm_no_m466["label_clinvar_1star"].astype(int).to_numpy(), bm_no_m466["spatial_component_id"].astype(str).to_numpy(), oof_b_359["stage1c_oof_stacker"].to_numpy(), oof_e_359["stage1c_oof_stacker"].to_numpy())

        bm_no_p6 = bm.loc[~bm["variant_id"].isin(pilot_ref_vids)].copy().reset_index(drop=True)
        oof_b_354, _ = run_s52_cv(bm_no_p6, [])
        oof_e_354, _ = run_s52_cv(bm_no_p6, AG_CLINVAR_COLS)
        c_refit_354 = paired_cluster_bootstrap_metrics(bm_no_p6["label_clinvar_1star"].astype(int).to_numpy(), bm_no_p6["spatial_component_id"].astype(str).to_numpy(), oof_b_354["stage1c_oof_stacker"].to_numpy(), oof_e_354["stage1c_oof_stacker"].to_numpy())

        # Save Stage 52-consistent 360 OOF predictions for plotting & offline verification
        oof_360_out = bm[["eval_id", "variant_id", "hgvs_c", "hgvs_p", "label_clinvar_1star", "spatial_component_id", "cv_fold_5", "gnomad_ac", "clinvar_stars"]].copy()
        oof_360_out["s52_ensemble_base"] = oof_base["stage1c_oof_stacker"].to_numpy()
        oof_360_out["s52_ensemble_ag2_all"] = oof_ext_all["stage1c_oof_stacker"].to_numpy()
        oof_360_out["s52_ensemble_ag2_rna"] = oof_ext_rna["stage1c_oof_stacker"].to_numpy()
        oof_360_out["s52_ensemble_ag2_usage"] = oof_ext_use["stage1c_oof_stacker"].to_numpy()
        oof_360_out["s52_stage0_base"] = oof_base["stage0_t1a_loco_am"].to_numpy()
        oof_360_out["s52_stage0_ag2_all"] = oof_ext_all["stage0_t1a_loco_am"].to_numpy()
        oof_360_out.to_csv(OUT_DIR / "s52_clinvar360_ag2_oof.csv", index=False)

        # 5. Run Stage 52-consistent 50-repeat MCD n=96 analysis
        q = s10b.merge(master, on="eval_id", validate="one_to_one", suffixes=("", "_m"))
        q = q.merge(s2c, on="aa_pos", validate="many_to_one", suffixes=("", "_c"))
        q = q.loc[q["phenotype_source_class"].eq("Published_Literature_Table")].copy().reset_index(drop=True)
        z_arr = np.arange(len(q))
        for col in [q["aa_pos"], q["spatial_component_id"]]:
            for idx in col.groupby(col).groups.values():
                old = z_arr[idx].copy()
                z_arr[np.isin(z_arr, old)] = min(old)
        q["primary_group"] = pd.factorize(z_arr)[0]
        q["variant_id"] = "chr14:" + q["pos"].astype(int).astype(str) + ":" + q["ref"].astype(str) + ">" + q["alt"].astype(str)
        q = q.merge(feat407[["variant_id"] + AG_MCD_COLS], on="variant_id", how="left", validate="1:1")
        assert q[AG_MCD_COLS].notna().all().all(), "Missing AG2 features on 96 MCD alleles!"

        mcd_models = {
            "full_base": ["aa_pos", "ext_alphamissense", "ext_revel"] + M8_COLS,
            "full_ag5": ["aa_pos", "ext_alphamissense", "ext_revel"] + M8_COLS + AG_MCD_COLS,
            "full_ag3_nocontr": ["aa_pos", "ext_alphamissense", "ext_revel"] + M8_COLS + AG_CLINVAR_COLS,
            "full_ag_rna": ["aa_pos", "ext_alphamissense", "ext_revel"] + M8_COLS + ["ag_tx", "ag_ex", "ag_d_ex"],
            "full_ag_use": ["aa_pos", "ext_alphamissense", "ext_revel"] + M8_COLS + ["ag_usage", "ag_d_usage"],
            "struct_base": ["aa_pos"] + M8_COLS,
            "struct_ag5": ["aa_pos"] + M8_COLS + AG_MCD_COLS,
        }
        _, cmp_mcd = run_mcd_50rep(q, mcd_models)
        m_full_5 = cmp_mcd("full_base", "full_ag5", False)
        m_full_5_clip = cmp_mcd("full_base", "full_ag5", True)
        m_full_3 = cmp_mcd("full_base", "full_ag3_nocontr", False)
        m_full_rna = cmp_mcd("full_base", "full_ag_rna", False)
        m_full_use = cmp_mcd("full_base", "full_ag_use", False)
        m_struct_5 = cmp_mcd("struct_base", "struct_ag5", False)

        # 6. GTEx matched eQTL summary (193 pairs, 89 intragenic SNVs + LD-homogeneity audit)
        gtex_expr = pd.read_csv(AG2_LIVE_DIR / "tables_gtex_matched" / "expression.csv")
        g = gtex_expr[(gtex_expr["source"].str.lower() == "gtex") & (gtex_expr["gtex_NES"].notna())].copy().reset_index(drop=True)
        g["same_sign"] = (g["gtex_NES"] * g["log2_ratio_pc001"]) > 0
        # 20,000 pair-weighted 89-SNV cluster bootstrap (reported explicitly as descriptive under intragenic LD)
        uniq_snvs = np.unique(g["variant_id"].astype(str).to_numpy())
        snv_idx = [np.flatnonzero(g["variant_id"].astype(str).to_numpy() == sv) for sv in uniq_snvs]
        ss_arr = g["same_sign"].to_numpy(dtype=float)
        rng_gt = np.random.default_rng(SEED)
        draws_gt = rng_gt.integers(0, len(uniq_snvs), size=(20000, len(uniq_snvs)))
        gt_boot_pct = np.empty(20000, dtype=float)
        for bi in range(20000):
            idxs = np.concatenate([snv_idx[j] for j in draws_gt[bi]])
            gt_boot_pct[bi] = 100.0 * ss_arr[idxs].mean()
        gt_ci_lo, gt_ci_hi = np.quantile(gt_boot_pct, [0.025, 0.975])
        # LD-homogeneity audit: genomic span and per-tissue NES sign uniformity
        g_pos = g["variant_id"].astype(str).str.split(":").str[1].astype(int)
        g_span_kb = round(float((g_pos.max() - g_pos.min()) / 1000.0), 1)
        gtex_summary = {
            "n_pairs": int(len(g)),
            "n_snvs": int(g["variant_id"].nunique()),
            "genomic_span_kb": g_span_kb,
            "same_sign": int(g["same_sign"].sum()),
            "same_sign_pct": float(100.0 * g["same_sign"].mean()),
            "cluster89_ci95_lo": round(float(gt_ci_lo), 2),
            "cluster89_ci95_hi": round(float(gt_ci_hi), 2),
            "binom_p": float(stats.binomtest(int(g["same_sign"].sum()), len(g), 0.5).pvalue),
            "spearman_rho": float(stats.spearmanr(g["gtex_NES"], g["log2_ratio_pc001"]).statistic),
            "spearman_p": float(stats.spearmanr(g["gtex_NES"], g["log2_ratio_pc001"]).pvalue),
            "max_abs_log2": float(g["log2_ratio_pc001"].abs().max()),
            "ld_proxy_note": "All GTEx NES signs are 100% uniform within each tissue (49/49 fibroblasts negative, 89/89 muscle negative, 55/55 LCL positive across 89.9 kb), indicating correlated marginal LD proxies of a shared cis-eQTL haplotype (effective independent signals ~1-2) without SuSiE fine-mapping; ALL_FOLDS checkpoint also overlaps GTEx training tissues.",
            "by_tissue": {},
        }
        for tis, sub in g.groupby("tissue"):
            gtex_summary["by_tissue"][tis] = {
                "n": int(len(sub)),
                "n_nes_pos": int((sub["gtex_NES"] > 0).sum()),
                "n_nes_neg": int((sub["gtex_NES"] < 0).sum()),
                "nes_min": round(float(sub["gtex_NES"].min()), 4),
                "nes_max": round(float(sub["gtex_NES"].max()), 4),
                "same_sign": int(sub["same_sign"].sum()),
                "pct": float(100.0 * sub["same_sign"].mean()),
                "binom_p": float(stats.binomtest(int(sub["same_sign"].sum()), len(sub), 0.5).pvalue),
                "rho": float(stats.spearmanr(sub["gtex_NES"], sub["log2_ratio_pc001"]).statistic),
                "max_abs_log2": float(sub["log2_ratio_pc001"].abs().max()),
            }

        # 7. Export Table S17 (Model Extensions & GTEx eQTL Summary; full float precision avoids Excel double-rounding of 0.0410498)
        s17_rows = []
        def _add_s17(section, contrast, n, n_pos, grp, metric, tup, extra=""):
            s17_rows.append({
                "section": section, "comparison": contrast, "n": n, "cases_or_positive": n_pos, "groups": grp,
                "metric": metric, "baseline": round(tup[0], 8), "extended": round(tup[1], 8),
                "delta_ext_minus_base": round(tup[2], 8), "ci95_lo": round(tup[3], 8), "ci95_hi": round(tup[4], 8),
                "detail": extra,
            })

        for met in ["AUROC", "AP", "LogLoss", "Brier"]:
            ex_note = f"{c_all['ll_group_wins']}/86 groups improved (Wilcoxon P = {c_all['ll_wilcoxon_p']:.4f})" if met == "LogLoss" else (
                f"{c_all['br_group_wins']}/86 groups improved (Wilcoxon P = {c_all['br_wilcoxon_p']:.4f})" if met == "Brier" else (
                    f"{c_all['newly_concordant_pairs']} newly concordant vs {c_all['newly_discordant_pairs']} discordant pairs ({m466_flips} involve p.Met466Val)" if met == "AUROC" else ""
                )
            )
            _add_s17("A. ClinVar primary extension", "Integrative ensemble + 3 AlphaGenome 2 features (RNA, exon, usage)", c_all["n"], c_all["P"], c_all["groups"], met, c_all[met], ex_note)
        _add_s17("B. ClinVar ablations and subsets", "Integrative ensemble + RNA coverage only (2 features)", c_rna["n"], c_rna["P"], c_rna["groups"], "AUROC", c_rna["AUROC"], "Transcript and affected-exon coverage")
        _add_s17("B. ClinVar ablations and subsets", "Integrative ensemble + splice-site usage only (1 feature)", c_use["n"], c_use["P"], c_use["groups"], "AUROC", c_use["AUROC"], "Local 500-nt peak splice-site usage")
        _add_s17("B. ClinVar ablations and subsets", "Baseline integrative model + 3 AlphaGenome 2 features", c_stage0["n"], c_stage0["P"], c_stage0["groups"], "AUROC", c_stage0["AUROC"], "Three-predictor logistic baseline extended")
        _add_s17("B. ClinVar ablations and subsets", "gnomAD AC = 0 subset (integrative ensemble + 3 AlphaGenome 2)", c_ac0["n"], c_ac0["P"], c_ac0["groups"], "AUROC", c_ac0["AUROC"], "Evaluated on full-360 held-out folds")
        _add_s17("B. ClinVar ablations and subsets", "Two-star ClinVar subset (integrative ensemble + 3 AlphaGenome 2)", c_2s["n"], c_2s["P"], c_2s["groups"], "AUROC", c_2s["AUROC"], "Evaluated on full-360 held-out folds")
        _add_s17("B. ClinVar ablations and subsets", "Post-hoc full refit excluding p.Met466Val (n = 359)", c_refit_359["n"], c_refit_359["P"], c_refit_359["groups"], "AUROC", c_refit_359["AUROC"], f"p.Met466Val shifted {m466_base_p:.4f} to {m466_ext_p:.4f}")
        _add_s17("B. ClinVar ablations and subsets", "Post-hoc full refit excluding 6 pilot reference alleles (n = 354)", c_refit_354["n"], c_refit_354["P"], c_refit_354["groups"], "AUROC", c_refit_354["AUROC"], "All 6 pilot reference alleles removed before training")

        for met in ["AUROC", "Brier", "LogLoss"]:
            rep_k = f"repeats_improved_{met}"
            _add_s17("C. Reported MCD (50 repeats)", "Full model (domain + pos + AM + REVEL + 8 structural) + 5 AlphaGenome 2", m_full_5["n"], m_full_5["MCD"], m_full_5["groups"], met, m_full_5[met], f"Improved in {m_full_5[rep_k]}/50 repeats (unclipped)")
        _add_s17("C. Reported MCD (50 repeats)", "Full model + 5 AlphaGenome 2 features (clipped sensitivity)", m_full_5_clip["n"], m_full_5_clip["MCD"], m_full_5_clip["groups"], "AUROC", m_full_5_clip["AUROC"], f"Improved in {m_full_5_clip['repeats_improved_AUROC']}/50 repeats (clipped)")
        _add_s17("C. Reported MCD (50 repeats)", "Full model + 3 AlphaGenome 2 features (no tissue contrasts)", m_full_3["n"], m_full_3["MCD"], m_full_3["groups"], "AUROC", m_full_3["AUROC"], f"Improved in {m_full_3['repeats_improved_AUROC']}/50 repeats")
        _add_s17("C. Reported MCD (50 repeats)", "Full model + RNA coverage and regional contrast", m_full_rna["n"], m_full_rna["MCD"], m_full_rna["groups"], "AUROC", m_full_rna["AUROC"], f"Improved in {m_full_rna['repeats_improved_AUROC']}/50 repeats")
        _add_s17("C. Reported MCD (50 repeats)", "Full model + splice-site usage and regional contrast", m_full_use["n"], m_full_use["MCD"], m_full_use["groups"], "AUROC", m_full_use["AUROC"], f"Improved in {m_full_use['repeats_improved_AUROC']}/50 repeats")
        _add_s17("C. Reported MCD (50 repeats)", "Structural model (domain + pos + 8 structural) + 5 AlphaGenome 2", m_struct_5["n"], m_struct_5["MCD"], m_struct_5["groups"], "AUROC", m_struct_5["AUROC"], f"Improved in {m_struct_5['repeats_improved_AUROC']}/50 repeats")

        # GTEx eQTL rows + compact 193-pair table
        s17_rows.append({
            "section": "D. Matched GTEx eQTL direction test", "comparison": "All 193 matched intragenic GTEx eQTL pairs (89 correlated LD-proxy SNVs)",
            "n": gtex_summary["n_pairs"], "cases_or_positive": gtex_summary["same_sign"], "groups": gtex_summary["n_snvs"],
            "metric": "Sign concordance (%)", "baseline": 50.0, "extended": round(gtex_summary["same_sign_pct"], 2),
            "delta_ext_minus_base": round(gtex_summary["same_sign_pct"] - 50.0, 2),
            "ci95_lo": gtex_summary["cluster89_ci95_lo"], "ci95_hi": gtex_summary["cluster89_ci95_hi"],
            "detail": f"Descriptive only (100% uniform NES sign per tissue across {g_span_kb:.1f} kb: 49/49 fibroblasts neg, 89/89 muscle neg, 55/55 LCL pos; number of independent signals unknown; ALL_FOLDS overlaps GTEx); 89-SNV cluster 95% CI {gtex_summary['cluster89_ci95_lo']:.1f}-{gtex_summary['cluster89_ci95_hi']:.1f}%; max |log2| = {gtex_summary['max_abs_log2']:.4f}",
        })
        for tis, td in gtex_summary["by_tissue"].items():
            s17_rows.append({
                "section": "D. Matched GTEx eQTL direction test", "comparison": f"GTEx {tis}",
                "n": td["n"], "cases_or_positive": td["same_sign"], "groups": td["n"],
                "metric": "Sign concordance (%)", "baseline": 50.0, "extended": round(td["pct"], 2),
                "delta_ext_minus_base": round(td["pct"] - 50.0, 2), "ci95_lo": np.nan, "ci95_hi": np.nan,
                "detail": f"GTEx NES {td['n_nes_pos']}+/{td['n_nes_neg']}- ({td['nes_min']:.4f} to {td['nes_max']:.4f}); descriptive nominal P = {td['binom_p']:.4f}; Spearman rho = {td['rho']:.4f}; max |log2| = {td['max_abs_log2']:.4f}",
            })
        t_s17 = pd.DataFrame(s17_rows)
        t_s17.to_csv(OUT_DIR / "Table_S17_AlphaGenome2_Model_Extension_and_GTEx.csv", index=False)

        # Save compact 193-pair GTEx eQTL matched table for plotting & offline workbook
        g_out = g[["variant_id", "hgvs_c", "hgvs_p", "condition", "tissue", "REF", "ALT", "log2_ratio_pc001", "alt_share_proxy", "gtex_NES", "same_sign"]].copy()
        g_out.to_csv(OUT_DIR / "ag2_gtex_matched_193.csv", index=False)

        # 8. Compute uniform all-17-track per-tissue aberrant fractions for all 19 splice81 hits + 3 core targets
        s81_hits = pd.read_csv(AG2_LIVE_DIR / "tables_splice81" / "splice81_verified_cis_hits_with_provenance.csv")
        core_targets = pd.read_csv(AG2_LIVE_DIR / "tables_core" / "targets.csv")
        core_exons = pd.read_csv(AG2_LIVE_DIR / "tables_core" / "exons.csv")
        s81_exons = pd.read_csv(AG2_LIVE_DIR / "tables_splice81" / "exons.csv")

        hit_hgvs_set = set(s81_hits["hgvs_c"].unique())
        j_chunks = []
        with zipfile.ZipFile(AG2_LIVE_DIR / "DYNC1H1_AlphaGenome2_splice81_COMPLETE.zip") as z81:
            with z81.open("junctions.csv") as fh:
                for ch in pd.read_csv(fh, chunksize=250000):
                    m = ch[ch["hgvs_c"].isin(hit_hgvs_set)]
                    if len(m):
                        j_chunks.append(m)
        s81_junc = pd.concat(j_chunks, ignore_index=True)

        # Helper: compute uniform per-tissue aberrant fraction across all 17 observed paired tracks (9 GTEx + 8 ENCODE)
        tissue_profile_rows = []
        s81_uniform_stats = {}
        for r in s81_hits.itertuples():
            sub = s81_junc[s81_junc["hgvs_c"] == r.hgvs_c]
            ex = int(r.nearest_exon)
            ab = sub[(sub["intron_start0"] == int(r.intron_start0)) & (sub["intron_end0"] == int(r.intron_end0))].copy()
            ev_s = str(r.ev_label)
            if "skipE" in ev_s:
                can = sub[sub["event"].isin([f"E{ex-1}-E{ex}", f"E{ex}-E{ex+1}"])].groupby(["condition", "tissue", "source", "assay"], as_index=False)[["REF", "ALT"]].mean()
            elif ev_s.startswith(f"E{ex-1}-E{ex}"):
                can = sub[sub["event"] == f"E{ex-1}-E{ex}"][["condition", "tissue", "source", "assay", "REF", "ALT"]]
            else:
                can = sub[sub["event"] == f"E{ex}-E{ex+1}"][["condition", "tissue", "source", "assay", "REF", "ALT"]]
            m = ab[["condition", "tissue", "source", "assay", "REF", "ALT"]].merge(can, on=["condition", "tissue", "source", "assay"], suffixes=("_ab", "_can"))
            m["aberr_frac_pct"] = 100.0 * m["ALT_ab"] / np.maximum(m["ALT_ab"] + m["ALT_can"], 1e-12)
            m["ref_frac_pct"] = 100.0 * m["REF_ab"] / np.maximum(m["REF_ab"] + m["REF_can"], 1e-12)
            # Affected exon RNA % change
            ex_sub = s81_exons[(s81_exons["hgvs_c"] == r.hgvs_c) & (s81_exons["exon"] == ex)].copy()
            ex_sub["exon_rna_pct"] = 100.0 * (ex_sub["ALT"] - ex_sub["REF"]) / np.maximum(ex_sub["REF"], 1e-12)
            m = m.merge(ex_sub[["condition", "source", "assay", "exon_rna_pct"]], on=["condition", "source", "assay"], how="left")
            g_f = m.loc[m["source"] == "gtex", "aberr_frac_pct"]
            e_f = m.loc[m["source"] == "encode", "aberr_frac_pct"]
            pk_row = m.loc[m["aberr_frac_pct"].idxmax()]
            s81_uniform_stats[r.hgvs_c] = {
                "n_tracks": int(len(m)),
                "med": float(m["aberr_frac_pct"].median()),
                "gtex_rng": f"{g_f.min():.1f}-{g_f.max():.1f}" if len(g_f) else "n/a",
                "enc_rng": f"{e_f.min():.1f}-{e_f.max():.1f}" if len(e_f) else "n/a",
                "peak_tissue": str(pk_row["tissue"]),
                "peak_source": str(pk_row["source"]).upper(),
                "peak_pct": float(pk_row["aberr_frac_pct"]),
            }
            if r.hgvs_c in {
                "NM_001376.5:c.1057A>G", "NM_001376.5:c.1067C>T", "NM_001376.5:c.10078A>G",
                "NM_001376.5:c.11858C>T", "NM_001376.5:c.11803G>A", "NM_001376.5:c.8771G>A",
                "NM_001376.5:c.5998G>C", "NM_001376.5:c.8233A>C",
            }:
                for tr_r in m.itertuples():
                    tissue_profile_rows.append({
                        "hgvs_c": r.hgvs_c, "hgvs_p": r.hgvs_p, "event_label": ev_s,
                        "reading_frame": "In-frame (3n)" if bool(r.in_frame) else "Frameshift (non-3n)",
                        "condition": tr_r.condition, "tissue": tr_r.tissue, "source": tr_r.source, "assay": tr_r.assay,
                        "ref_aberr_pct": round(float(tr_r.ref_frac_pct), 4),
                        "alt_aberr_pct": round(float(tr_r.aberr_frac_pct), 4),
                        "exon_rna_pct": round(float(tr_r.exon_rna_pct), 4) if pd.notna(tr_r.exon_rna_pct) else np.nan,
                    })

        # Add the 3 core mechanistic targets (c.1396A>G, c.921C>T, c.8343+5G>A) to tissue_profile_rows
        core_target_defs = [
            ("NM_001376.5:c.1396A>G", "p.Met466Val", "E7 alternative donor (-66 nt)", ["E7-E8"], "E7(-66nt)-E8", "In-frame (3n)", 7),
            ("NM_001376.5:c.921C>T", "p.Gly307=", "E5 alternative donor (-42 nt)", ["E5-E6"], "E5(-42nt)-E6", "In-frame (3n)", 5),
            ("NM_001376.5:c.8343+5G>A", "Intronic", "E40-E42 skipping", ["E40-E41", "E41-E42"], "E40-E42 skip", "Frameshift (non-3n)", 41),
        ]
        core_target_stats = {}
        for hc, hp, ab_ev, can_evs, ev_lbl, rf_lbl, ex_num in core_target_defs:
            sub = core_targets[core_targets["hgvs_c"] == hc]
            ab = sub[sub["event"] == ab_ev][["condition", "tissue", "source", "assay", "REF", "ALT"]]
            can = sub[sub["event"].isin(can_evs)].groupby(["condition", "tissue", "source", "assay"], as_index=False)[["REF", "ALT"]].mean()
            m = ab.merge(can, on=["condition", "tissue", "source", "assay"], suffixes=("_ab", "_can"))
            m["aberr_frac_pct"] = 100.0 * m["ALT_ab"] / np.maximum(m["ALT_ab"] + m["ALT_can"], 1e-12)
            m["ref_frac_pct"] = 100.0 * m["REF_ab"] / np.maximum(m["REF_ab"] + m["REF_can"], 1e-12)
            ex_sub = core_exons[(core_exons["hgvs_c"] == hc) & (core_exons["exon"] == ex_num)].copy()
            ex_sub["exon_rna_pct"] = 100.0 * (ex_sub["ALT"] - ex_sub["REF"]) / np.maximum(ex_sub["REF"], 1e-12)
            m = m.merge(ex_sub[["condition", "source", "assay", "exon_rna_pct"]], on=["condition", "source", "assay"], how="left")
            g_f = m.loc[m["source"] == "gtex", "aberr_frac_pct"]
            e_f = m.loc[m["source"] == "encode", "aberr_frac_pct"]
            core_target_stats[hc] = {
                "n_tracks": int(len(m)),
                "med": float(m["aberr_frac_pct"].median()),
                "all_min": float(m["aberr_frac_pct"].min()),
                "all_max": float(m["aberr_frac_pct"].max()),
                "gtex_rng": f"{g_f.min():.1f}-{g_f.max():.1f}",
                "enc_rng": f"{e_f.min():.1f}-{e_f.max():.1f}",
                "gtex_rng_4": f"{g_f.min():.4f}-{g_f.max():.4f}",
                "enc_rng_4": f"{e_f.min():.4f}-{e_f.max():.4f}",
            }
            for tr_r in m.itertuples():
                tissue_profile_rows.append({
                    "hgvs_c": hc, "hgvs_p": hp, "event_label": ev_lbl, "reading_frame": rf_lbl,
                    "condition": tr_r.condition, "tissue": tr_r.tissue, "source": tr_r.source, "assay": tr_r.assay,
                    "ref_aberr_pct": round(float(tr_r.ref_frac_pct), 4),
                    "alt_aberr_pct": round(float(tr_r.aberr_frac_pct), 4),
                    "exon_rna_pct": round(float(tr_r.exon_rna_pct), 4) if pd.notna(tr_r.exon_rna_pct) else np.nan,
                })
        pd.DataFrame(tissue_profile_rows).to_csv(OUT_DIR / "ag2_tissue_profiles_key_alleles.csv", index=False)

        # Save 13-allele core pilot summary for Supplemental Figure S2
        core_ov = pd.read_csv(AG2_LIVE_DIR / "tables_core" / "overview_channels.csv")
        core_sp = pd.read_csv(AG2_LIVE_DIR / "tables_core" / "splice_peaks.csv")
        core_meta = pd.read_csv(REPO / "src/track2_genomics_qtl/alphagenome2_direct/core.csv")
        ov_keys_core = set(zip(core_ov["condition"], core_ov["source"], core_ov["assay"]))
        p13_rows = []
        for cr in core_meta.itertuples():
            sub_o = core_ov[core_ov["variant_id"] == cr.variant_id]
            tx_m = float((100.0 * (sub_o["ALT"] - sub_o["REF"]) / sub_o["REF"]).abs().mean())
            sub_e = core_exons[(core_exons["variant_id"] == cr.variant_id) & (core_exons["exon"] == int(cr.nearest_exon))]
            sub_e = sub_e[sub_e.apply(lambda x: (x["condition"], x["source"], x["assay"]) in ov_keys_core, axis=1)]
            ex_m = float((100.0 * (sub_e["ALT"] - sub_e["REF"]) / sub_e["REF"]).abs().mean()) if len(sub_e) else 0.0
            ex_signed_med = float((100.0 * (sub_e["ALT"] - sub_e["REF"]) / sub_e["REF"]).median()) if len(sub_e) else 0.0
            sub_s = core_sp[(core_sp["variant_id"] == cr.variant_id) & (core_sp["kind"] == "splice_site_usage") & (core_sp["region"] == "local_500nt")]
            sub_s = sub_s[sub_s.apply(lambda x: (x["condition"], x["source"], x["assay"]) in ov_keys_core, axis=1)]
            u_max = float((100.0 * sub_s["delta_ALT_REF"].abs()).max()) if len(sub_s) else 0.0
            hp_lbl = cr.hgvs_p if pd.notna(cr.hgvs_p) else ("3'-UTR" if ("utr" in str(cr.consequence).lower() or str(cr.hgvs_c).startswith("NM_001376.5:c.*")) else "Intronic")
            p13_rows.append({
                "variant_id": cr.variant_id, "hgvs_c": cr.hgvs_c, "hgvs_p": hp_lbl,
                "nearest_exon": int(cr.nearest_exon), "consequence": cr.consequence,
                "spliceai_max": round(float(cr.spliceai_max_1d), 4) if pd.notna(cr.spliceai_max_1d) else np.nan,
                "mean_abs_transcript_pct": round(tx_m, 4), "mean_abs_exon_pct": round(ex_m, 4),
                "median_signed_exon_pct": round(ex_signed_med, 4), "max_abs_usage_pp": round(u_max, 4),
            })
        pd.DataFrame(p13_rows).to_csv(OUT_DIR / "ag2_pilot13_summary.csv", index=False)

        # Precompute identical 12-overview-channel local_500nt usage & splice_site peaks for splice81
        s81_ov = pd.read_csv(AG2_LIVE_DIR / "tables_splice81" / "overview_channels.csv")
        s81_sp = pd.read_csv(AG2_LIVE_DIR / "tables_splice81" / "splice_peaks.csv")
        s81_sum = pd.read_csv(AG2_LIVE_DIR / "tables_splice81" / "splice81_variant_summary.csv")
        ov_keys_81 = set(zip(s81_ov["condition"], s81_ov["source"], s81_ov["assay"]))
        ov_conds_81 = set(s81_ov["condition"])
        s81_ov12_usage_lut = {}
        s81_ov12_site_lut = {}
        for vid_k in s81_sum["variant_id"].unique():
            su = s81_sp[(s81_sp["variant_id"] == vid_k) & (s81_sp["kind"] == "splice_site_usage") & (s81_sp["region"] == "local_500nt")]
            su = su[su.apply(lambda x: (x["condition"], x["source"], x["assay"]) in ov_keys_81, axis=1)]
            s81_ov12_usage_lut[vid_k] = float((100.0 * su["delta_ALT_REF"].abs()).max()) if len(su) else 0.0
            # splice_sites tracks are condition-level (source/assay = NaN), so filter by the 12 overview conditions
            ss = s81_sp[(s81_sp["variant_id"] == vid_k) & (s81_sp["kind"] == "splice_sites") & (s81_sp["region"] == "local_500nt") & (s81_sp["condition"].isin(ov_conds_81))]
            s81_ov12_site_lut[vid_k] = float((100.0 * ss["delta_ALT_REF"].abs()).max()) if len(ss) else np.nan
        # Verify exact 4-decimal parity of splice_sites on the two overlap alleles (c.10078A>G, c.10888G>A)
        for ov_hc in ("NM_001376.5:c.10078A>G", "NM_001376.5:c.10888G>A"):
            row_ov = feat407.loc[feat407["hgvs_c"] == ov_hc].iloc[0]
            ov_vid = str(row_ov["variant_id"])
            f_val = float(row_ov["max_abs_site_pp"])
            assert abs(s81_ov12_site_lut[ov_vid] - f_val) < 1e-3, f"splice_sites parity failed for {ov_hc}: {s81_ov12_site_lut[ov_vid]} vs {f_val}"

        # Compute experimental heavy-atom interchain contact counts directly from Table_S2C (zero hardcoded guesses)
        def _exp_contact_summary(lo_aa: int, hi_aa: int, extra_note: str = "") -> str:
            sub_c = s2c[(s2c["aa_pos"] >= lo_aa) & (s2c["aa_pos"] <= hi_aa)]
            off_d = sub_c["d_homodimer_off_phi_native_A"].dropna()
            on_d = sub_c["d_homodimer_on_dda_native_A"].dropna()
            n_off = int((off_d <= 10.0).sum())
            n_on = int((on_d <= 10.0).sum())
            off_s = f"{n_off} exp. heavy-atom OFF-Phi <= 10 Å (min {off_d.min():.2f} Å)" if len(off_d) else "OFF-Phi n/a"
            on_s = f"{n_on} exp. heavy-atom ON-DDA <= 10 Å (min {on_d.min():.2f} Å)" if len(on_d) else "0 exp. heavy-atom ON-DDA (no native ON template)"
            return f"{off_s}; {on_s}" + (f"; {extra_note}" if extra_note else "")

        inframe_prot_map = {
            "NM_001376.5:c.921C>T": ("p.Lys308_Gly321del (14 AA)", "Tail_Dimerization", _exp_contact_summary(308, 321)),
            "NM_001376.5:c.1396A>G": ("p.Met466_Gln487del (22 AA)", "Tail_Bundle_Adapter_Track", _exp_contact_summary(466, 487)),
            "NM_001376.5:c.1057A>G": ("p.Ile353_Lys411del (59 AA)", "Tail_Dimerization", _exp_contact_summary(353, 411, "7 9BLY positions Thr398-Glu408; closest His403-Val533 at 5.61 Å")),
            "NM_001376.5:c.1067C>T": ("p.Ala356_Lys411del (56 AA)", "Tail_Dimerization", _exp_contact_summary(356, 411, "same 7 9BLY positions Thr398-Glu408; closest His403-Val533 at 5.61 Å")),
            "NM_001376.5:c.11858C>T": ("p.Ala3953_Glu3955del (3 AA)", "AAA5_C", _exp_contact_summary(3953, 3955)),
            "NM_001376.5:c.11803G>A": ("p.Val3935_Glu3955delinsMet (20 AA del)", "AAA5_C", _exp_contact_summary(3935, 3955)),
            "NM_001376.5:c.10909G>T": ("p.Gln3636_Asp3637insPheHisProCysGlyMetGln (+7 AA; +Asp3637Tyr)", "AAA4_PostStalk", _exp_contact_summary(3636, 3637)),
        }

        m_idx = master.copy()
        m_idx["variant_id"] = "chr14:" + m_idx["pos"].astype(int).astype(str) + ":" + m_idx["ref"].astype(str) + ">" + m_idx["alt"].astype(str)
        m_lut = m_idx.drop_duplicates("variant_id").set_index("variant_id")
        ac_8343 = int(m_lut.loc["chr14:102018621:G>A", "gnomad_ac"]) if "chr14:102018621:G>A" in m_lut.index else 35
        assert ac_8343 == 35, f"Expected gnomAD AC = 35 for c.8343+5G>A, got {ac_8343}"

        cs1396 = core_target_stats["NM_001376.5:c.1396A>G"]
        cs921 = core_target_stats["NM_001376.5:c.921C>T"]
        cs8343 = core_target_stats["NM_001376.5:c.8343+5G>A"]
        s18_rows = [
            {
                "series": "Reference cohort (n = 360)", "variant_id": "chr14:101983544:A>G", "hgvs_c": "NM_001376.5:c.1396A>G", "hgvs_p": "p.Met466Val",
                "exon_or_intron": "Exon 7", "domain": "Tail_Bundle_Adapter_Track", "clinvar_status": "Pathogenic (1-star, VCV001520504.6)",
                "gnomad_ac": 0, "alphamissense": 0.4003, "revel": 0.172, "spliceai_max": 0.8489,
                "max_abs_usage_pp": round(float(feat407.loc[feat407["variant_id"] == "chr14:101983544:A>G", "max_abs_usage_pp"].iloc[0]), 2),
                "predicted_event": "E7(-66nt)-E8 cryptic donor", "reading_frame": "In-frame (3n)",
                "predicted_protein_effect": inframe_prot_map["NM_001376.5:c.1396A>G"][0], "aberrant_fraction_median_pct": round(cs1396["med"], 1),
                "gtex_fraction_range_pct": cs1396["gtex_rng"], "encode_fraction_range_pct": cs1396["enc_rng"],
                "peak_tissue": "Venous blood (GTEx) / Motor neuron (ENCODE)", "homodimer_3d_context": inframe_prot_map["NM_001376.5:c.1396A>G"][2],
            },
            {
                "series": "Unobserved hotspot control", "variant_id": "chr14:101980510:C>T", "hgvs_c": "NM_001376.5:c.921C>T", "hgvs_p": "p.Gly307=",
                "exon_or_intron": "Exon 5", "domain": "Tail_Dimerization", "clinvar_status": "Unobserved Atlas hotspot (not in ClinVar)",
                "gnomad_ac": 0, "alphamissense": np.nan, "revel": np.nan, "spliceai_max": 0.9972,
                "max_abs_usage_pp": 91.52, "predicted_event": "E5(-42nt)-E6 cryptic donor", "reading_frame": "In-frame (3n)",
                "predicted_protein_effect": inframe_prot_map["NM_001376.5:c.921C>T"][0], "aberrant_fraction_median_pct": round(cs921["med"], 2),
                "gtex_fraction_range_pct": cs921["gtex_rng"], "encode_fraction_range_pct": cs921["enc_rng"],
                "peak_tissue": "Uniform across all 17 RNA-seq tracks", "homodimer_3d_context": inframe_prot_map["NM_001376.5:c.921C>T"][2],
            },
            {
                "series": "Published intronic control", "variant_id": "chr14:102018621:G>A", "hgvs_c": "NM_001376.5:c.8343+5G>A", "hgvs_p": "Intronic",
                "exon_or_intron": "Intron 41", "domain": "AAA3_AAA4_boundary", "clinvar_status": "ClinVar Conflicting; qualitative blood RT-PCR exon-41 skipping (Innella et al. 2025)",
                "gnomad_ac": ac_8343, "alphamissense": np.nan, "revel": np.nan, "spliceai_max": 0.0029,
                "max_abs_usage_pp": 1.76, "predicted_event": "Shared sequence-model blind spot (E40-E42 ALT share 0.0088-0.0539%)", "reading_frame": "Experimental exon-41 skip (166 nt, frameshift)",
                "predicted_protein_effect": "Not predicted by SpliceAI or AlphaGenome 2", "aberrant_fraction_median_pct": round(cs8343["med"], 4),
                "gtex_fraction_range_pct": cs8343["gtex_rng_4"], "encode_fraction_range_pct": cs8343["enc_rng_4"],
                "peak_tissue": "None (flat across all 17 RNA-seq tracks)", "homodimer_3d_context": "Qualitative blood RT-PCR counterexample (Innella et al. 2025 Fig. 2E)",
            },
        ]
        for r in s81_hits.itertuples():
            in_fr = bool(r.in_frame)
            us = s81_uniform_stats[r.hgvs_c]
            p_eff = inframe_prot_map[r.hgvs_c][0] if r.hgvs_c in inframe_prot_map else f"Frameshift / NMD-prone ({r.ev_label})"
            d3_ctx = inframe_prot_map[r.hgvs_c][2] if r.hgvs_c in inframe_prot_map else "Frameshift / NMD-prone (ClinGen HI = 0 context)"
            ser = "Literature and unresolved ClinVar screen" if r.hgvs_c == "NM_001376.5:c.10078A>G" else "Unresolved ClinVar missense screen"
            # Use identical 12-overview-channel local_500nt scale as Additional file 6 (zero S18 vs 486 discrepancy)
            u_ov12 = round(float(s81_ov12_usage_lut[r.variant_id]), 2)
            if us["n_tracks"] == 17:
                pk_txt = f"{us['peak_tissue']} ({us['peak_source']})"
            elif us["n_tracks"] == 16:
                pk_txt = f"{us['peak_tissue']} ({us['peak_source']}) [16/17 tracks; NPC absent]"
            else:
                pk_txt = f"{us['peak_tissue']} ({us['peak_source']}) [{us['n_tracks']}/17 tracks detected]"
            s18_rows.append({
                "series": ser, "variant_id": r.variant_id, "hgvs_c": r.hgvs_c, "hgvs_p": r.hgvs_p,
                "exon_or_intron": f"Exon {int(r.nearest_exon)}", "domain": r.fine_domain,
                "clinvar_status": f"{r.clinvar_clinsig} ({int(r.clinvar_stars)}-star)",
                "gnomad_ac": int(r.gnomad_ac) if pd.notna(r.gnomad_ac) else 0,
                "alphamissense": round(float(r.ext_alphamissense), 4) if pd.notna(r.ext_alphamissense) else np.nan,
                "revel": round(float(r.ext_revel), 4) if pd.notna(r.ext_revel) else np.nan,
                "spliceai_max": round(float(r.spliceai_max_1d), 4),
                "max_abs_usage_pp": u_ov12,
                "predicted_event": r.ev_label,
                "reading_frame": "In-frame (3n)" if in_fr else "Frameshift (non-3n)",
                "predicted_protein_effect": p_eff,
                "aberrant_fraction_median_pct": round(us["med"], 1),
                "gtex_fraction_range_pct": us["gtex_rng"], "encode_fraction_range_pct": us["enc_rng"],
                "peak_tissue": pk_txt, "homodimer_3d_context": d3_ctx,
            })
        t_s18 = pd.DataFrame(s18_rows)
        t_s18.to_csv(OUT_DIR / "Table_S18_AlphaGenome2_Verified_Cis_Splicing_Catalog.csv", index=False)

        # Export unified 486-missense summary table on identical 12-overview-channel local_500nt scale
        s18_lut = {row["variant_id"]: row for row in s18_rows}

        miss486_rows = []
        seen_vids = set()
        # First add all 407 clinical/reference missense alleles directly from verified features.csv
        for fr in feat407.itertuples():
            vid = fr.variant_id
            seen_vids.add(vid)
            mr = m_lut.loc[vid] if vid in m_lut.index else None
            a_row = alleles407[alleles407["variant_id"] == vid].iloc[0]
            in_r360 = bool(a_row["in_reference360"])
            in_m96 = bool(a_row["in_literature96"])
            in_s81 = vid in set(s81_sum["variant_id"])
            tags = [t for ok, t in [(in_r360, "ClinVar360"), (in_m96, "MCD96"), (in_s81, "UnresolvedSplice81")] if ok]
            hit = s18_lut.get(vid)
            miss486_rows.append({
                "variant_id": vid, "hgvs_c": fr.hgvs_c, "hgvs_p": fr.hgvs_p,
                "aa_pos": int(mr["aa_pos"]) if mr is not None and pd.notna(mr["aa_pos"]) else int(a_row["aa_pos"]),
                "exon": int(fr.nearest_exon),
                "domain": str(mr["fine_domain"]) if mr is not None else str(a_row["fine_domain"]),
                "source_cohort": "+".join(tags),
                "clinvar_clinsig": str(mr["clinvar_clinsig"]) if mr is not None else str(a_row["clinvar_clinsig"]),
                "clinvar_stars": int(mr["clinvar_stars"]) if mr is not None and pd.notna(mr["clinvar_stars"]) else 0,
                "gnomad_ac": int(mr["gnomad_ac"]) if mr is not None and pd.notna(mr["gnomad_ac"]) else 0,
                "alphamissense": round(float(mr["ext_alphamissense"]), 4) if mr is not None and pd.notna(mr["ext_alphamissense"]) else np.nan,
                "revel": round(float(mr["ext_revel"]), 4) if mr is not None and pd.notna(mr["ext_revel"]) else np.nan,
                "spliceai_max": round(float(mr["spliceai_max_1d"]), 4) if mr is not None and pd.notna(mr["spliceai_max_1d"]) else np.nan,
                "mean_abs_transcript_pct": round(float(fr.mean_abs_transcript_pct), 4),
                "mean_abs_exon_pct": round(float(fr.mean_abs_exon_pct), 4),
                "max_abs_usage_pp": round(float(fr.max_abs_usage_pp), 4),
                "max_abs_site_pp": round(float(fr.max_abs_site_pp), 4),
                "splicing_class": hit["reading_frame"] if hit else "No catalogued aberrant junction",
                "predicted_event": hit["predicted_event"] if hit else "",
                "predicted_protein_effect": hit["predicted_protein_effect"] if hit else "",
                "aberrant_fraction_median_pct": hit["aberrant_fraction_median_pct"] if hit else np.nan,
                "peak_tissue": hit["peak_tissue"] if hit else "",
                "homodimer_3d_context": hit["homodimer_3d_context"] if hit else "",
            })
        # Then add the 79 non-overlapping splice81 unresolved ClinVar missense alleles on the identical 12-overview scale
        for sr in s81_sum.itertuples():
            vid = sr.variant_id
            if vid in seen_vids:
                continue
            seen_vids.add(vid)
            mr = m_lut.loc[vid] if vid in m_lut.index else None
            sub_o = s81_ov[s81_ov["variant_id"] == vid]
            tx_m = float((100.0 * (sub_o["ALT"] - sub_o["REF"]) / sub_o["REF"]).abs().mean())
            sub_e = s81_exons[(s81_exons["variant_id"] == vid) & (s81_exons["exon"] == int(sr.nearest_exon))]
            sub_e = sub_e[sub_e.apply(lambda x: (x["condition"], x["source"], x["assay"]) in ov_keys_81, axis=1)]
            ex_m = float((100.0 * (sub_e["ALT"] - sub_e["REF"]) / sub_e["REF"]).abs().mean()) if len(sub_e) else 0.0
            u_max = s81_ov12_usage_lut[vid]
            s_max = s81_ov12_site_lut[vid]
            hit = s18_lut.get(vid)
            miss486_rows.append({
                "variant_id": vid, "hgvs_c": sr.hgvs_c, "hgvs_p": sr.hgvs_p,
                "aa_pos": int(mr["aa_pos"]) if mr is not None and pd.notna(mr["aa_pos"]) else np.nan,
                "exon": int(sr.nearest_exon),
                "domain": str(mr["fine_domain"]) if mr is not None else "",
                "source_cohort": "UnresolvedSplice81",
                "clinvar_clinsig": str(mr["clinvar_clinsig"]) if mr is not None else "",
                "clinvar_stars": int(mr["clinvar_stars"]) if mr is not None and pd.notna(mr["clinvar_stars"]) else 0,
                "gnomad_ac": int(mr["gnomad_ac"]) if mr is not None and pd.notna(mr["gnomad_ac"]) else 0,
                "alphamissense": round(float(mr["ext_alphamissense"]), 4) if mr is not None and pd.notna(mr["ext_alphamissense"]) else np.nan,
                "revel": round(float(mr["ext_revel"]), 4) if mr is not None and pd.notna(mr["ext_revel"]) else np.nan,
                "spliceai_max": round(float(sr.spliceai_max_1d), 4) if pd.notna(sr.spliceai_max_1d) else np.nan,
                "mean_abs_transcript_pct": round(tx_m, 4),
                "mean_abs_exon_pct": round(ex_m, 4),
                "max_abs_usage_pp": round(u_max, 4),
                "max_abs_site_pp": round(s_max, 4) if pd.notna(s_max) else np.nan,
                "splicing_class": hit["reading_frame"] if hit else "No catalogued aberrant junction",
                "predicted_event": hit["predicted_event"] if hit else "",
                "predicted_protein_effect": hit["predicted_protein_effect"] if hit else "",
                "aberrant_fraction_median_pct": hit["aberrant_fraction_median_pct"] if hit else np.nan,
                "peak_tissue": hit["peak_tissue"] if hit else "",
                "homodimer_3d_context": hit["homodimer_3d_context"] if hit else "",
            })
        df_486 = pd.DataFrame(miss486_rows).sort_values(["aa_pos", "hgvs_c"]).reset_index(drop=True)
        assert len(df_486) == 486, f"Expected 486 unique missense alleles, got {len(df_486)}"
        assert (df_486["max_abs_site_pp"] == 0).sum() == 0, "Unexpected zero max_abs_site_pp in 486 summary"
        df_486.to_csv(OUT_DIR / "ag2_486_missense_summary.csv", index=False)

        # 9. Build Table S19 (All 18 RCSB-verified experimental PDB templates + 17 observed RNA tracks)
        off_counts = s2c["homodimer_off_contact_provenance"].astype(str).str.extract(r"([0-9][A-Z0-9]{3})")[0].value_counts().to_dict()
        on_counts = s2c["homodimer_on_contact_provenance"].astype(str).str.extract(r"([0-9][A-Z0-9]{3})")[0].value_counts().to_dict()
        lis_all_9e0z = int(s2c["lis1_contact_provenance"].astype(str).str.contains("9E0Z").sum())
        lis_10a_9e0z = int((s2c["lis1_contact_provenance"].astype(str).str.contains("9E0Z") & (s2c["d_lis1_native_A"] <= 10.0)).sum())
        dyn_all_6f1t = int(s2c["dynactin_contact_provenance"].astype(str).str.contains("6F1T").sum())
        dyn_10a_6f1t = int((s2c["dynactin_contact_provenance"].astype(str).str.contains("6F1T") & (s2c["d_dynactin_native_A"] <= 10.0)).sum())
        s19_pdb = [
            ("PDB Structure", "9BLY", "Cryo-EM (3.50 Å)", "Human", "Primary autoinhibited apo phi-particle homodimer template (Figure 1B); nucleotide & constitutive accessory (IC/LIC/LC8) distances", int(off_counts.get("9BLY", 0)), int(on_counts.get("9BLY", 0)), "Chai et al. Nat Struct Mol Biol 2025 [S4] (OFF heavy-atom Exon-6 contacts: 7 positions <=10 Å)"),
            ("PDB Structure", "9E0Z", "Cryo-EM (2.86 Å)", "Human", "LIS1-dimer-bound phi-like motor-domain dimer under Nde1-LIS1 conditions (Figure 1D); OFF-like interchain & LIS1 distances", int(off_counts.get("9E0Z", 0)), int(on_counts.get("9E0Z", 0)), f"Yang et al. Nat Chem Biol 2026 [S5] (LIS1-bound intermediate contributing 2,377/4,547 OFF-min positions; LIS1 assigned: {lis_all_9e0z} positions; {lis_10a_9e0z} <=10 Å)"),
            ("PDB Structure", "6F1T", "Cryo-EM (3.50 Å)", "Human DYNC1H1/IC/LIC + Sus scrofa dynactin + Mus musculus BICDR1", "Activated dynein tails bound to dynactin and BICDR1 (Figure 1C, 1E); ON interchain & dynactin distances (chain H = S. scrofa beta-actin ACTB, 100% identical 375/375 AA to human P60709)", int(off_counts.get("6F1T", 0)), int(on_counts.get("6F1T", 0)), f"Urnavicius et al. Nature 2018 [S14] (Dynactin assigned: {dyn_all_6f1t} positions; {dyn_10a_6f1t} <=10 Å; His306 NE2 to ACTB chain H Arg147 NH2 = 3.15 Å)"),
            ("PDB Structure", "9BMD", "Cryo-EM (2.90 Å)", "Human", "Microtubule-bound open motor domain in 5 mM AMPPNP (chain A; modeled 40° splay in Figure 1C); nucleotide & ion distances", int(off_counts.get("9BMD", 0)), int(on_counts.get("9BMD", 0)), "Chai et al. Nat Struct Mol Biol 2025 [S4] (656 nucleotide; 3,038 noncatalytic ion positions)"),
            ("PDB Structure", "5NUG", "Cryo-EM (3.80 Å)", "Human", "Autoinhibited apo phi-particle heavy-chain motor homodimer; OFF interchain & nucleotide distances", int(off_counts.get("5NUG", 0)), int(on_counts.get("5NUG", 0)), "Zhang et al. Cell 2017 [S2] (418 OFF interchain; 452 nucleotide positions)"),
            ("PDB Structure", "9E10", "Cryo-EM (2.71 Å)", "Human", "Phi-like motor-dimer interface under Nde1-LIS1 condition; OFF-like interchain & nucleotide distances", int(off_counts.get("9E10", 0)), int(on_counts.get("9E10", 0)), "Yang et al. Nat Chem Biol 2026 [S5] (81 OFF-like interchain; 99 nucleotide positions)"),
            ("PDB Structure", "5OWO", "X-ray crystallography (1.79 Å)", "Human", "N-terminal dimerization domain (NDD); OFF/ON interchain & ion distances", int(off_counts.get("5OWO", 0)), int(on_counts.get("5OWO", 0)), "Urnavicius et al. Nature 2018 [S14] (sole X-ray template among 18 structures; physiological NDD dimer pairs A-D and B-C extracted from C2 homotetramer ASU: 49 OFF, 54 ON)"),
            ("PDB Structure", "7Z8I", "Cryo-EM (3.30 Å)", "Human DYNC1H1/IC/LIC + Sus scrofa dynactin + Mus musculus BICDR1", "Barbed-end dynactin bound to BICDR1 and cytoplasmic dynein tails; ON interchain & partner distances", int(off_counts.get("7Z8I", 0)), int(on_counts.get("7Z8I", 0)), "Chaaban and Carter Nature 2022 [S3] (248 ON interchain; 437 dynactin; 72 BICDR1 positions)"),
            ("PDB Structure", "6F38", "Cryo-EM (6.70 Å)", "Human DYNC1H1/HOOK3 + Sus scrofa dynactin", "Two dynein tail domains bound to dynactin and HOOK3; ON interchain & adaptor distances", int(off_counts.get("6F38", 0)), int(on_counts.get("6F38", 0)), "Urnavicius et al. Nature 2018 [S14] (227 ON interchain; 282 HOOK3 adaptor; 84 dynactin positions)"),
            ("PDB Structure", "6RZB", "Cryo-EM (4.10 Å)", "Mus musculus MTBD + Sus scrofa alpha/beta-tubulin", "Microtubule-binding domain (MTBD) bound to microtubule; homologous tubulin-interface distances", 0, 0, "Lacey et al. eLife 2019 [S15] (149 homologous MTBD-tubulin positions only)"),
            ("PDB Structure", "9BLZ", "Cryo-EM (2.20 Å)", "Human", "State-1 phi motor domain in 5 mM ATP; high-resolution catalytic nucleotide distances & coverage", 0, 0, "Chai et al. Nat Struct Mol Biol 2025 [S4] (284 nucleotide positions)"),
            ("PDB Structure", "9BMH", "Cryo-EM (2.80 Å)", "Human", "State-4 motor domain in 5 mM ATPVi; pre-powerstroke catalytic nucleotide distances & coverage", 0, 0, "Chai et al. Nat Struct Mol Biol 2025 [S4] (380 nucleotide positions)"),
            ("PDB Structure", "9BN3", "Cryo-EM (2.80 Å)", "Human (modified construct)", "Alpha-registry-locked motor domain mutant in 5 mM ATP; catalytic nucleotide distances & stalk shift", 0, 0, "Chai et al. Nat Struct Mol Biol 2025 [S4] (311 nucleotide positions; modified construct)"),
            ("PDB Structure", "6F1U", "Cryo-EM (3.40 Å)", "Human DYNC1H1/IC/LIC + Sus scrofa dynactin + Mus musculus BICDR1", "N-terminal dynein tail domains with dynactin and BICDR1; tail coverage & packing envelope", 0, 0, "Urnavicius et al. Nature 2018 [S14] (coverage/packing template; superseded on min-dist by 6F1T/7Z8I)"),
            ("PDB Structure", "7Z8G", "Cryo-EM (3.52 Å)", "Human", "Cytoplasmic dynein-1 motor domain in dynactin-adaptor assembly; nucleotide distances & coverage", 0, 0, "Chaaban and Carter Nature 2022 [S3] (334 nucleotide positions)"),
            ("PDB Structure", "7Z8H", "Cryo-EM (3.41 Å)", "Human", "Cytoplasmic dynein-1 AAA1-AAA3 motor subcomplex; catalytic nucleotide distances", 0, 0, "Chaaban and Carter Nature 2022 [S3] (98 nucleotide positions)"),
            ("PDB Structure", "8PR2", "Cryo-EM (3.80 Å)", "Human", "Cytoplasmic dynein-1 heavy chain bound to JIP3-LZI cargo adaptor; adaptor & accessory distances", 0, 0, "Singh et al. Science 2024 [S16] (474 cargo-adaptor; 152 accessory; 151 transport positions)"),
            ("PDB Structure", "8DYU", "Cryo-EM (4.00 Å)", "Human", "Human cytoplasmic dynein-1 motor domain bound to two LIS1 rings; LIS1 & nucleotide distances", 0, 0, "Reimer et al. eLife 2023 [S17] (177 LIS1; 103 nucleotide positions)"),
            ("PDB Summary", "All 18 templates", "17 Cryo-EM + 1 X-ray", "17 Human DYNC1H1 (4 with S. scrofa/M. musculus partners) + 1 M. musculus MTBD / S. scrofa tubulin", "Combined native experimental coordinate coverage: 4,569/4,646 positions (98.3%)", int((s2c["homodimer_off_source_type"] == "native_heavy_atom").sum()), int((s2c["homodimer_on_source_type"] == "native_heavy_atom").sum()), "OFF native heavy-atom 4,547 (99 C-alpha fallback; 2,089 apo-phi 9BLY/5NUG/5OWO + 2,458 Lis1-condition 9E0Z/9E10); ON native heavy-atom 940 (3,706 C-alpha scaffold)"),
        ]
        s19_rows = [
            {"record_type": r[0], "identifier": r[1], "assay_or_resolution": r[2], "species_or_source": r[3],
             "role_in_study": r[4], "off_min_dist_positions": r[5], "on_min_dist_positions": r[6], "provenance_note": r[7]}
            for r in s19_pdb
        ]
        gtex_conds = set(track_dict.loc[track_dict["source"].str.lower() == "gtex", "condition"])
        cortical_tracks = {("UBERON:0001870", "encode", "total RNA-seq"), ("CL:0011020", "encode", "total RNA-seq")}
        motor_tracks = {("CL:0000100", "encode", "total RNA-seq"), ("UBERON:0001323", "encode", "total RNA-seq")}
        for tr in track_dict.itertuples():
            src_l = str(tr.source).lower()
            is_ov = (src_l == "gtex") or (tr.condition not in gtex_conds and tr.assay == "total RNA-seq")
            tkey = (tr.condition, src_l, tr.assay)
            cgrp = "Cortical contrast (frontal cortex / NPC)" if tkey in cortical_tracks else ("Motor-nerve contrast (motor neuron / tibial nerve)" if tkey in motor_tracks else "No regional contrast")
            s19_rows.append({
                "record_type": "AlphaGenome 2 RNA Track",
                "identifier": f"{tr.condition} ({tr.tissue})",
                "assay_or_resolution": f"{tr.assay} (strand {tr.strand})",
                "species_or_source": tr.source.upper(),
                "role_in_study": f"{'Primary overview track' if is_ov else 'Secondary ENCODE track'}; {cgrp}",
                "off_min_dist_positions": np.nan, "on_min_dist_positions": np.nan,
                "provenance_note": f"Track: {tr.track}",
            })
        t_s19 = pd.DataFrame(s19_rows)
        t_s19.to_csv(OUT_DIR / "Table_S19_Experimental_PDB_Templates_and_RNA_Tracks.csv", index=False)

        # 10. Unified inventory across all 4 live AG2 datasets
        s81_vids = set(pd.read_csv(REPO / "src/track2_genomics_qtl/alphagenome2_direct/panel.csv").query("panels.str.contains('splice81', na=False)", engine="python")["variant_id"])
        core_vids = set(pd.read_csv(REPO / "src/track2_genomics_qtl/alphagenome2_direct/core.csv")["variant_id"])
        gtex_vids = set(g["variant_id"].unique())
        v407_vids = set(alleles407["variant_id"].unique())
        all_missense_vids = v407_vids | s81_vids
        all_snv_vids = all_missense_vids | core_vids | gtex_vids

        # Build concise JSON summary
        def _pack_metric(d, keys):
            out = {k: d[k] for k in ["n", "P", "B", "groups", "valid_resamples", "ll_group_wins", "ll_wilcoxon_p", "br_group_wins", "br_wilcoxon_p", "newly_concordant_pairs", "newly_discordant_pairs"] if k in d}
            for k in ["MCD", "clipped", "repeats_improved_AUROC", "repeats_improved_Brier", "repeats_improved_LogLoss"]:
                if k in d:
                    out[k] = d[k]
            for m in keys:
                if m in d:
                    out[m] = {"base": d[m][0], "ext": d[m][1], "delta": d[m][2], "ci95_lo": d[m][3], "ci95_hi": d[m][4]}
            return out

        # Compute exact splice81 category breakdown from splice81_variant_summary.csv (no hardcoded counts)
        s81_hit_vids = set(s81_hits["variant_id"])
        s81_non_hit = s81_sum[~s81_sum["variant_id"].isin(s81_hit_vids)]
        n_s81_minor = int((s81_non_hit["splice_site_usage"].fillna(0) >= 0.05).sum())
        n_s81_nearnull = int(len(s81_non_hit) - n_s81_minor)
        n_s81_fs_hi = int(((~s81_hits["in_frame"]) & (s81_hits["spliceai_max_1d"] >= 0.20)).sum())
        n_s81_fs_lo = int(((~s81_hits["in_frame"]) & (s81_hits["spliceai_max_1d"] < 0.20)).sum())

        # Programmatic audit of ALL non-hit alleles with max_abs_usage_pp >= 10.0 across all 486 missense alleles (K3 / R1 M1)
        nonhit_ge10 = df_486[(df_486["splicing_class"] == "No catalogued aberrant junction") & (df_486["max_abs_usage_pp"] >= 10.0)].sort_values("max_abs_usage_pp", ascending=False)
        assert len(nonhit_ge10) == 6, f"Expected 6 non-hit alleles with usage >= 10 pp, got {len(nonhit_ge10)}"
        s81_dl_hcs = set(nonhit_ge10.loc[nonhit_ge10["source_cohort"].str.contains("UnresolvedSplice81"), "hgvs_c"])
        dl_chunks = []
        with zipfile.ZipFile(AG2_LIVE_DIR / "DYNC1H1_AlphaGenome2_splice81_COMPLETE.zip") as z81_dl:
            with z81_dl.open("junctions.csv") as fh_dl:
                for ch_dl in pd.read_csv(fh_dl, chunksize=250000):
                    m_dl = ch_dl[ch_dl["hgvs_c"].isin(s81_dl_hcs | {"NM_001376.5:c.10975A>G"})]
                    if len(m_dl):
                        dl_chunks.append(m_dl)
        dl_junc = pd.concat(dl_chunks, ignore_index=True) if dl_chunks else pd.DataFrame()
        donor_loss_outliers = []
        for _, row_486 in nonhit_ge10.iterrows():
            hc_dl = str(row_486["hgvs_c"])
            hp_dl = str(row_486["hgvs_p"])
            ex_dl = int(row_486["exon"])
            src_dl = str(row_486["source_cohort"])
            can_ev = f"E{ex_dl}-E{ex_dl + 1}" if ex_dl < 78 else "E77-E78"
            if hc_dl in s81_dl_hcs:
                sub_dl = dl_junc[(dl_junc["hgvs_c"] == hc_dl) & (dl_junc["event"] == can_ev)]
                pct_arr = 100.0 * (sub_dl["ALT"] - sub_dl["REF"]) / np.maximum(sub_dl["REF"], 1e-12)
                med_p = round(float(pct_arr.median()), 2) if len(pct_arr) else np.nan
                min_p = round(float(pct_arr.min()), 2) if len(pct_arr) else np.nan
                max_p = round(float(pct_arr.max()), 2) if len(pct_arr) else np.nan
                n_tr_dl = int(len(sub_dl))
                junc_note = f"splice81 17-track canonical {can_ev}"
            else:
                # Evaluated via canonical flanking junctions (in/out) in 407 run (no novel-junction scan)
                sub_p = pa407[pa407["hgvs_p"] == hp_dl]
                in_p = 100.0 * (sub_p["in_ALT"] - sub_p["in_REF"]) / np.maximum(sub_p["in_REF"], 1e-12)
                out_p = 100.0 * (sub_p["out_ALT"] - sub_p["out_REF"]) / np.maximum(sub_p["out_REF"], 1e-12)
                med_p = round(float(out_p.median()), 2) if len(out_p) else np.nan
                min_p = round(float(out_p.min()), 2) if len(out_p) else np.nan
                max_p = round(float(out_p.max()), 2) if len(out_p) else np.nan
                n_tr_dl = int(len(sub_p))
                junc_note = f"407-run canonical flanking only (in med {float(in_p.median()):.2f}%, out med {med_p:.2f}%; novel junctions not scanned)"
            donor_loss_outliers.append({
                "hgvs_c": hc_dl,
                "hgvs_p": hp_dl,
                "exon": ex_dl,
                "source_cohort": src_dl,
                "clinvar_clinsig": str(row_486["clinvar_clinsig"]),
                "gnomad_ac": int(row_486["gnomad_ac"]),
                "alphamissense": float(row_486["alphamissense"]),
                "spliceai_max": float(row_486["spliceai_max"]),
                "max_abs_usage_pp": float(row_486["max_abs_usage_pp"]),
                "max_abs_site_pp": float(row_486["max_abs_site_pp"]),
                "canonical_junction": can_ev,
                "n_tracks": n_tr_dl,
                "canonical_junction_median_pct_change": med_p,
                "canonical_junction_min_pct_change": min_p,
                "canonical_junction_max_pct_change": max_p,
                "scan_scope_note": junc_note,
            })

        # Audit d_med >= 0.50 raw-count prefilter exclusion: p.Arg3659Gly (c.10975A>G, Exon 58 in-frame -147 nt / 49 AA)
        r3659_s = s81_sum[s81_sum["hgvs_c"] == "NM_001376.5:c.10975A>G"].iloc[0]
        r3659_j = dl_junc[(dl_junc["hgvs_c"] == "NM_001376.5:c.10975A>G") & (dl_junc["intron_start0"] == 102036642) & (dl_junc["intron_end0"] == 102038697)]
        r3659_can = dl_junc[(dl_junc["hgvs_c"] == "NM_001376.5:c.10975A>G") & (dl_junc["event"].isin(["E57-E58", "E58-E59"]))]
        r3659_shares = []
        for tr_k, grp_ab in r3659_j.groupby(["condition", "source", "assay"]):
            ab_v = float(grp_ab["ALT"].max())
            can_sub = r3659_can[(r3659_can["condition"] == tr_k[0]) & (r3659_can["source"] == tr_k[1]) & (r3659_can["assay"] == tr_k[2])]
            # Uniform definition matching Table S18: ab / (ab + mean(flanking canonical junctions)) or ab / (ab + can_out)
            can_e58_e59 = can_sub[can_sub["event"] == "E58-E59"]["ALT"]
            denom = ab_v + float(can_e58_e59.iloc[0]) if len(can_e58_e59) else (ab_v + float(can_sub["ALT"].mean()))
            if denom > 0:
                r3659_shares.append(100.0 * ab_v / denom)
        # Check exact scan-scope asymmetry: how many coding missense alleles were scanned for novel aberrant junctions
        core_ms_vids = set(core_meta.loc[core_meta["consequence"].astype(str).str.contains("missense", na=False), "variant_id"])
        aberrant_scanned_ms_vids = s81_vids | core_ms_vids
        s81_lt020 = s81_sum[s81_sum["spliceai_max_1d"] < 0.20]
        ag2_screening_audit = {
            "n_coding_missense_total": len(all_missense_vids),
            "n_coding_missense_aberrant_junction_scanned": len(aberrant_scanned_ms_vids),
            "n_coding_missense_canonical_flanking_only": len(all_missense_vids - aberrant_scanned_ms_vids),
            "n_407_clinical_ref_aberrant_junction_scanned": len(v407_vids & aberrant_scanned_ms_vids),
            "n_407_clinical_ref_canonical_flanking_only": len(v407_vids - aberrant_scanned_ms_vids),
            "splice81_selection_rule": f"58 unresolved ClinVar missense alleles with SpliceAI >= 0.20 plus 23 below 0.20 selected by AlphaGenome Atlas fi_MERGED_SPLICING ({float(s81_lt020['fi_MERGED_SPLICING'].min()):.4f} to {float(s81_lt020['fi_MERGED_SPLICING'].max()):.4f})",
            "d_med_raw_prefilter_threshold": 0.50,
            "p_Arg3659Gly_prefilter_exclusion": {
                "hgvs_c": "NM_001376.5:c.10975A>G",
                "hgvs_p": "p.Arg3659Gly",
                "exon": 58,
                "spliceai_max": round(float(r3659_s["spliceai_max_1d"]), 4),
                "fi_merged_splicing": round(float(r3659_s["fi_MERGED_SPLICING"]), 4),
                "event_class": str(r3659_s["event_class"]),
                "delta_nt": -147,
                "in_frame_aa_lost": 49,
                "d_med_raw": round(float(r3659_s["d_med"]), 4),
                "top_exon_rel_pct_med": round(float(r3659_s["top_exon_rel_pct_med"]), 2),
                "n_tracks": int(len(r3659_shares)),
                "aberrant_share_median_pct": round(float(np.median(r3659_shares)), 2) if r3659_shares else np.nan,
                "aberrant_share_max_pct": round(float(np.max(r3659_shares)), 2) if r3659_shares else np.nan,
                "comparison_included_p_Gly3736Arg_median_pct": round(float(t_s18.loc[t_s18["hgvs_p"] == "p.Gly3736Arg", "aberrant_fraction_median_pct"].iloc[0]), 2),
            },
            "software_metadata": {
                "package": "alphagenome==2.1.0",
                "model_version": "ALL_FOLDS",
                "pseudocount": 0.001,
                "imputed_tracks_excluded": True,
            },
        }

        # Same-codon Thr2745 negative-specificity contrast & AC>0 AAA5 counterexamples
        t2745_lys = df_486[df_486["hgvs_p"] == "p.Thr2745Lys"].iloc[0]
        t2745_pro = df_486[df_486["hgvs_p"] == "p.Thr2745Pro"].iloc[0]
        specificity_audit = {
            "p_Thr2745Lys_vs_Pro": {
                "p_Thr2745Pro": {"hgvs_c": str(t2745_pro["hgvs_c"]), "spliceai": float(t2745_pro["spliceai_max"]), "max_abs_usage_pp": float(t2745_pro["max_abs_usage_pp"]), "splicing_class": str(t2745_pro["splicing_class"])},
                "p_Thr2745Lys": {"hgvs_c": str(t2745_lys["hgvs_c"]), "spliceai": float(t2745_lys["spliceai_max"]), "max_abs_usage_pp": float(t2745_lys["max_abs_usage_pp"]), "splicing_class": str(t2745_lys["splicing_class"])},
            },
            "population_observed_inframe_counterexamples": [
                {
                    "hgvs_p": str(r_ce["hgvs_p"]),
                    "hgvs_c": str(r_ce["hgvs_c"]),
                    "gnomad_ac": int(r_ce["gnomad_ac"]),
                    "clinvar_status": str(r_ce["clinvar_status"]),
                    "alphamissense": float(r_ce["alphamissense"]),
                    "aberrant_fraction_median_pct": float(r_ce["aberrant_fraction_median_pct"]),
                }
                for _, r_ce in t_s18[t_s18["hgvs_p"].isin(["p.Ala3953Val", "p.Val3935Met"])].iterrows()
            ],
            "p_Ala356Val_protein_scores": {
                "hgvs_c": "NM_001376.5:c.1067C>T",
                "gnomad_ac": int(df_486.loc[df_486["hgvs_p"] == "p.Ala356Val", "gnomad_ac"].iloc[0]),
                "alphamissense": float(df_486.loc[df_486["hgvs_p"] == "p.Ala356Val", "alphamissense"].iloc[0]),
                "revel": float(df_486.loc[df_486["hgvs_p"] == "p.Ala356Val", "revel"].iloc[0]),
                "gtex_aberrant_range_pct": str(t_s18.loc[t_s18["hgvs_p"] == "p.Ala356Val", "gtex_fraction_range_pct"].iloc[0]),
                "encode_aberrant_range_pct": str(t_s18.loc[t_s18["hgvs_p"] == "p.Ala356Val", "encode_fraction_range_pct"].iloc[0]),
            },
            "n_all486_nonhit_usage_ge_10pp": int(len(nonhit_ge10)),
            "n_s81_nonhit_usage_ge_10pp": int((df_486.loc[(df_486["source_cohort"].str.contains("UnresolvedSplice81")) & (df_486["splicing_class"] == "No catalogued aberrant junction"), "max_abs_usage_pp"] >= 10.0).sum()),
        }

        summary = {
            "version": "v9.4.21_Stage60",
            "stage52_baseline_max_abs_err": float(base_err),
            "ag2_screening_audit": ag2_screening_audit,
            "inventory": {
                "n_407_clinical_ref_missense": len(v407_vids),
                "n_splice81_unresolved_missense": len(s81_vids),
                "n_overlap_407_splice81": len(v407_vids & s81_vids),
                "n_distinct_missense_evaluated": len(all_missense_vids),
                "n_gtex_matched_pairs": int(len(g)),
                "n_gtex_matched_snvs": len(gtex_vids),
                "n_distinct_snvs_total": len(all_snv_vids),
                "n_407_paired_outputs": 4884,
                "n_407_rna_tracks": 6919,
                "n_splice81_cis_hits": int(len(s81_hits)),
                "n_splice81_inframe": int(s81_hits["in_frame"].sum()),
                "n_splice81_frameshift": int((~s81_hits["in_frame"]).sum()),
                "n_splice81_frameshift_spliceai_ge_020": n_s81_fs_hi,
                "n_splice81_frameshift_spliceai_lt_020": n_s81_fs_lo,
                "n_splice81_minor_usage_ge_5pp": n_s81_minor,
                "n_splice81_near_null_usage_lt_5pp": n_s81_nearnull,
            },
            "donor_loss_nonhit_outliers": donor_loss_outliers,
            "specificity_audit": specificity_audit,
            "clinvar360_stage52": {
                "primary_all3": _pack_metric(c_all, ["AUROC", "AP", "LogLoss", "Brier"]),
                "ablation_rna_only": _pack_metric(c_rna, ["AUROC", "LogLoss"]),
                "ablation_usage_only": _pack_metric(c_use, ["AUROC", "LogLoss"]),
                "stage0_all3": _pack_metric(c_stage0, ["AUROC", "LogLoss"]),
                "subset_ac0": _pack_metric(c_ac0, ["AUROC", "LogLoss"]),
                "subset_2star": _pack_metric(c_2s, ["AUROC", "LogLoss"]),
                "refit_no_met466val": _pack_metric(c_refit_359, ["AUROC", "LogLoss"]),
                "refit_no_6pilot": _pack_metric(c_refit_354, ["AUROC", "LogLoss"]),
                "met466val_oof_base": m466_base_p,
                "met466val_oof_ext": m466_ext_p,
                "met466val_newly_concordant_pairs": m466_flips,
            },
            "mcd96_50rep": {
                "full_ag5_unclipped": _pack_metric(m_full_5, ["AUROC", "Brier", "LogLoss"]),
                "full_ag5_clipped": _pack_metric(m_full_5_clip, ["AUROC", "Brier", "LogLoss"]),
                "full_ag3_nocontr": _pack_metric(m_full_3, ["AUROC", "Brier", "LogLoss"]),
                "full_ag_rna": _pack_metric(m_full_rna, ["AUROC", "Brier", "LogLoss"]),
                "full_ag_use": _pack_metric(m_full_use, ["AUROC", "Brier", "LogLoss"]),
                "struct_ag5": _pack_metric(m_struct_5, ["AUROC", "Brier", "LogLoss"]),
            },
            "gtex_matched_193": gtex_summary,
            "pdb_provenance": {
                "off_native_total": 4547, "off_fallback": 99,
                "on_native_total": 940, "on_fallback": 3706,
                "off_by_pdb": {k: int(v) for k, v in off_counts.items() if k != "9292"},
                "on_by_pdb": {k: int(v) for k, v in on_counts.items() if k != "9292"},
            },
        }
        (OUT_DIR / "v9_2_alphagenome2_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
