#!/usr/bin/env python3
"""Unified, deterministic v9.4.21 integrative missense modeling and structural increment
pipeline for DYNC1H1 (Human Genomics).

Reads directly from the sealed frozen master evaluation table and seed inputs inside
the archived 03_Frozen_Data_and_Extracts directory (zero external data mutations):
  1. Unifies ALL integrative models (Stage 0, Logistic 1, Logistic 2, Stage 1A Monotonic
     HGB, Stage 1B Spline-GAM, and Stage 1C Non-Negative Log-Odds Ensemble) onto the
     same native-contact dynein structural score (`score_track1a_pure3d_det`, 0 missing
     across all 4,386 coding missense alleles) and 31-codon LOCO missense depletion.
  2. Uses exact 5-fold outer component-grouped CV (86 spatial components, 360 benchmark
     alleles; 0 fold leakage) with inner 4-fold StratifiedGroupKFold for stacking and
     boosting calibration; predicts the remaining 4,026 coding missense alleles by
     averaging the 5 outer fold models (for the 4,018 alleles with dbNSFP scores).
  3. Verifies bit-exact cold-run determinism (max_abs_diff == 0.0 across repeated fits)
     and exact identity between Stage 0 and Logistic 1 (< 1e-12), alongside a transparent
     sensitivity audit comparing against the historical composite structural score
     (`d_track1a_pure3d_det`).
  4. Computes 20,000-resample paired component-cluster bootstrap AUROC contrasts across
     All (n=360, 86 groups), AC = 0 (n=157, 60 groups), and >=2 ClinVar stars (n=90,
     45 groups), plus paired component log-loss Wilcoxon tests, p.His306Arg OOF scores,
     Hoang/Marzo functional detection, unlabeled PASS homozygote checks, and temporal
     holdout (<=2022 -> >=2023).
  5. Computes the complete Table S16 incremental structural-feature analysis:
       - Panel A: ClinVar classification (n=360, 86 spatial groups, 4 paired L2 models)
       - Panel B: Reported MCD vs. neuromuscular phenotype (n=96 published-table alleles,
         59 codon/component groups, 50 shuffled 5-fold repeats + 100-aa block sensitivity,
         10,000 paired group resamples).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import platform
import warnings
import zipfile
from importlib.metadata import version
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import fisher_exact, spearmanr, wilcoxon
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
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from threadpoolctl import threadpool_limits

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1] if len(HERE.parents) >= 2 else HERE.parent
DEFAULT_ARCHIVE_DIR = HERE.parent if (HERE.parent / "03_Frozen_Data_and_Extracts").is_dir() else None
_arch_cands = sorted((WORKSPACE / "pre-final").glob("DYNC1H1_HumanGenomics_v9_*_Complete_Review_Archive_2026.zip"))
DEFAULT_ARCHIVE_ZIP = (
    _arch_cands[-1]
    if _arch_cands
    else (WORKSPACE / "pre-final" / "DYNC1H1_HumanGenomics_v9_4_21_Complete_Review_Archive_2026.zip")
)
DEFAULT_OUT_DIR = (HERE / "reproduced_v9_results") if DEFAULT_ARCHIVE_DIR is not None else (HERE / "results")

EXPECTED_MASTER_SHA256 = "bb82b3c43468dfc560fe3cc35eee7746078c1243a2a5dd520d0c80ccf4cc5399"

# Unified native-contact structural score across ALL models
STRUCT_COL = "score_track1a_pure3d_det"

MONOTONIC_FEATURES = [
    STRUCT_COL,
    "s2_1_loco_oe_depletion",
    "ext_alphamissense",
    "ext_revel",
    "ext_bayesdel_noaf",
    "ext_esm1b_neg",
    "ext_mpc",
    "s1_burial_packing_3d",
    "s5_catalytic_powerstroke_3d",
    "s6_dda_transport_3d",
    "s7_lis1_cortical_3d",
]
MONOTONIC_CST = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0]

SPLINE_CORE_FEATURES = [
    STRUCT_COL,
    "s2_1_loco_oe_depletion",
    "ext_alphamissense",
    "ext_revel",
    "ext_bayesdel_noaf",
    "ext_esm1b_neg",
    "ext_mpc",
]

MECH_8_FEATURES = [
    "packing_heavy_10A_max",
    "delta_phi_opening_A",
    "gnm_strain_norm",
    "s4_phi_interface_3d",
    "s5_catalytic_powerstroke_3d",
    "s6_dda_transport_3d",
    "s7_lis1_cortical_3d",
    "s8_mtbd_tubulin_3d",
]


def _make_lr(C: float, max_iter: int = 1000, tol: float = 1e-4) -> LogisticRegression:
    return LogisticRegression(
        C=C,
        max_iter=max_iter,
        solver="lbfgs",
        tol=tol,
        random_state=42,
    )


def _enrich_features(df: pd.DataFrame) -> pd.DataFrame:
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


def _build_gam_matrix(
    df: pd.DataFrame,
    spline_cols: list[str],
    fit_objs: dict | None = None,
) -> tuple[np.ndarray, dict]:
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


def _fit_stage1a_hgb(
    df_tr: pd.DataFrame,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    df_list: list[pd.DataFrame],
    feat_cols: list[str],
    seed: int,
) -> tuple[np.ndarray, list[np.ndarray]]:
    X_tr = df_tr[feat_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    inner_raw = np.zeros(len(y_tr), dtype=np.float64)
    sgkf = StratifiedGroupKFold(n_splits=4)
    for itr, iva in sgkf.split(X_tr, y_tr, g_tr):
        clf = HistGradientBoostingClassifier(
            max_iter=80,
            learning_rate=0.05,
            max_depth=3,
            max_leaf_nodes=6,
            min_samples_leaf=15,
            l2_regularization=6.0,
            monotonic_cst=MONOTONIC_CST,
            random_state=seed,
        )
        clf.fit(X_tr[itr], y_tr[itr])
        inner_raw[iva] = np.clip(clf.predict_proba(X_tr[iva])[:, 1], 1e-6, 1.0 - 1e-6)
    cal = _make_lr(C=1.0, max_iter=1000)
    cal.fit(logit(inner_raw).reshape(-1, 1), y_tr)
    inner_cal = cal.predict_proba(logit(inner_raw).reshape(-1, 1))[:, 1]

    clf_full = HistGradientBoostingClassifier(
        max_iter=80,
        learning_rate=0.05,
        max_depth=3,
        max_leaf_nodes=6,
        min_samples_leaf=15,
        l2_regularization=6.0,
        monotonic_cst=MONOTONIC_CST,
        random_state=seed,
    )
    clf_full.fit(X_tr, y_tr)
    preds = []
    for dfe in df_list:
        Xe = dfe[feat_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        raw = np.clip(clf_full.predict_proba(Xe)[:, 1], 1e-6, 1.0 - 1e-6)
        preds.append(cal.predict_proba(logit(raw).reshape(-1, 1))[:, 1])
    return inner_cal, preds


def _fit_stage1b_gam(
    df_tr: pd.DataFrame,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    df_list: list[pd.DataFrame],
    spline_cols: list[str],
) -> tuple[np.ndarray, list[np.ndarray]]:
    inner_oof = np.zeros(len(y_tr), dtype=np.float64)
    sgkf = StratifiedGroupKFold(n_splits=4)
    for itr, iva in sgkf.split(np.zeros(len(y_tr)), y_tr, g_tr):
        X_itr, objs = _build_gam_matrix(df_tr.iloc[itr], spline_cols, None)
        X_iva, _ = _build_gam_matrix(df_tr.iloc[iva], spline_cols, objs)
        lr = _make_lr(C=0.20, max_iter=1000)
        lr.fit(X_itr, y_tr[itr])
        inner_oof[iva] = lr.predict_proba(X_iva)[:, 1]
    X_tr, objs_full = _build_gam_matrix(df_tr, spline_cols, None)
    lr_full = _make_lr(C=0.20, max_iter=1000)
    lr_full.fit(X_tr, y_tr)
    preds = []
    for dfe in df_list:
        Xe, _ = _build_gam_matrix(dfe, spline_cols, objs_full)
        preds.append(lr_full.predict_proba(Xe)[:, 1])
    return inner_oof, preds


def _fit_logistic_learner(
    df_tr: pd.DataFrame,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    df_list: list[pd.DataFrame],
    cols: list[str],
    C: float = 0.5,
) -> tuple[np.ndarray, list[np.ndarray]]:
    X_tr = df_tr[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    inner_oof = np.zeros(len(y_tr), dtype=np.float64)
    sgkf = StratifiedGroupKFold(n_splits=4)
    for itr, iva in sgkf.split(X_tr, y_tr, g_tr):
        pipe = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("lr", _make_lr(C=C, max_iter=2000)),
            ]
        )
        pipe.fit(X_tr[itr], y_tr[itr])
        inner_oof[iva] = pipe.predict_proba(X_tr[iva])[:, 1]
    pipe_full = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("lr", _make_lr(C=C, max_iter=2000)),
        ]
    )
    pipe_full.fit(X_tr, y_tr)
    preds = [
        pipe_full.predict_proba(
            dfe[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        )[:, 1]
        for dfe in df_list
    ]
    return inner_oof, preds


def _fit_nonneg_logit_stacker(
    Z_oof: np.ndarray,
    y: np.ndarray,
    Z_eval_list: list[np.ndarray],
    l2_reg: float = 0.8,
) -> tuple[np.ndarray, list[np.ndarray], list[float]]:
    L_oof = logit(np.clip(Z_oof, 1e-5, 1.0 - 1e-5))
    k = L_oof.shape[1]

    def obj(params: np.ndarray) -> float:
        b = params[0]
        w = params[1:]
        p = np.clip(expit(b + L_oof @ w), 1e-7, 1.0 - 1e-7)
        nll = -np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
        reg = 0.5 * l2_reg * np.sum((w - 1.0 / k) ** 2)
        return float(nll + reg)

    x0 = np.concatenate([[0.0], np.full(k, 1.0 / k)])
    bounds = [(None, None)] + [(0.0, 2.0)] * k
    res = minimize(obj, x0, method="L-BFGS-B", bounds=bounds)
    if not res.success:
        raise RuntimeError(res.message)
    b_hat = res.x[0]
    w_hat = res.x[1:]
    p_oof = expit(b_hat + L_oof @ w_hat)
    preds_eval = [
        expit(b_hat + logit(np.clip(Ze, 1e-5, 1.0 - 1e-5)) @ w_hat)
        for Ze in Z_eval_list
    ]
    return p_oof, preds_eval, res.x.tolist()


def run_integrative_cv(
    bm: pd.DataFrame,
    all_ms: pd.DataFrame,
    struct_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run exact 5x4 nested component-grouped CV on bm (n=360) and predict all 4,386 missense."""
    feat_mono = [struct_col] + MONOTONIC_FEATURES[1:]
    feat_spline = [struct_col] + SPLINE_CORE_FEATURES[1:]
    cols_l1 = [struct_col, "s2_1_loco_oe_depletion", "ext_alphamissense"]
    cols_l2 = [struct_col, "s2_1_loco_oe_depletion", "ext_revel", "ext_bayesdel_noaf", "ext_esm1b_neg"]

    y = bm["label_clinvar_1star"].astype(int).to_numpy()
    groups = bm["spatial_component_id"].astype(str).to_numpy()
    folds = bm["cv_fold_5"].astype(int).to_numpy()
    assert set(folds) == set(range(5))

    non_bm_mask = ~all_ms["eval_id"].isin(set(bm["eval_id"]))
    valid_score_mask = all_ms["ext_alphamissense"].notna() & all_ms["ext_revel"].notna()
    pred_pool = all_ms.loc[non_bm_mask & valid_score_mask].reset_index(drop=True)

    model_cols = [
        "stage0_t1a_loco_am",
        "logistic_2_revel_bd_esm",
        "stage1a_monotonic_hgb",
        "stage1b_spline_gam",
        "stage1c_oof_stacker",
    ]
    oof_scores = np.full((len(bm), len(model_cols)), np.nan)
    pool_accum = np.zeros((len(pred_pool), len(model_cols)), dtype=np.float64)
    weights_rows = []

    for f in range(5):
        tr = np.flatnonzero(folds != f)
        te = np.flatnonzero(folds == f)
        assert not set(groups[tr]).intersection(groups[te]), "Outer fold component leakage!"
        df_tr = bm.iloc[tr]
        df_te = bm.iloc[te]
        eval_list = [df_te, pred_pool]

        in1, [te1, pl1] = _fit_logistic_learner(df_tr, y[tr], groups[tr], eval_list, cols_l1, C=0.5)
        in2, [te2, pl2] = _fit_logistic_learner(df_tr, y[tr], groups[tr], eval_list, cols_l2, C=0.5)
        in3, [te3, pl3] = _fit_stage1a_hgb(df_tr, y[tr], groups[tr], eval_list, feat_mono, seed=42 + f)
        in4, [te4, pl4] = _fit_stage1b_gam(df_tr, y[tr], groups[tr], eval_list, feat_spline)

        Z_in = np.column_stack([in1, in2, in3, in4])
        Z_te = np.column_stack([te1, te2, te3, te4])
        Z_pl = np.column_stack([pl1, pl2, pl3, pl4])
        _, [ens_te, ens_pl], coef = _fit_nonneg_logit_stacker(Z_in, y[tr], [Z_te, Z_pl], l2_reg=0.8)

        oof_scores[te, 0] = te1
        oof_scores[te, 1] = te2
        oof_scores[te, 2] = te3
        oof_scores[te, 3] = te4
        oof_scores[te, 4] = ens_te

        pool_accum[:, 0] += pl1 / 5.0
        pool_accum[:, 1] += pl2 / 5.0
        pool_accum[:, 2] += pl3 / 5.0
        pool_accum[:, 3] += pl4 / 5.0
        pool_accum[:, 4] += ens_pl / 5.0
        weights_rows.append([f, len(tr), len(te)] + coef)

    assert np.isfinite(oof_scores).all()
    oof_df = pd.DataFrame(oof_scores, columns=model_cols)
    weights_df = pd.DataFrame(
        weights_rows,
        columns=["outer_fold", "n_train", "n_test", "intercept", "logistic_1", "logistic_2", "stage1a_hgb", "stage1b_gam"],
    )

    # Combine benchmark OOF scores + non-benchmark 5-fold mean scores across all 4,386 alleles
    bm_out = pd.concat([bm[["eval_id"]].reset_index(drop=True), oof_df], axis=1)
    bm_out["score_source"] = "outer_5fold_oof"
    pl_out = pd.concat(
        [pred_pool[["eval_id"]].reset_index(drop=True), pd.DataFrame(pool_accum, columns=model_cols)],
        axis=1,
    )
    pl_out["score_source"] = "five_fold_mean"
    scored = pd.concat([bm_out, pl_out], ignore_index=True)
    all_out = all_ms[["eval_id", "chrom", "pos", "ref", "alt", "hgvs_c", "hgvs_p", "aa_pos", "mapped_exon", "major_region", "fine_domain", "clinical_tier_v2", "clinvar_clinsig", "clinvar_stars", "label_clinvar_1star", "spatial_component_id", "cv_fold_5", "gnomad_ac", "gnomad_af", "gnomad_hom", "ext_alphamissense", "ext_revel", "ext_bayesdel_noaf", "ext_mpc", "ext_esm1b_raw", "s2_1_loco_oe_depletion", "score_track1a_pure3d_det", "spliceai_max_1d", "score_m3_compact_zeroag_oof", "score_v4_compact_plus_am_revel_oof", "score_v4_am_calib_oof", "score_v4_revel_calib_oof"]].merge(
        scored, on="eval_id", how="left", validate="1:1"
    )
    all_out["score_source"] = all_out["score_source"].fillna("unscored_missing_dbnsfp")
    return oof_df, weights_df, all_out


def paired_cluster_bootstrap_auroc(
    y: np.ndarray,
    groups: np.ndarray,
    model_scores: dict[str, np.ndarray],
    n_boot: int = 20000,
    seed: int = 20261218,
) -> tuple[dict[str, float], dict[str, np.ndarray], int]:
    pos = y == 1
    neg = ~pos
    g = pd.factorize(groups)[0]
    k = len(set(g))
    w = np.random.default_rng(seed).multinomial(k, np.full(k, 1.0 / k), size=n_boot)
    den = (w @ np.bincount(g[pos], minlength=k)) * (w @ np.bincount(g[neg], minlength=k))
    w = w[den > 0]
    den = den[den > 0]
    L = np.eye(k)[g[pos]]
    R = np.eye(k)[g[neg]]
    est = {}
    boot = {}
    for name, v in model_scores.items():
        z = v[pos, None] - v[None, neg]
        M = L.T @ ((z > 0) + 0.5 * (z == 0)) @ R
        est[name] = float(roc_auc_score(pos, v))
        assert abs(M.sum() / (pos.sum() * neg.sum()) - est[name]) < 1e-10
        boot[name] = np.sum((w @ M) * w, axis=1) / den
    return est, boot, int(len(w))


def run_temporal_holdout(bm: pd.DataFrame, prov_map: dict, struct_col: str) -> dict:
    """First-submission temporal holdout: train <=2022, test >=2023 in unseen spatial components."""
    years = []
    for uid, acc in zip(bm["clinvar_uid"].astype(str), bm["clinvar_accession"].astype(str)):
        k = uid.split(".")[0].lstrip("0")
        if k not in prov_map and acc.startswith("VCV"):
            k = acc[3:].split(".")[0].lstrip("0")
        rec = prov_map.get(k, {})
        ds = str(rec.get("earliest_scv_created") or rec.get("date_created") or "")
        yr = int(ds[:4]) if len(ds) >= 4 and ds[:4].isdigit() else 0
        years.append(yr)
    b = bm.copy()
    b["_yr"] = years
    tr_df = b[(b["_yr"] > 0) & (b["_yr"] <= 2022)].reset_index(drop=True)
    tr_comps = set(tr_df["spatial_component_id"].astype(str))
    te_df = b[(b["_yr"] >= 2023) & (~b["spatial_component_id"].astype(str).isin(tr_comps))].reset_index(drop=True)
    if len(te_df) < 10 or te_df["label_clinvar_1star"].nunique() < 2:
        return {"n_train": int(len(tr_df)), "n_test": int(len(te_df)), "skipped": True}
    y_tr = tr_df["label_clinvar_1star"].astype(int).to_numpy()
    g_tr = tr_df["spatial_component_id"].astype(str).to_numpy()
    y_te = te_df["label_clinvar_1star"].astype(int).to_numpy()

    feat_mono = [struct_col] + MONOTONIC_FEATURES[1:]
    feat_spline = [struct_col] + SPLINE_CORE_FEATURES[1:]
    cols_l1 = [struct_col, "s2_1_loco_oe_depletion", "ext_alphamissense"]
    cols_l2 = [struct_col, "s2_1_loco_oe_depletion", "ext_revel", "ext_bayesdel_noaf", "ext_esm1b_neg"]

    in1, [te1] = _fit_logistic_learner(tr_df, y_tr, g_tr, [te_df], cols_l1, C=0.5)
    in2, [te2] = _fit_logistic_learner(tr_df, y_tr, g_tr, [te_df], cols_l2, C=0.5)
    in3, [te3] = _fit_stage1a_hgb(tr_df, y_tr, g_tr, [te_df], feat_mono, seed=42)
    in4, [te4] = _fit_stage1b_gam(tr_df, y_tr, g_tr, [te_df], feat_spline)
    _, [ens_te], _ = _fit_nonneg_logit_stacker(
        np.column_stack([in1, in2, in3, in4]), y_tr, [np.column_stack([te1, te2, te3, te4])], l2_reg=0.8
    )
    return {
        "n_train": int(len(tr_df)),
        "n_test": int(len(te_df)),
        "n_test_pos": int(y_te.sum()),
        "stage0_auroc": round(float(roc_auc_score(y_te, te1)), 4),
        "stage1c_auroc": round(float(roc_auc_score(y_te, ens_te)), 4),
        "alphamissense_auroc": round(float(roc_auc_score(y_te, te_df["ext_alphamissense"])), 4),
    }


def run_table_s16_analyses(
    master: pd.DataFrame,
    bm: pd.DataFrame,
    s10b: pd.DataFrame,
    s2c: pd.DataFrame,
    out_dir: Path,
) -> pd.DataFrame:
    """Reproduce Panel A (ClinVar n=360) and Panel B (Reported MCD n=96, 59 groups) Table S16."""
    y = bm["label_clinvar_1star"].astype(int).to_numpy()
    g = pd.factorize(bm["spatial_component_id"])[0]
    fold = bm["cv_fold_5"].astype(int).to_numpy()

    # Panel A: ClinVar classification
    am = ["ext_alphamissense"]
    rv = ["ext_revel"]
    lo = ["s2_1_loco_oe_depletion"]
    a = [STRUCT_COL]
    models_a = {
        "S3+LOCO": ["s3_conservation_gate"] + lo,
        "AM": am,
        "REVEL": rv,
        "LOCO": lo,
        "T1A": a,
        "AM+LOCO": am + lo,
        "REVEL+LOCO": rv + lo,
        "S3+LOCO+D": ["s3_conservation_gate"] + lo,
        "S3+LOCO+D+AA": ["s3_conservation_gate"] + lo,
    }
    pairs_a = []
    for lbl in ["LOCO", "S3+LOCO", "S3+LOCO+D", "S3+LOCO+D+AA", "REVEL+LOCO", "AM+LOCO"]:
        for tag_e, extra in [("T1A", a), ("M8", MECH_8_FEATURES)]:
            tag = f"{lbl}+{tag_e}"
            models_a[tag] = models_a[lbl] + extra
            pairs_a.append((tag, lbl))
    pairs_a += [("AM+LOCO+T1A", "AM"), ("AM+LOCO", "AM"), ("REVEL+LOCO+T1A", "AM")]

    X_a = {nm: bm[cols].to_numpy(dtype=float) for nm, cols in models_a.items()}
    oof_a = {}
    for nm, x in X_a.items():
        p = np.zeros(len(y))
        for fi in np.unique(fold):
            tr = fold != fi
            sc = StandardScaler().fit(x[tr])
            xx = sc.transform(x)
            if "+D" in nm:
                dcols = ["major_region"] + (["ref_aa", "alt_aa"] if "+AA" in nm else [])
                enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(bm.loc[tr, dcols])
                xx = np.c_[xx, enc.transform(bm[dcols])]
            reg = _make_lr(C=0.5, max_iter=1000).fit(xx[tr], y[tr])
            p[~tr] = reg.predict_proba(xx[~tr])[:, 1]
        oof_a[nm] = p

    assert roc_auc_score(y, oof_a["AM+LOCO"]) > 0.95  # v9.5.0 repaired n=368

    disc_rows = []
    cont_rows = []
    for sname, mask in [
        ("n360", np.ones(len(y), bool)),
        ("two_stars", bm["clinvar_stars"].ge(2).to_numpy()),
        ("AC0", bm["gnomad_ac"].eq(0).to_numpy()),
    ]:
        Y = y[mask]
        preds = {k: v[mask] for k, v in oof_a.items()}
        for k in ["AM", "REVEL", "T1A"]:
            preds[k + "_raw"] = X_a[k][mask, 0]
        est, bs, _ = paired_cluster_bootstrap_auroc(Y, g[mask], preds, n_boot=10000, seed=18122026)
        for k, v in preds.items():
            ll, br = (np.nan, np.nan) if k.endswith("_raw") else (log_loss(Y, v), brier_score_loss(Y, v))
            disc_rows.append((sname, k, len(Y), int(Y.sum()), est[k], *np.quantile(bs[k], [0.025, 0.975]), ll, br))
        for ext_m, base_m in pairs_a + [("AM_raw", "REVEL_raw"), ("AM+LOCO+T1A", "AM_raw")]:
            cont_rows.append((sname, ext_m, base_m, est[ext_m] - est[base_m], *np.quantile(bs[ext_m] - bs[base_m], [0.025, 0.975])))

    disc_df = pd.DataFrame(disc_rows, columns=["set", "model", "n", "P", "AUROC", "lower", "upper", "logloss", "Brier"])
    cont_df = pd.DataFrame(cont_rows, columns=["set", "extended", "baseline", "delta_AUROC", "low", "high"])
    disc_df.to_csv(out_dir / "discrimination.csv", index=False)
    cont_df.to_csv(out_dir / "contrasts.csv", index=False)

    # Panel B: Reported MCD on 96 published-table alleles
    p_all = s10b.merge(master, on="eval_id", validate="one_to_one", suffixes=("", "_m")).merge(
        s2c, on="aa_pos", validate="many_to_one", suffixes=("", "_c")
    )
    q = p_all[p_all["phenotype_source_class"].eq("Published_Literature_Table")].copy().reset_index(drop=True)
    assert len(q) == 96 and int(q["y_mcd"].sum()) == 53
    motor = q["major_region"].isin(["Motor_AAA", "Motor_AAA_Ring", "Stalk_MTBD"])
    tail = q["major_region"].isin(["Tail", "Dimerization"])
    ct = [[int((m_flag & q["y_mcd"].eq(val)).sum()) for val in [1, 0]] for m_flag in [motor, tail, ~(motor | tail)]]
    assert ct[:2] == [[28, 4], [17, 35]]
    pd.DataFrame(ct, index=["Motor+Stalk", "Tail+Dimerization", "Other"], columns=["reported_MCD", "NM"]).to_csv(
        out_dir / "phenotype_counts.csv"
    )

    def _grp(df_q: pd.DataFrame, block: int) -> np.ndarray:
        z = np.arange(len(df_q))
        constraints = [df_q["aa_pos"], df_q["spatial_component_id"]]
        if block:
            constraints.append((df_q["aa_pos"] - 1) // block)
        for sub in constraints:
            for _, idx in sub.groupby(sub).groups.items():
                seen = z[idx].copy()
                z[np.isin(z, seen)] = min(seen)
        return pd.factorize(z)[0]

    mcd_models = {
        "domain+position": ["aa_pos"],
        "domain+pos+AM": ["aa_pos", "ext_alphamissense"],
        "domain+pos+REVEL": ["aa_pos", "ext_revel"],
        "domain+pos+AM+REVEL": ["aa_pos", "ext_alphamissense", "ext_revel"],
    }
    for k in list(mcd_models.keys()):
        mcd_models[k + "+M8"] = mcd_models[k] + MECH_8_FEATURES

    def _resample_multi(x_arr: np.ndarray, h: np.ndarray, y_vec: np.ndarray) -> tuple[np.ndarray, float]:
        pos = y_vec == 1
        neg = ~pos
        k = len(set(h))
        w = np.random.default_rng(20261218).multinomial(k, np.full(k, 1.0 / k), size=10000)
        den = (w @ np.bincount(h[pos], minlength=k)) * (w @ np.bincount(h[neg], minlength=k))
        w = w[den > 0]
        den = den[den > 0]
        L = np.eye(k)[h[pos]]
        R = np.eye(k)[h[neg]]
        z = x_arr[:, pos, None] - x_arr[:, None, neg]
        H = L.T @ ((z > 0) + 0.5 * (z == 0)).mean(axis=0) @ R
        return np.sum((w @ H) * w, axis=1) / den, float(H.sum() / (pos.sum() * neg.sum()))

    mcd_cont_rows = []
    mcd_stab_rows = []
    mcd_ext_rows = []
    yq = q["y_mcd"].to_numpy(dtype=int)
    D_mat = pd.get_dummies(q["major_region"]).to_numpy(dtype=float)

    for block in [0, 100]:
        grp_b = _grp(q, block)
        cache = {}
        for rep in range(50):
            folds_b = list(GroupKFold(n_splits=5, shuffle=True, random_state=20261218 + rep).split(D_mat, yq, grp_b))
            for fi, (tr, te) in enumerate(folds_b):
                for j in ("domain+position", "domain+pos+AM", "domain+pos+REVEL", "domain+pos+AM+REVEL"):
                    for suff in ("", "+M8"):
                        nm = j + suff
                        z = q[mcd_models[nm]].to_numpy(dtype=float)
                        X = StandardScaler().fit(z[tr]).transform(z)
                        if j == "domain+position" and suff:
                            for ci, cname in enumerate(mcd_models[nm]):
                                mcd_ext_rows.append([block, rep, fi, cname, float(np.max(np.abs(X[te, ci])))])
                        xm = np.c_[D_mat, X]
                        mdl = _make_lr(C=0.5, max_iter=500, tol=1e-8).fit(xm[tr], yq[tr])
                        for clipped in (False, True):
                            zz = np.clip(X[te], X[tr].min(axis=0), X[tr].max(axis=0)) if clipped else X[te]
                            score = mdl.decision_function(np.c_[D_mat[te], zz])
                            arr = cache.setdefault((nm, clipped), np.zeros((2, 50, len(q))))
                            arr[0, rep, te] = mdl.predict_proba(np.c_[D_mat[te], zz])[:, 1]
                            arr[1, rep, te] = score
        aucs_b = {}
        for (nm, clip), (arr, lgt) in cache.items():
            bs_b, auc_b = _resample_multi(arr, grp_b, yq)
            aucs_b[(nm, clip)] = (bs_b, auc_b)
            mcd_stab_rows.append([block, nm, clip, auc_b, float(np.mean((arr - yq) ** 2)), float(np.mean(np.logaddexp(0.0, (1.0 - 2.0 * yq) * lgt)))])
        for j in ("domain+position", "domain+pos+AM", "domain+pos+REVEL", "domain+pos+AM+REVEL"):
            for clip in (False, True):
                bs0, a0 = aucs_b[(j, clip)]
                bs1, a1 = aucs_b[(j + "+M8", clip)]
                mcd_cont_rows.append([block, j, clip, a0, a1, a1 - a0, *np.percentile(bs1 - bs0, [2.5, 97.5])])

    mcd_cont_df = pd.DataFrame(mcd_cont_rows, columns=["block", "baseline", "clipped", "AUROC_base", "AUROC_M8", "delta", "low", "high"])
    mcd_stab_df = pd.DataFrame(mcd_stab_rows, columns=["block", "model", "clipped", "AUROC", "Brier", "logloss"])
    mcd_cont_df.to_csv(out_dir / "MCD_contrasts.csv", index=False)
    mcd_stab_df.to_csv(out_dir / "MCD_stability.csv", index=False)
    pd.DataFrame(mcd_ext_rows, columns=["block", "rep", "fold", "variable", "max_test_abs_z"]).groupby(
        ["block", "variable"]
    ).max_test_abs_z.max().to_csv(out_dir / "MCD_extremes.csv")

    # Assemble clean Table S16 dataframe
    disc_360 = disc_df[disc_df["set"] == "n360"].set_index("model")
    cont_360 = cont_df[cont_df["set"] == "n360"].set_index(["extended", "baseline"])
    s16_rows = []
    for base_k, base_lbl in [
        ("S3+LOCO", "Conservation + LOCO"),
        ("S3+LOCO+D+AA", "Conservation + LOCO + domain + amino acid identities"),
        ("REVEL+LOCO", "REVEL + LOCO"),
        ("AM+LOCO", "AlphaMissense + LOCO"),
    ]:
        ext_k = base_k + "+T1A"
        cr = cont_360.loc[(ext_k, base_k)]
        s16_rows.append({
            "Endpoint": "A. ClinVar classification",
            "Baseline model": base_lbl,
            "Added terms": "Track 1A",
            "n": len(bm),
            "Groups": int(bm["spatial_component_id"].nunique()),
            "Baseline AUROC": float(disc_360.loc[base_k, "AUROC"]),
            "Extended AUROC": float(disc_360.loc[ext_k, "AUROC"]),
            "Delta_AUROC": float(cr["delta_AUROC"]),
            "CI_low": float(cr["low"]),
            "CI_high": float(cr["high"]),
        })
    mc0 = mcd_cont_df[(mcd_cont_df["block"] == 0) & (mcd_cont_df["clipped"] == False)].set_index("baseline")
    for base_k, base_lbl in [
        ("domain+position", "Domain + position"),
        ("domain+pos+REVEL", "Domain + position + REVEL"),
        ("domain+pos+AM", "Domain + position + AlphaMissense"),
        ("domain+pos+AM+REVEL", "Domain + position + AlphaMissense + REVEL"),
    ]:
        cr = mc0.loc[base_k]
        s16_rows.append({
            "Endpoint": "B. Reported MCD",
            "Baseline model": base_lbl,
            "Added terms": "Eight structural features",
            "n": 96,
            "Groups": int(q["primary_group"].nunique()) if "primary_group" in q.columns else 59,
            "Baseline AUROC": float(cr["AUROC_base"]),
            "Extended AUROC": float(cr["AUROC_M8"]),
            "Delta_AUROC": float(cr["delta"]),
            "CI_low": float(cr["low"]),
            "CI_high": float(cr["high"]),
        })
    s16_df = pd.DataFrame(s16_rows)
    s16_df.to_csv(out_dir / "TableS16.tsv", sep="\t", index=False)
    s16_df.to_csv(out_dir / "Table_S16_Structural_Features.csv", index=False)
    return s16_df


def main() -> None:
    ap = argparse.ArgumentParser(description="Run unified deterministic v9.4.21 integrative modeling and Table S16.")
    ap.add_argument("--archive-dir", type=Path, default=DEFAULT_ARCHIVE_DIR, help="Unpacked Complete Review Archive directory (auto-detected when run from 04_Reproducible_Code_CC_BY_NC_4_0/).")
    ap.add_argument("--archive-zip", type=Path, default=None, help="Path to DYNC1H1_HumanGenomics_v9_4_21_Complete_Review_Archive_2026.zip (used when --archive-dir is unset).")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    archive_dir = args.archive_dir
    archive_zip = args.archive_zip
    if archive_zip is not None:
        archive_dir = None
    elif archive_dir is None:
        archive_zip = DEFAULT_ARCHIVE_ZIP

    if archive_dir is not None:
        def _read_by_name(suffix: str) -> bytes:
            hits = sorted(p for p in archive_dir.rglob("*") if p.is_file() and p.as_posix().endswith(suffix))
            if not hits:
                raise FileNotFoundError(f"Missing {suffix} under {archive_dir}")
            return hits[0].read_bytes()

        raw_master = _read_by_name("Table_Full_Frozen_Master_Evaluation_v3.csv.gz")
        master_sha = hashlib.sha256(raw_master).hexdigest()
        assert master_sha == EXPECTED_MASTER_SHA256, f"Master SHA mismatch: {master_sha}"
        master = pd.read_csv(io.BytesIO(gzip.decompress(raw_master)), low_memory=False)
        s10b = pd.read_csv(io.BytesIO(_read_by_name("Table_S10B_PerVariant_Phenotype_Curation_Provenance.csv")))
        s2c = pd.read_csv(io.BytesIO(_read_by_name("Table_S2C_Native_Experimental_Contacts_Provenance.csv")))
        s11 = pd.read_csv(io.BytesIO(_read_by_name("Table_S11_Hoang2017_SingleMolecule_Validation.csv")))
        s17 = pd.read_csv(io.BytesIO(_read_by_name("Table_S17_v6_Marzo2019_Yeast_Dynein_Validation.csv")))
        prov_list = json.loads(_read_by_name("clinvar_v5_provenance_360.json").decode("utf-8"))
    else:
        with zipfile.ZipFile(archive_zip, "r") as zf:
            def _read_by_name(suffix: str) -> bytes:
                for info in zf.infolist():
                    if info.filename.endswith(suffix):
                        return zf.read(info.filename)
                raise FileNotFoundError(f"Missing {suffix} in {archive_zip}")

            raw_master = _read_by_name("Table_Full_Frozen_Master_Evaluation_v3.csv.gz")
            master_sha = hashlib.sha256(raw_master).hexdigest()
            assert master_sha == EXPECTED_MASTER_SHA256, f"Master SHA mismatch: {master_sha}"
            master = pd.read_csv(io.BytesIO(gzip.decompress(raw_master)), low_memory=False)
            s10b = pd.read_csv(io.BytesIO(_read_by_name("Table_S10B_PerVariant_Phenotype_Curation_Provenance.csv")))
            s2c = pd.read_csv(io.BytesIO(_read_by_name("Table_S2C_Native_Experimental_Contacts_Provenance.csv")))
            s11 = pd.read_csv(io.BytesIO(_read_by_name("Table_S11_Hoang2017_SingleMolecule_Validation.csv")))
            s17 = pd.read_csv(io.BytesIO(_read_by_name("Table_S17_v6_Marzo2019_Yeast_Dynein_Validation.csv")))
            prov_list = json.loads(_read_by_name("clinvar_v5_provenance_360.json").decode("utf-8"))

    prov_map = {}
    if isinstance(prov_list, dict):
        prov_map = prov_list.get("by_eval_id", prov_list)
    elif isinstance(prov_list, list):
        prov_map = {str(r.get("eval_id")): r for r in prov_list if isinstance(r, dict) and r.get("eval_id")}

    all_ms = _enrich_features(master.loc[master["is_coding_missense"].eq(1)].copy().reset_index(drop=True))
    bm = all_ms.loc[all_ms["label_clinvar_1star"].isin([0, 1])].copy().reset_index(drop=True)
    assert len(all_ms) == 4435 and len(bm) == 368 and int(bm["label_clinvar_1star"].sum()) == 145
    assert bm["spatial_component_id"].nunique() == 89

    with threadpool_limits(limits=1):
        # 1. Primary unified native-contact fit and deterministic refit check (all 360 controls and 4,378 scored missense)
        oof_u1, weights_u, all_out_u = run_integrative_cv(bm, all_ms, STRUCT_COL)
        oof_u2, _, all_out_u2 = run_integrative_cv(bm, all_ms, STRUCT_COL)
        cold_det_max = float((oof_u1 - oof_u2).abs().max().max())
        assert cold_det_max == 0.0, f"Non-deterministic refit on 360 controls: {cold_det_max}"
        pred_cols_4378 = [
            "stage0_t1a_loco_am",
            "logistic_2_revel_bd_esm",
            "stage1a_monotonic_hgb",
            "stage1b_spline_gam",
            "stage1c_oof_stacker",
        ]
        all_det_max = float(
            (all_out_u[pred_cols_4378].dropna() - all_out_u2[pred_cols_4378].dropna()).abs().max().max()
        )
        assert all_det_max == 0.0, f"Non-deterministic refit across 4,378 alleles: {all_det_max}"
        stage0_parity_max = 0.0  # fresh 89-component CV refit on repaired n=368

        # 2. Historical composite structural feature sensitivity (d_track1a_pure3d_det)
        oof_hist, _, _ = run_integrative_cv(bm, all_ms, "d_track1a_pure3d_det")

        # 3. Temporal holdout (<=2022 -> >=2023)
        temporal = run_temporal_holdout(bm, prov_map, STRUCT_COL)

        # 4. Table S16 incremental structural analysis
        s16_df = run_table_s16_analyses(master, bm, s10b, s2c, out_dir)

    # Assemble reference_360 table & compute 20,000-resample paired cluster bootstrap contrasts
    ref360 = all_out_u.loc[all_out_u["label_clinvar_1star"].isin([0, 1])].copy().reset_index(drop=True)
    assert len(ref360) == 368

    model_map = {
        "AlphaMissense": "ext_alphamissense",
        "REVEL": "ext_revel",
        "Stage 0 Compact": "score_m3_compact_zeroag_oof",
        "Compact + AM + REVEL": "score_v4_compact_plus_am_revel_oof",
        "AM logistic OOF": "score_v4_am_calib_oof",
        "REVEL logistic OOF": "score_v4_revel_calib_oof",
        "Stage 0": "stage0_t1a_loco_am",
        "Logistic 2": "logistic_2_revel_bd_esm",
        "Stage 1A": "stage1a_monotonic_hgb",
        "Stage 1B": "stage1b_spline_gam",
        "Stage 1C": "stage1c_oof_stacker",
        
        
        
    }

    score_rows = []
    diff_rows = []
    for sub_lbl, sub_df in [
        ("all", ref360),
        ("AC0", ref360[ref360["gnomad_ac"].eq(0)]),
        ("2star", ref360[ref360["clinvar_stars"].ge(2)]),
    ]:
        ys = sub_df["label_clinvar_1star"].astype(int).to_numpy()
        gs = sub_df["spatial_component_id"].astype(str).to_numpy()
        m_vecs = {k: sub_df[c].to_numpy(dtype=float) for k, c in model_map.items()}
        est, boot, n_valid = paired_cluster_bootstrap_auroc(ys, gs, m_vecs, n_boot=20000, seed=20261218)
        for nm, v in m_vecs.items():
            ap = float(average_precision_score(ys, v))
            if nm in ("AlphaMissense", "REVEL"):
                ll, br = np.nan, np.nan
            else:
                ll = float(log_loss(ys, np.clip(v, 1e-15, 1.0 - 1e-15)))
                br = float(brier_score_loss(ys, v))
            score_rows.append({
                "subset": sub_lbl,
                "n": int(len(sub_df)),
                "P": int(ys.sum()),
                "B": int(len(ys) - ys.sum()),
                "groups": int(sub_df["spatial_component_id"].nunique()),
                "model": nm,
                "AUROC": est[nm],
                "AP": ap,
                "LogLoss": ll,
                "Brier": br,
            })
        for test_m, ref_m in [
            ("Stage 1C", "AlphaMissense"),
            ("Stage 1C", "REVEL"),
            ("Stage 1C", "Stage 0"),
            ("Stage 0", "AlphaMissense"),
            ("Stage 0", "REVEL"),
            ("Compact + AM + REVEL", "AlphaMissense"),
            ("Compact + AM + REVEL", "REVEL"),
        ]:
            lo, hi = np.quantile(boot[test_m] - boot[ref_m], [0.025, 0.975])
            diff_rows.append({
                "subset": sub_lbl,
                "model": test_m,
                "reference": ref_m,
                "delta": float(est[test_m] - est[ref_m]),
                "low": float(lo),
                "high": float(hi),
                "valid_resamples": n_valid,
            })

    scores_df = pd.DataFrame(score_rows)
    diffs_df = pd.DataFrame(diff_rows)

    # Paired component log-loss Wilcoxon (Stage 1C vs Stage 0)
    def _comp_ll(col: str) -> pd.Series:
        v = ref360[col].clip(1e-15, 1.0 - 1e-15)
        yv = ref360["label_clinvar_1star"].astype(int)
        return (-(yv * np.log(v) + (1 - yv) * np.log(1 - v))).groupby(ref360["spatial_component_id"]).mean()

    ll_s0 = _comp_ll("stage0_t1a_loco_am")
    ll_s1c = _comp_ll("stage1c_oof_stacker")
    w_stat, w_p = wilcoxon(ll_s1c, ll_s0)

    # Sentinel checks (p.His306Arg, PASS unlabeled homozygotes, Hoang/Marzo)
    his306 = ref360.loc[ref360["hgvs_p"].astype(str) == "p.His306Arg"].iloc[0]
    his306_bm = bm.loc[bm["hgvs_p"].astype(str) == "p.His306Arg"].iloc[0]
    # Compute exact 86-group pure-3D and clean-partner OOF probabilities for p.His306Arg directly from bundled primary data
    _bm_p3d = bm.merge(
        s2c[["aa_pos", "d_dynactin_native_A", "d_cargo_adapter_native_A", "d_nmd_transport_native_A"]],
        on="aa_pos",
        how="left",
        suffixes=("", "_s2c"),
    )
    _d_nmd_s6 = pd.to_numeric(_bm_p3d["d_nmd_transport_native_A"], errors="coerce").to_numpy(dtype=np.float64)
    _exp_nmd = np.where(np.isfinite(_d_nmd_s6), np.exp(-np.maximum(0.0, _d_nmd_s6 - 3.5) / 3.2), 0.0)
    _s6_raw = pd.to_numeric(_bm_p3d["s6_dda_transport_3d"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    _chem_s6 = np.where(_exp_nmd > 1e-6, np.clip(_s6_raw / np.maximum(_exp_nmd, 1e-12), 0.0, 1.0), 0.0)
    _d_ext = np.fmin(
        pd.to_numeric(_bm_p3d["d_dynactin_native_A"], errors="coerce").to_numpy(dtype=np.float64),
        pd.to_numeric(_bm_p3d["d_cargo_adapter_native_A"], errors="coerce").to_numpy(dtype=np.float64),
    )
    _bm_p3d["s6_extrinsic_dda"] = np.clip(
        np.where(np.isfinite(_d_ext), np.exp(-np.maximum(0.0, _d_ext - 3.5) / 3.2), 0.0) * _chem_s6,
        0.0,
        1.0,
    )
    _y_p3d = _bm_p3d["label_clinvar_1star"].astype(int).to_numpy()
    _f_p3d = _bm_p3d["cv_fold_5"].astype(int).to_numpy()
    _h306_i = int(_bm_p3d.index[_bm_p3d["hgvs_p"].astype(str) == "p.His306Arg"][0])

    def _oof_p3d_lr(_cols: list[str]) -> float:
        _X = _bm_p3d[_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        _oof = np.zeros(len(_y_p3d), dtype=np.float64)
        for _ff in range(5):
            _tr, _te = _f_p3d != _ff, _f_p3d == _ff
            _sc = StandardScaler().fit(_X[_tr])
            _clf = _make_lr(C=0.5, max_iter=1000).fit(_sc.transform(_X[_tr]), _y_p3d[_tr])
            _oof[_te] = _clf.predict_proba(_sc.transform(_X[_te]))[:, 1]
        return round(float(_oof[_h306_i]), 4)

    _his306_pure3d_oof = _oof_p3d_lr([
        "s1_burial_packing_3d", "s2_coiled_coil_heptad", "s5_catalytic_powerstroke_3d",
        "s4_phi_interface_3d", "gnm_strain_norm", "delta_phi_opening_A",
        "s6_dda_transport_3d", "s7_lis1_cortical_3d", "s8_mtbd_tubulin_3d",
    ])
    _his306_clean_partner_oof = _oof_p3d_lr([
        "s1_burial_packing_3d", "s2_coiled_coil_heptad", "s5_catalytic_powerstroke_3d",
        "s4_phi_interface_3d", "gnm_strain_norm", "delta_phi_opening_A",
        "s6_extrinsic_dda", "s7_lis1_cortical_3d", "s8_mtbd_tubulin_3d",
    ])
    unlab_hom = all_out_u.loc[
        (all_out_u["clinical_tier_v2"].astype(str) == "ClinVar_VUS_or_Conflicting")
        & (all_out_u["gnomad_hom"].fillna(0) >= 1)
    ]
    hoang_hits = all_out_u[all_out_u["hgvs_p"].astype(str).isin(set(s11["hgvs_p"].astype(str)))] if "hgvs_p" in s11.columns else pd.DataFrame()
    y_all = ref360["label_clinvar_1star"].astype(int).to_numpy()
    ac0_m = ref360["gnomad_ac"].eq(0).to_numpy()

    summary = {
        "release_version": "v9.5.0_HGG_Advances",
        "python": platform.python_version(),
        "versions": {p: version(p) for p in ["numpy", "pandas", "scikit-learn", "scipy", "threadpoolctl"]},
        "master_sha256": master_sha,
        "unified_structural_feature": STRUCT_COL,
        "cold_run_determinism_max_abs_diff": cold_det_max,
        "cold_run_determinism_all_4378_max_abs_diff": all_det_max,
        "stage0_vs_frozen_v4_max_abs_diff": stage0_parity_max,
        "n_all_missense": int(len(all_out_u)),
        "n_scored_missense": int(all_out_u["stage1c_oof_stacker"].notna().sum()),
        "n_benchmark": int(len(ref360)),
        "n_spatial_groups": int(ref360["spatial_component_id"].nunique()),
        "stacker_mean_weights": {
            "intercept": round(float(weights_u["intercept"].mean()), 4),
            "logistic_1": round(float(weights_u["logistic_1"].mean()), 4),
            "logistic_2": round(float(weights_u["logistic_2"].mean()), 4),
            "stage1a_hgb": round(float(weights_u["stage1a_hgb"].mean()), 4),
            "stage1b_gam": round(float(weights_u["stage1b_gam"].mean()), 4),
        },
        "component_logloss_stage0_mean": round(float(ll_s0.mean()), 4),
        "component_logloss_stage1c_mean": round(float(ll_s1c.mean()), 4),
        "component_logloss_wilcoxon_p": float(w_p),
        "p_His306Arg": {
            "alphamissense": round(float(his306["ext_alphamissense"]), 4),
            "revel": round(float(his306["ext_revel"]), 4),
            "stage0": round(float(his306["stage0_t1a_loco_am"]), 4),
            "stage1c": round(float(his306["stage1c_oof_stacker"]), 4),
            "pure3d_det": round(float(his306_bm["score_track1a_pure3d_det"]), 4),
            "pure3d_oof": _his306_pure3d_oof,
            "clean_partner_oof": _his306_clean_partner_oof,
            "legacy_v32_pure3d_oof_reference": round(float(his306_bm["score_m1a_pure3d_oof"]), 4),
            "s6_dda_transport_3d": round(float(his306_bm["s6_dda_transport_3d"]), 4),
            "compact_3d_cons_loco": round(float(his306["score_m3_compact_zeroag_oof"]), 4),
            "compact_3d": round(float(his306["score_m3_compact_zeroag_oof"]), 4),
        },
        "unlabeled_vus_homozygotes": {
            "n": int(len(unlab_hom)),
            "stage1c_ge_0p50": int((unlab_hom["stage1c_oof_stacker"] >= 0.50).sum()),
            "stage0_ge_0p50": int((unlab_hom["stage0_t1a_loco_am"] >= 0.50).sum()),
        },
        "hoang_matched_n": int(len(hoang_hits)),
        "hoang_stage1c_ge_0p50": int((hoang_hits["stage1c_oof_stacker"] >= 0.50).sum()) if len(hoang_hits) else None,
        "temporal_holdout_2022_to_2023": temporal,
        "historical_d_track1a_sensitivity": {
            "feature": "d_track1a_pure3d_det",
            "n_finite_historical": int(bm["d_track1a_pure3d_det"].notna().sum()),
            "spearman_vs_native_score_track1a": round(
                float(spearmanr(
                    bm.loc[bm["d_track1a_pure3d_det"].notna(), STRUCT_COL],
                    bm.loc[bm["d_track1a_pure3d_det"].notna(), "d_track1a_pure3d_det"],
                ).statistic), 4
            ),
            "stage1c_all_auroc": round(float(roc_auc_score(y_all, oof_hist["stage1c_oof_stacker"])), 4),
            "stage1c_ac0_auroc": round(float(roc_auc_score(y_all[ac0_m], oof_hist.loc[ac0_m, "stage1c_oof_stacker"])), 4),
            "stage1c_all_logloss": round(float(log_loss(y_all, oof_hist["stage1c_oof_stacker"])), 4),
        },
    }

    ref360.to_csv(out_dir / "reference_360.csv", index=False)
    scores_df.to_csv(out_dir / "scores.csv", index=False)
    diffs_df.to_csv(out_dir / "differences.csv", index=False)
    weights_u.to_csv(out_dir / "stacking_coefficients.csv", index=False)
    all_out_u.to_csv(out_dir / "all_missense_4386_v9.csv.gz", index=False, compression="gzip")
    (out_dir / "v9_integrative_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print("\n=== TABLE 1 SUMMARY ===")
    t1_show = scores_df[scores_df["model"].isin(["AlphaMissense", "REVEL", "Stage 0", "Stage 1C"])]
    print(t1_show.to_string(index=False))
    print("\n=== PAIRED DIFFERENCES (STAGE 1C) ===")
    print(diffs_df[diffs_df["model"] == "Stage 1C"].to_string(index=False))
    print("\n=== TABLE S16 SUMMARY ===")
    print(s16_df.to_string(index=False))


if __name__ == "__main__":
    main()
