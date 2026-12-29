#!/usr/bin/env python3
"""v9.5.0 deterministic AlphaGenome 2 integration strictly on top of the
repaired n = 368 (89-component) native-subfeature integrative ensemble and 50-repeat MCD CV.

Merges:
  - DYNC1H1_AG2_407_Analysepaket.zip (407 clinical/reference missense alleles)
  - results_core (13-allele pilot, 81-allele splice81, 193-pair GTEx eQTL)
  - src/v9_5_hgg_option_a/ag2_restored (11 restored exons 11/46-48 alleles scored live with alphagenome==2.1.0 ALL_FOLDS 1Mb)

Zero baseline drift (<1e-10 vs out_v9/reference_360.csv).
"""

from __future__ import annotations

import json
import os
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
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from threadpoolctl import threadpool_limits

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

HERE = Path(__file__).resolve().parent
BASE_V95 = HERE.parent
REPO = BASE_V95.parents[1]
DATA_V95 = BASE_V95 / "data_v9_5"
OUT_V9 = BASE_V95 / "out_v9"
AG2_RESTORED_DIR = BASE_V95 / "ag2_restored"
AG2_407_ZIP = REPO / "DYNC1H1_AG2_407_Analysepaket.zip"
AG2_LIVE_DIR = REPO / "src" / "track2_genomics_qtl" / "alphagenome2_direct" / "results_core"
OUT_DIR = BASE_V95 / "out_v9_2"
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

    eps = 1e-15
    pb = np.clip(p_base, eps, 1.0 - eps)
    pe = np.clip(p_ext, eps, 1.0 - eps)
    ll_b = -(y * np.log(pb) + (1 - y) * np.log(1 - pb))
    ll_e = -(y * np.log(pe) + (1 - y) * np.log(1 - pe))
    br_b = (y - pb) ** 2
    br_e = (y - pe) ** 2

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
        M = np.zeros((k, k), dtype=np.float64)
        np.add.at(M, (gp[:, None], gn[None, :]), cmp)
        return np.einsum("bi,ij,bj->b", wv, M, wv) / denv

    d_auc = _boot_auroc(p_ext) - _boot_auroc(p_base)

    n_g = np.bincount(g_codes, minlength=k).astype(float)
    n_tot = wv @ n_g
    d_ll = (wv @ (np.bincount(g_codes, weights=ll_e, minlength=k) - np.bincount(g_codes, weights=ll_b, minlength=k))) / n_tot
    d_br = (wv @ (np.bincount(g_codes, weights=br_e, minlength=k) - np.bincount(g_codes, weights=br_b, minlength=k))) / n_tot

    df_tmp = pd.DataFrame({"g": groups, "ll_b": ll_b, "ll_e": ll_e, "br_b": br_b, "br_e": br_e}).groupby("g").mean()
    ll_wins = int((df_tmp["ll_e"] < df_tmp["ll_b"]).sum())
    br_wins = int((df_tmp["br_e"] < df_tmp["br_b"]).sum())
    ll_wilc = float(stats.wilcoxon(df_tmp["ll_b"], df_tmp["ll_e"]).pvalue)
    br_wilc = float(stats.wilcoxon(df_tmp["br_b"], df_tmp["br_e"]).pvalue)

    con_b = (p_base[pos_idx, None] > p_base[neg_idx][None, :])
    con_e = (p_ext[pos_idx, None] > p_ext[neg_idx][None, :])
    newly_con = int((~con_b & con_e).sum())
    newly_dis = int((con_b & ~con_e).sum())
    pos_flip_counts = (~con_b & con_e).sum(axis=1)

    def _boot_ap(scores):
        order = np.argsort(-scores, kind="mergesort")
        y_ord = y[order]
        g_ord = g_codes[order]
        out = np.empty(len(wv), dtype=np.float64)
        bs = 2000
        for s0 in range(0, len(wv), bs):
            wc = wv[s0:s0 + bs]
            sw = wc[:, g_ord].astype(np.float64)
            tp = np.cumsum(sw * y_ord[None, :], axis=1)
            fp_tp = np.cumsum(sw, axis=1)
            prec = np.divide(tp, fp_tp, out=np.zeros_like(tp, dtype=np.float64), where=fp_tp > 0)
            out[s0:s0 + bs] = np.sum(prec * (sw * y_ord[None, :]), axis=1) / tp[:, -1]
        return out

    d_ap = _boot_ap(p_ext) - _boot_ap(p_base)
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


def run_mcd_50rep(q: pd.DataFrame, models: dict[str, list[str]], n_repeats: int = 50, n_boot: int = 10000):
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
    n_tot = wv @ np.bincount(group, minlength=k).astype(float)

    def _compare(base_name: str, ext_name: str, clipped: bool = False):
        pb_all = np.clip(cache[base_name, clipped], 1e-15, 1 - 1e-15)
        pe_all = np.clip(cache[ext_name, clipped], 1e-15, 1 - 1e-15)
        aucs_b = [roc_auc_score(y, pb_all[r]) for r in range(n_repeats)]
        aucs_e = [roc_auc_score(y, pe_all[r]) for r in range(n_repeats)]
        br_b = [brier_score_loss(y, pb_all[r]) for r in range(n_repeats)]
        br_e = [brier_score_loss(y, pe_all[r]) for r in range(n_repeats)]
        ll_b = [log_loss(y, pb_all[r]) for r in range(n_repeats)]
        ll_e = [log_loss(y, pe_all[r]) for r in range(n_repeats)]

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
        master = pd.read_csv(DATA_V95 / "Table_Full_Frozen_Master_Evaluation_v3.csv.gz", compression="gzip", low_memory=False)
        s10b = pd.read_csv(DATA_V95 / "seed_inputs" / "Table_S10B_PerVariant_Phenotype_Curation_Provenance.csv")
        s2c = pd.read_csv(DATA_V95 / "seed_inputs" / "Table_S2C_Native_Experimental_Contacts_Provenance.csv")
        t1_exons = pd.read_csv(DATA_V95 / "seed_inputs" / "Table_S1_78_Canonical_Exons_Symmetry_NMD_and_DualTrack_Summary.csv")
        r368_s52 = pd.read_csv(OUT_V9 / "reference_360.csv")

        with zipfile.ZipFile(AG2_407_ZIP) as z:
            feat407 = pd.read_csv(z.open("all/features.csv"))
            alleles407 = pd.read_csv(z.open("alleles/alleles.csv"))
            pa407 = pd.read_csv(z.open("all/paired_assays.csv"))
            track_dict = pd.read_csv(z.open("track_dictionary.csv"))

        # Merge newly scored 11 restored alleles (8 benchmark controls + 3 splice-alert VUS)
        feat_rest = pd.read_csv(AG2_RESTORED_DIR / "features_restored_11.csv")
        pa_rest = pd.read_csv(AG2_RESTORED_DIR / "paired_assays_restored_11.csv")
        junc_rest = pd.read_csv(AG2_RESTORED_DIR / "junctions_restored_11.csv")
        assert len(feat_rest) == 11, f"Expected 11 restored AG2 features, got {len(feat_rest)}"

        feat_all = pd.concat([feat407, feat_rest], ignore_index=True).drop_duplicates("variant_id", keep="first")
        pa_all = pd.concat([pa407, pa_rest], ignore_index=True)

        # 2. Align repaired n = 368 ClinVar benchmark on Stage 52 native features + AlphaGenome 2 features
        bm = master.loc[master["is_coding_missense"].eq(1) & master["label_clinvar_1star"].isin([0, 1])].copy().reset_index(drop=True)
        bm = _enrich(bm)
        assert len(bm) == 368 and np.array_equal(bm["eval_id"].to_numpy(), r368_s52["eval_id"].to_numpy()), "Reference 368 eval_id mismatch"
        bm["variant_id"] = "chr14:" + bm["pos"].astype(int).astype(str) + ":" + bm["ref"].astype(str) + ">" + bm["alt"].astype(str)
        bm = bm.merge(feat_all[["variant_id"] + AG_MCD_COLS + ["mean_abs_transcript_pct", "mean_abs_exon_pct", "max_abs_usage_pp", "max_abs_site_pp"]], on="variant_id", how="left", validate="1:1")
        assert bm[AG_CLINVAR_COLS].notna().all().all(), f"Missing AG2 features on 368 controls: {bm.loc[bm['ag_tx'].isna(), 'hgvs_p'].tolist()}"

        # 3. Verify exact baseline reproduction (<1e-10)
        oof_base, _ = run_s52_cv(bm, [])
        base_err = np.abs(oof_base["stage1c_oof_stacker"].to_numpy() - r368_s52["stage1c_oof_stacker"].to_numpy()).max()
        print(f"v9.5.0 n=368 baseline reproduction max_abs_error = {base_err:.3e}")
        assert base_err < 1e-10, f"Baseline drift detected: {base_err}"

        # 4. Run ClinVar n=368 AG2 extensions & ablations
        oof_ext_all, _ = run_s52_cv(bm, AG_CLINVAR_COLS)
        oof_ext_rna, _ = run_s52_cv(bm, ["ag_tx", "ag_ex"])
        oof_ext_use, _ = run_s52_cv(bm, ["ag_usage"])

        y368 = bm["label_clinvar_1star"].astype(int).to_numpy()
        g368 = bm["spatial_component_id"].astype(str).to_numpy()
        n_grp = int(bm["spatial_component_id"].nunique())

        c_all = paired_cluster_bootstrap_metrics(y368, g368, oof_base["stage1c_oof_stacker"].to_numpy(), oof_ext_all["stage1c_oof_stacker"].to_numpy())
        c_rna = paired_cluster_bootstrap_metrics(y368, g368, oof_base["stage1c_oof_stacker"].to_numpy(), oof_ext_rna["stage1c_oof_stacker"].to_numpy())
        c_use = paired_cluster_bootstrap_metrics(y368, g368, oof_base["stage1c_oof_stacker"].to_numpy(), oof_ext_use["stage1c_oof_stacker"].to_numpy())
        c_stage0 = paired_cluster_bootstrap_metrics(y368, g368, oof_base["stage0_t1a_loco_am"].to_numpy(), oof_ext_all["stage0_t1a_loco_am"].to_numpy())

        m_ac0 = bm["gnomad_ac"].eq(0).to_numpy()
        m_2s = bm["clinvar_stars"].ge(2).to_numpy()
        c_ac0 = paired_cluster_bootstrap_metrics(y368[m_ac0], g368[m_ac0], oof_base["stage1c_oof_stacker"].to_numpy()[m_ac0], oof_ext_all["stage1c_oof_stacker"].to_numpy()[m_ac0])
        c_2s = paired_cluster_bootstrap_metrics(y368[m_2s], g368[m_2s], oof_base["stage1c_oof_stacker"].to_numpy()[m_2s], oof_ext_all["stage1c_oof_stacker"].to_numpy()[m_2s])

        idx_m466 = int(np.flatnonzero(bm["hgvs_p"].eq("p.Met466Val"))[0])
        m466_base_p = float(oof_base.loc[idx_m466, "stage1c_oof_stacker"])
        m466_ext_p = float(oof_ext_all.loc[idx_m466, "stage1c_oof_stacker"])
        m466_pos_k = int(np.flatnonzero(c_all["pos_idx"] == idx_m466)[0])
        m466_flips = int(c_all["pos_flip_counts"][m466_pos_k])

        pilot_ref_vids = set(pd.read_csv(REPO / "src/track2_genomics_qtl/alphagenome2_direct/core.csv")["variant_id"]) & set(bm["variant_id"])
        bm_no_m466 = bm.loc[~bm["hgvs_p"].eq("p.Met466Val")].copy().reset_index(drop=True)
        oof_b_367, _ = run_s52_cv(bm_no_m466, [])
        oof_e_367, _ = run_s52_cv(bm_no_m466, AG_CLINVAR_COLS)
        c_refit_367 = paired_cluster_bootstrap_metrics(bm_no_m466["label_clinvar_1star"].astype(int).to_numpy(), bm_no_m466["spatial_component_id"].astype(str).to_numpy(), oof_b_367["stage1c_oof_stacker"].to_numpy(), oof_e_367["stage1c_oof_stacker"].to_numpy())

        bm_no_p6 = bm.loc[~bm["variant_id"].isin(pilot_ref_vids)].copy().reset_index(drop=True)
        oof_b_362, _ = run_s52_cv(bm_no_p6, [])
        oof_e_362, _ = run_s52_cv(bm_no_p6, AG_CLINVAR_COLS)
        c_refit_362 = paired_cluster_bootstrap_metrics(bm_no_p6["label_clinvar_1star"].astype(int).to_numpy(), bm_no_p6["spatial_component_id"].astype(str).to_numpy(), oof_b_362["stage1c_oof_stacker"].to_numpy(), oof_e_362["stage1c_oof_stacker"].to_numpy())

        oof_368_out = bm[["eval_id", "variant_id", "hgvs_c", "hgvs_p", "label_clinvar_1star", "spatial_component_id", "cv_fold_5", "gnomad_ac", "clinvar_stars"]].copy()
        oof_368_out["s52_ensemble_base"] = oof_base["stage1c_oof_stacker"].to_numpy()
        oof_368_out["s52_ensemble_ag2_all"] = oof_ext_all["stage1c_oof_stacker"].to_numpy()
        oof_368_out["s52_ensemble_ag2_rna"] = oof_ext_rna["stage1c_oof_stacker"].to_numpy()
        oof_368_out["s52_ensemble_ag2_usage"] = oof_ext_use["stage1c_oof_stacker"].to_numpy()
        oof_368_out["s52_stage0_base"] = oof_base["stage0_t1a_loco_am"].to_numpy()
        oof_368_out["s52_stage0_ag2_all"] = oof_ext_all["stage0_t1a_loco_am"].to_numpy()
        oof_368_out.to_csv(OUT_DIR / "s52_clinvar368_ag2_oof.csv", index=False)

        # 5. Run 50-repeat MCD n=96 analysis (unchanged 96 published-table alleles)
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
        q = q.merge(feat_all[["variant_id"] + AG_MCD_COLS], on="variant_id", how="left", validate="1:1")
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

        # 6. GTEx matched eQTL summary (193 pairs, 89 intragenic SNVs)
        gtex_expr = pd.read_csv(AG2_LIVE_DIR / "tables_gtex_matched" / "expression.csv")
        g = gtex_expr[(gtex_expr["source"].str.lower() == "gtex") & (gtex_expr["gtex_NES"].notna())].copy().reset_index(drop=True)
        g["same_sign"] = (g["gtex_NES"] * g["log2_ratio_pc001"]) > 0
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
        g_pos = g["variant_id"].astype(str).str.split(":").str[1].astype(int)
        g_span_kb = round(float((g_pos.max() - g_pos.min()) / 1000.0), 1)
        gtex_summary = {
            "n_pairs": int(len(g)), "n_snvs": int(g["variant_id"].nunique()), "genomic_span_kb": g_span_kb,
            "same_sign": int(g["same_sign"].sum()), "same_sign_pct": float(100.0 * g["same_sign"].mean()),
            "cluster89_ci95_lo": round(float(gt_ci_lo), 2), "cluster89_ci95_hi": round(float(gt_ci_hi), 2),
            "spearman_rho": float(stats.spearmanr(g["gtex_NES"], g["log2_ratio_pc001"]).statistic),
            "spearman_p": float(stats.spearmanr(g["gtex_NES"], g["log2_ratio_pc001"]).pvalue),
            "max_abs_log2": float(g["log2_ratio_pc001"].abs().max()),
            "by_tissue": {},
        }
        for tis, sub in g.groupby("tissue"):
            gtex_summary["by_tissue"][tis] = {
                "n": int(len(sub)), "n_nes_pos": int((sub["gtex_NES"] > 0).sum()), "n_nes_neg": int((sub["gtex_NES"] < 0).sum()),
                "nes_min": round(float(sub["gtex_NES"].min()), 4), "nes_max": round(float(sub["gtex_NES"].max()), 4),
                "same_sign": int(sub["same_sign"].sum()), "pct": float(100.0 * sub["same_sign"].mean()),
                "rho": float(stats.spearmanr(sub["gtex_NES"], sub["log2_ratio_pc001"]).statistic),
                "max_abs_log2": float(sub["log2_ratio_pc001"].abs().max()),
            }

        # 7. Export Table S17 (with Ebene-2 fix: p.Met466Val score shift on FULL-COHORT row, NOT n=367 exclusion row!)
        s17_rows = []
        def _add_s17(section, contrast, n, n_pos, grp, metric, tup, extra=""):
            s17_rows.append({
                "section": section, "comparison": contrast, "n": n, "cases_or_positive": n_pos, "groups": grp,
                "metric": metric, "baseline": round(tup[0], 8), "extended": round(tup[1], 8),
                "delta_ext_minus_base": round(tup[2], 8), "ci95_lo": round(tup[3], 8), "ci95_hi": round(tup[4], 8),
                "detail": extra,
            })

        for met in ["AUROC", "AP", "LogLoss", "Brier"]:
            ex_note = f"{c_all['ll_group_wins']}/{n_grp} groups improved (Wilcoxon P = {c_all['ll_wilcoxon_p']:.4f})" if met == "LogLoss" else (
                f"{c_all['br_group_wins']}/{n_grp} groups improved (Wilcoxon P = {c_all['br_wilcoxon_p']:.4f})" if met == "Brier" else (
                    f"{c_all['newly_concordant_pairs']} newly concordant vs {c_all['newly_discordant_pairs']} discordant pairs ({m466_flips} involve p.Met466Val, whose full-cohort OOF score shifted {m466_base_p:.4f} to {m466_ext_p:.4f})" if met == "AUROC" else ""
                )
            )
            _add_s17("A. ClinVar primary extension", "Integrative ensemble + 3 AlphaGenome 2 features (RNA, exon, usage)", c_all["n"], c_all["P"], c_all["groups"], met, c_all[met], ex_note)
        _add_s17("B. ClinVar ablations and subsets", "Integrative ensemble + RNA coverage only (2 features)", c_rna["n"], c_rna["P"], c_rna["groups"], "AUROC", c_rna["AUROC"], "Transcript and affected-exon coverage")
        _add_s17("B. ClinVar ablations and subsets", "Integrative ensemble + splice-site usage only (1 feature)", c_use["n"], c_use["P"], c_use["groups"], "AUROC", c_use["AUROC"], "Local 500-nt peak splice-site usage")
        _add_s17("B. ClinVar ablations and subsets", "Baseline integrative model + 3 AlphaGenome 2 features", c_stage0["n"], c_stage0["P"], c_stage0["groups"], "AUROC", c_stage0["AUROC"], "Three-predictor logistic baseline extended")
        _add_s17("B. ClinVar ablations and subsets", "gnomAD AC = 0 subset (integrative ensemble + 3 AlphaGenome 2)", c_ac0["n"], c_ac0["P"], c_ac0["groups"], "AUROC", c_ac0["AUROC"], "Evaluated on full-368 held-out folds")
        _add_s17("B. ClinVar ablations and subsets", "Two-star ClinVar subset (integrative ensemble + 3 AlphaGenome 2)", c_2s["n"], c_2s["P"], c_2s["groups"], "AUROC", c_2s["AUROC"], "Evaluated on full-368 held-out folds")
        _add_s17("B. ClinVar ablations and subsets", "Post-hoc full refit excluding p.Met466Val (n = 367)", c_refit_367["n"], c_refit_367["P"], c_refit_367["groups"], "AUROC", c_refit_367["AUROC"], "p.Met466Val removed prior to training and evaluation")
        _add_s17("B. ClinVar ablations and subsets", f"Post-hoc full refit excluding {len(pilot_ref_vids)} pilot reference alleles (n = {len(bm_no_p6)})", c_refit_362["n"], c_refit_362["P"], c_refit_362["groups"], "AUROC", c_refit_362["AUROC"], f"All {len(pilot_ref_vids)} pilot reference alleles removed before training")

        for met in ["AUROC", "Brier", "LogLoss"]:
            rep_k = f"repeats_improved_{met}"
            _add_s17("C. Reported MCD (50 repeats)", "Full model (domain + pos + AM + REVEL + 8 structural) + 5 AlphaGenome 2", m_full_5["n"], m_full_5["MCD"], m_full_5["groups"], met, m_full_5[met], f"Improved in {m_full_5[rep_k]}/50 repeats (unclipped)")
        _add_s17("C. Reported MCD (50 repeats)", "Full model + 5 AlphaGenome 2 features (clipped sensitivity)", m_full_5_clip["n"], m_full_5_clip["MCD"], m_full_5_clip["groups"], "AUROC", m_full_5_clip["AUROC"], f"Improved in {m_full_5_clip['repeats_improved_AUROC']}/50 repeats (clipped)")
        _add_s17("C. Reported MCD (50 repeats)", "Full model + 3 AlphaGenome 2 features (no tissue contrasts)", m_full_3["n"], m_full_3["MCD"], m_full_3["groups"], "AUROC", m_full_3["AUROC"], f"Improved in {m_full_3['repeats_improved_AUROC']}/50 repeats")
        _add_s17("C. Reported MCD (50 repeats)", "Full model + RNA coverage and regional contrast", m_full_rna["n"], m_full_rna["MCD"], m_full_rna["groups"], "AUROC", m_full_rna["AUROC"], f"Improved in {m_full_rna['repeats_improved_AUROC']}/50 repeats")
        _add_s17("C. Reported MCD (50 repeats)", "Full model + splice-site usage and regional contrast", m_full_use["n"], m_full_use["MCD"], m_full_use["groups"], "AUROC", m_full_use["AUROC"], f"Improved in {m_full_use['repeats_improved_AUROC']}/50 repeats")
        _add_s17("C. Reported MCD (50 repeats)", "Structural model (domain + pos + 8 structural) + 5 AlphaGenome 2", m_struct_5["n"], m_struct_5["MCD"], m_struct_5["groups"], "AUROC", m_struct_5["AUROC"], f"Improved in {m_struct_5['repeats_improved_AUROC']}/50 repeats")

        s17_rows.append({
            "section": "D. Matched GTEx eQTL direction test", "comparison": "All 193 matched intragenic GTEx eQTL pairs (89 correlated LD-proxy SNVs)",
            "n": gtex_summary["n_pairs"], "cases_or_positive": gtex_summary["same_sign"], "groups": gtex_summary["n_snvs"],
            "metric": "Sign concordance (%)", "baseline": 50.0, "extended": round(gtex_summary["same_sign_pct"], 2),
            "delta_ext_minus_base": round(gtex_summary["same_sign_pct"] - 50.0, 2),
            "ci95_lo": gtex_summary["cluster89_ci95_lo"], "ci95_hi": gtex_summary["cluster89_ci95_hi"],
            "detail": f"Descriptive only (100% uniform NES sign per tissue across {g_span_kb:.1f} kb: 49/49 fibroblasts neg, 89/89 muscle neg, 55/55 LCL pos; ALL_FOLDS overlaps GTEx); 89-SNV cluster 95% CI {gtex_summary['cluster89_ci95_lo']:.1f}-{gtex_summary['cluster89_ci95_hi']:.1f}%; max |log2| = {gtex_summary['max_abs_log2']:.4f}",
        })
        for tis, td in gtex_summary["by_tissue"].items():
            s17_rows.append({
                "section": "D. Matched GTEx eQTL direction test", "comparison": f"GTEx {tis}",
                "n": td["n"], "cases_or_positive": td["same_sign"], "groups": td["n"],
                "metric": "Sign concordance (%)", "baseline": 50.0, "extended": round(td["pct"], 2),
                "delta_ext_minus_base": round(td["pct"] - 50.0, 2), "ci95_lo": np.nan, "ci95_hi": np.nan,
                "detail": f"GTEx NES {td['n_nes_pos']}+/{td['n_nes_neg']}- ({td['nes_min']:.4f} to {td['nes_max']:.4f}); Spearman rho = {td['rho']:.4f}; max |log2| = {td['max_abs_log2']:.4f}",
            })
        t_s17 = pd.DataFrame(s17_rows)
        t_s17.to_csv(OUT_DIR / "Table_S17_AlphaGenome2_Model_Extension_and_GTEx.csv", index=False)
        g[["variant_id", "hgvs_c", "hgvs_p", "condition", "tissue", "REF", "ALT", "log2_ratio_pc001", "alt_share_proxy", "gtex_NES", "same_sign"]].to_csv(OUT_DIR / "ag2_gtex_matched_193.csv", index=False)

        # 8. Inspect novel aberrant junctions among the 11 restored alleles (same criteria as splice81: d_med >= 0.50 & aberrant fraction >= 5%)
        ex_bounds = {int(r["exon_number"]): (int(r["genomic_start_grch38"]) - 1, int(r["genomic_end_grch38"])) for _, r in t1_exons.iterrows()}
        m_idx = master.copy()
        m_idx["variant_id"] = "chr14:" + m_idx["pos"].astype(int).astype(str) + ":" + m_idx["ref"].astype(str) + ">" + m_idx["alt"].astype(str)
        m_lut = m_idx.drop_duplicates("variant_id").set_index("variant_id")

        restored_aberrant_hits = []
        restored_junction_audit = []
        for fr in feat_rest.itertuples():
            vid = fr.variant_id
            ex = int(fr.nearest_exon)
            sub_j = junc_rest[junc_rest["variant_id"] == vid].copy()
            can_sub = sub_j[sub_j["event"].isin([f"E{ex-1}-E{ex}", f"E{ex}-E{ex+1}"])].groupby(["condition", "tissue", "source", "assay"], as_index=False)[["REF", "ALT"]].mean()
            oth = sub_j[sub_j["event"] == "other"].copy()
            best_row = None
            if len(oth):
                oth["d_alt_ref"] = oth["ALT"] - oth["REF"]
                for (ist, ien), grp in oth.groupby(["intron_start0", "intron_end0"]):
                    d_med = float(grp["d_alt_ref"].median())
                    if d_med < 0.50:
                        continue
                    mm = grp[["condition", "tissue", "source", "assay", "REF", "ALT"]].merge(can_sub, on=["condition", "tissue", "source", "assay"], suffixes=("_ab", "_can"))
                    if not len(mm):
                        continue
                    mm["aberr_pct"] = 100.0 * mm["ALT_ab"] / np.maximum(mm["ALT_ab"] + mm["ALT_can"], 1e-12)
                    mm["ref_pct"] = 100.0 * mm["REF_ab"] / np.maximum(mm["REF_ab"] + mm["REF_can"], 1e-12)
                    med_pct = float(mm["aberr_pct"].median())
                    ref_med = float(mm["ref_pct"].median())
                    if med_pct >= 5.0 and (med_pct - ref_med) >= 5.0:
                        # Classify event relative to exon boundaries
                        ex_s0, ex_e0 = ex_bounds[ex]
                        prev_e0 = ex_bounds[ex - 1][1] if (ex - 1) in ex_bounds else -1
                        next_s0 = ex_bounds[ex + 1][0] if (ex + 1) in ex_bounds else -1
                        if int(ist) == prev_e0 and int(ien) == next_s0:
                            delta_nt = -(ex_e0 - ex_s0)
                            ev_lbl = f"E{ex-1}-E{ex+1} skipE{ex} ({delta_nt} nt)"
                        elif int(ien) == next_s0:
                            delta_nt = int(ist) - ex_e0
                            ev_lbl = f"E{ex}({delta_nt:+d}nt)-E{ex+1}"
                        elif int(ist) == prev_e0:
                            delta_nt = ex_s0 - int(ien)
                            ev_lbl = f"E{ex-1}-E{ex}({delta_nt:+d}nt)"
                        else:
                            delta_nt = 0
                            ev_lbl = f"novel_{int(ist)}_{int(ien)}"
                        in_fr = (delta_nt != 0) and (abs(delta_nt) % 3 == 0)
                        cand = {
                            "variant_id": vid, "hgvs_c": fr.hgvs_c, "hgvs_p": fr.hgvs_p, "exon": ex,
                            "intron_start0": int(ist), "intron_end0": int(ien), "ev_label": ev_lbl,
                            "delta_nt": int(delta_nt), "in_frame": bool(in_fr), "d_med": round(d_med, 3),
                            "ref_med_pct": round(ref_med, 2), "med_pct": round(med_pct, 2),
                            "gtex_rng": f"{mm.loc[mm['source']=='gtex','aberr_pct'].min():.1f}-{mm.loc[mm['source']=='gtex','aberr_pct'].max():.1f}",
                            "enc_rng": f"{mm.loc[mm['source']=='encode','aberr_pct'].min():.1f}-{mm.loc[mm['source']=='encode','aberr_pct'].max():.1f}",
                            "n_tracks": int(len(mm)),
                            "peak_tissue": f"{mm.loc[mm['aberr_pct'].idxmax(),'tissue']} ({str(mm.loc[mm['aberr_pct'].idxmax(),'source']).upper()})",
                            "mm": mm,
                        }
                        if best_row is None or cand["med_pct"] > best_row["med_pct"]:
                            best_row = cand
            restored_junction_audit.append({
                "variant_id": vid, "hgvs_c": fr.hgvs_c, "hgvs_p": fr.hgvs_p, "exon": ex,
                "max_abs_usage_pp": round(float(fr.max_abs_usage_pp), 4),
                "max_abs_site_pp": round(float(fr.max_abs_site_pp), 4),
                "mean_abs_exon_pct": round(float(fr.mean_abs_exon_pct), 4),
                "aberrant_hit": best_row["ev_label"] if best_row else None,
                "aberrant_med_pct": best_row["med_pct"] if best_row else None,
                "in_frame": best_row["in_frame"] if best_row else None,
            })
            if best_row is not None:
                restored_aberrant_hits.append(best_row)

        # Build Table S18, ag2_497_missense_summary.csv, ag2_tissue_profiles_key_alleles.csv, Table S19
        s81_hits = pd.read_csv(AG2_LIVE_DIR / "tables_splice81" / "splice81_verified_cis_hits_with_provenance.csv")
        core_targets = pd.read_csv(AG2_LIVE_DIR / "tables_core" / "targets.csv")
        core_exons = pd.read_csv(AG2_LIVE_DIR / "tables_core" / "exons.csv")
        s81_exons = pd.read_csv(AG2_LIVE_DIR / "tables_splice81" / "exons.csv")

        hit_hgvs_set = set(s81_hits["hgvs_c"].unique())
        j_chunks = []
        with zipfile.ZipFile(AG2_LIVE_DIR / "DYNC1H1_AlphaGenome2_splice81_COMPLETE.zip") as z81:
            with z81.open("junctions.csv") as fh:
                for ch in pd.read_csv(fh, chunksize=250000):
                    mm_c = ch[ch["hgvs_c"].isin(hit_hgvs_set)]
                    if len(mm_c):
                        j_chunks.append(mm_c)
        s81_junc = pd.concat(j_chunks, ignore_index=True)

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
            ex_sub = s81_exons[(s81_exons["hgvs_c"] == r.hgvs_c) & (s81_exons["exon"] == ex)].copy()
            ex_sub["exon_rna_pct"] = 100.0 * (ex_sub["ALT"] - ex_sub["REF"]) / np.maximum(ex_sub["REF"], 1e-12)
            m = m.merge(ex_sub[["condition", "source", "assay", "exon_rna_pct"]], on=["condition", "source", "assay"], how="left")
            g_f = m.loc[m["source"] == "gtex", "aberr_frac_pct"]
            e_f = m.loc[m["source"] == "encode", "aberr_frac_pct"]
            pk_row = m.loc[m["aberr_frac_pct"].idxmax()]
            s81_uniform_stats[r.hgvs_c] = {
                "n_tracks": int(len(m)), "med": float(m["aberr_frac_pct"].median()),
                "gtex_rng": f"{g_f.min():.1f}-{g_f.max():.1f}" if len(g_f) else "n/a",
                "enc_rng": f"{e_f.min():.1f}-{e_f.max():.1f}" if len(e_f) else "n/a",
                "peak_tissue": str(pk_row["tissue"]), "peak_source": str(pk_row["source"]).upper(), "peak_pct": float(pk_row["aberr_frac_pct"]),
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

        # Add any restored aberrant hits to tissue profiles too
        for rh in restored_aberrant_hits:
            for tr_r in rh["mm"].itertuples():
                tissue_profile_rows.append({
                    "hgvs_c": rh["hgvs_c"], "hgvs_p": rh["hgvs_p"], "event_label": rh["ev_label"],
                    "reading_frame": "In-frame (3n)" if rh["in_frame"] else "Frameshift (non-3n)",
                    "condition": tr_r.condition, "tissue": tr_r.tissue, "source": tr_r.source, "assay": tr_r.assay,
                    "ref_aberr_pct": round(float(tr_r.ref_pct), 4),
                    "alt_aberr_pct": round(float(tr_r.aberr_pct), 4),
                    "exon_rna_pct": np.nan,
                })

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
                "n_tracks": int(len(m)), "med": float(m["aberr_frac_pct"].median()),
                "gtex_rng": f"{g_f.min():.1f}-{g_f.max():.1f}", "enc_rng": f"{e_f.min():.1f}-{e_f.max():.1f}",
                "gtex_rng_4": f"{g_f.min():.4f}-{g_f.max():.4f}", "enc_rng_4": f"{e_f.min():.4f}-{e_f.max():.4f}",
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

        # Copy 13-allele pilot summary from v9_2 (unchanged)
        pd.read_csv(REPO / "src/v9_humgenomics/results_v9_2/ag2_pilot13_summary.csv").to_csv(OUT_DIR / "ag2_pilot13_summary.csv", index=False)
        pd.read_csv(REPO / "src/v9_humgenomics/results_v9_2/Table_S19_Experimental_PDB_Templates_and_RNA_Tracks.csv").to_csv(OUT_DIR / "Table_S19_Experimental_PDB_Templates_and_RNA_Tracks.csv", index=False)

        # Build Table S18 (original 22 rows + any newly verified restored aberrant hits!)
        s81_ov = pd.read_csv(AG2_LIVE_DIR / "tables_splice81" / "overview_channels.csv")
        s81_sp = pd.read_csv(AG2_LIVE_DIR / "tables_splice81" / "splice_peaks.csv")
        s81_sum = pd.read_csv(AG2_LIVE_DIR / "tables_splice81" / "splice81_variant_summary.csv")
        ov_keys_81 = set(zip(s81_ov["condition"], s81_ov["source"], s81_ov["assay"]))
        ov_conds_81 = set(s81_ov["condition"])
        s81_ov12_usage_lut, s81_ov12_site_lut = {}, {}
        for vid_k in s81_sum["variant_id"].unique():
            su = s81_sp[(s81_sp["variant_id"] == vid_k) & (s81_sp["kind"] == "splice_site_usage") & (s81_sp["region"] == "local_500nt")]
            su = su[su.apply(lambda x: (x["condition"], x["source"], x["assay"]) in ov_keys_81, axis=1)]
            s81_ov12_usage_lut[vid_k] = float((100.0 * su["delta_ALT_REF"].abs()).max()) if len(su) else 0.0
            ss = s81_sp[(s81_sp["variant_id"] == vid_k) & (s81_sp["kind"] == "splice_sites") & (s81_sp["region"] == "local_500nt") & (s81_sp["condition"].isin(ov_conds_81))]
            s81_ov12_site_lut[vid_k] = float((100.0 * ss["delta_ALT_REF"].abs()).max()) if len(ss) else np.nan

        t_s18_prev = pd.read_csv(REPO / "src/v9_humgenomics/results_v9_2/Table_S18_AlphaGenome2_Verified_Cis_Splicing_Catalog.csv")
        t_s18_prev["series"] = t_s18_prev["series"].astype(str).str.replace("n = 360", "n = 368", regex=False)
        extra_s18 = []
        for rh in restored_aberrant_hits:
            mr = m_lut.loc[rh["variant_id"]]
            fr_row = feat_rest[feat_rest["variant_id"] == rh["variant_id"]].iloc[0]
            extra_s18.append({
                "series": "Restored exons 11/46-48 screen",
                "variant_id": rh["variant_id"], "hgvs_c": rh["hgvs_c"], "hgvs_p": rh["hgvs_p"],
                "exon_or_intron": f"Exon {rh['exon']}", "domain": str(mr["fine_domain"]),
                "clinvar_status": f"{mr['clinvar_clinsig']} ({int(mr['clinvar_stars'])}-star)",
                "gnomad_ac": int(mr["gnomad_ac"]) if pd.notna(mr["gnomad_ac"]) else 0,
                "alphamissense": round(float(mr["ext_alphamissense"]), 4) if pd.notna(mr["ext_alphamissense"]) else np.nan,
                "revel": round(float(mr["ext_revel"]), 4) if pd.notna(mr["ext_revel"]) else np.nan,
                "spliceai_max": round(float(mr["spliceai_max_1d"]), 4),
                "max_abs_usage_pp": round(float(fr_row["max_abs_usage_pp"]), 2),
                "predicted_event": rh["ev_label"],
                "reading_frame": "In-frame (3n)" if rh["in_frame"] else "Frameshift (non-3n)",
                "predicted_protein_effect": f"{'In-frame' if rh['in_frame'] else 'Frameshift / NMD-prone'} ({rh['ev_label']})",
                "aberrant_fraction_median_pct": rh["med_pct"],
                "gtex_fraction_range_pct": rh["gtex_rng"], "encode_fraction_range_pct": rh["enc_rng"],
                "peak_tissue": rh["peak_tissue"],
                "homodimer_3d_context": "Restored exon 11/46-48 allele; ClinGen HI = 0 context if frameshift",
            })
        t_s18 = pd.concat([t_s18_prev, pd.DataFrame(extra_s18)], ignore_index=True) if extra_s18 else t_s18_prev
        t_s18.to_csv(OUT_DIR / "Table_S18_AlphaGenome2_Verified_Cis_Splicing_Catalog.csv", index=False)

        # Unified 497-missense summary table (486 original + 11 restored)
        prev_486 = pd.read_csv(REPO / "src/v9_humgenomics/results_v9_2/ag2_486_missense_summary.csv")
        prev_486["source_cohort"] = prev_486["source_cohort"].astype(str).str.replace("ClinVar360", "ClinVar368", regex=False)
        # Add explicit scan_scope column (fixes Ebene-2 Figure 6A gray-point grouping cleanly!)
        core_meta = pd.read_csv(REPO / "src/track2_genomics_qtl/alphagenome2_direct/core.csv")
        s81_vids = set(pd.read_csv(REPO / "src/track2_genomics_qtl/alphagenome2_direct/panel.csv").query("panels.str.contains('splice81', na=False)", engine="python")["variant_id"])
        core_ms_vids = set(core_meta.loc[core_meta["consequence"].astype(str).str.contains("missense", na=False), "variant_id"])
        rest_vids = set(feat_rest["variant_id"])
        aberrant_scanned_ms_vids = s81_vids | core_ms_vids | rest_vids
        prev_486["scan_scope"] = prev_486["variant_id"].apply(lambda v: "Extended_aberrant_scan" if v in aberrant_scanned_ms_vids else "Flanking_only_scan")

        s18_lut = {row["variant_id"]: row for _, row in t_s18.iterrows()}
        add_11_rows = []
        for fr in feat_rest.itertuples():
            vid = fr.variant_id
            mr = m_lut.loc[vid]
            hit = s18_lut.get(vid)
            tag = "ClinVar368_Restored" if pd.notna(mr["label_clinvar_1star"]) else "UnresolvedSplice_Restored"
            add_11_rows.append({
                "variant_id": vid, "hgvs_c": fr.hgvs_c, "hgvs_p": fr.hgvs_p,
                "aa_pos": int(mr["aa_pos"]), "exon": int(fr.nearest_exon), "domain": str(mr["fine_domain"]),
                "source_cohort": tag, "clinvar_clinsig": str(mr["clinvar_clinsig"]),
                "clinvar_stars": int(mr["clinvar_stars"]) if pd.notna(mr["clinvar_stars"]) else 0,
                "gnomad_ac": int(mr["gnomad_ac"]) if pd.notna(mr["gnomad_ac"]) else 0,
                "alphamissense": round(float(mr["ext_alphamissense"]), 4) if pd.notna(mr["ext_alphamissense"]) else np.nan,
                "revel": round(float(mr["ext_revel"]), 4) if pd.notna(mr["ext_revel"]) else np.nan,
                "spliceai_max": round(float(mr["spliceai_max_1d"]), 4) if pd.notna(mr["spliceai_max_1d"]) else np.nan,
                "mean_abs_transcript_pct": round(float(fr.mean_abs_transcript_pct), 4),
                "mean_abs_exon_pct": round(float(fr.mean_abs_exon_pct), 4),
                "max_abs_usage_pp": round(float(fr.max_abs_usage_pp), 4),
                "max_abs_site_pp": round(float(fr.max_abs_site_pp), 4),
                "splicing_class": hit["reading_frame"] if hit is not None else "No catalogued aberrant junction",
                "predicted_event": hit["predicted_event"] if hit is not None else "",
                "predicted_protein_effect": hit["predicted_protein_effect"] if hit is not None else "",
                "aberrant_fraction_median_pct": hit["aberrant_fraction_median_pct"] if hit is not None else np.nan,
                "peak_tissue": hit["peak_tissue"] if hit is not None else "",
                "homodimer_3d_context": hit["homodimer_3d_context"] if hit is not None else "",
                "scan_scope": "Extended_aberrant_scan",
            })
        df_497 = pd.concat([prev_486, pd.DataFrame(add_11_rows)], ignore_index=True).sort_values(["aa_pos", "hgvs_c"]).reset_index(drop=True)
        assert len(df_497) == 497, f"Expected 497 unique missense alleles, got {len(df_497)}"
        df_497.to_csv(OUT_DIR / "ag2_497_missense_summary.csv", index=False)

        v407_vids = set(alleles407["variant_id"].unique())
        core_vids = set(core_meta["variant_id"].unique())
        gtex_vids = set(g["variant_id"].unique())
        all_missense_vids = v407_vids | s81_vids | rest_vids
        all_snv_vids = all_missense_vids | core_vids | gtex_vids

        def _pack_metric(d, keys):
            out = {k: d[k] for k in ["n", "P", "B", "groups", "valid_resamples", "ll_group_wins", "ll_wilcoxon_p", "br_group_wins", "br_wilcoxon_p", "newly_concordant_pairs", "newly_discordant_pairs"] if k in d}
            for k in ["MCD", "clipped", "repeats_improved_AUROC", "repeats_improved_Brier", "repeats_improved_LogLoss"]:
                if k in d:
                    out[k] = d[k]
            for m in keys:
                if m in d:
                    out[m] = {"base": d[m][0], "ext": d[m][1], "delta": d[m][2], "ci95_lo": d[m][3], "ci95_hi": d[m][4]}
            return out

        summary = {
            "version": "v9.5.0_HGG_Advances",
            "baseline_max_abs_err": float(base_err),
            "inventory": {
                "n_407_plus_8_clinical_ref_missense": len(v407_vids | {r.variant_id for r in feat_rest.itertuples() if pd.notna(m_lut.loc[r.variant_id, "label_clinvar_1star"])}),
                "n_splice81_plus_3_unresolved_missense": len(s81_vids | {r.variant_id for r in feat_rest.itertuples() if pd.isna(m_lut.loc[r.variant_id, "label_clinvar_1star"])}),
                "n_restored_live_scored": 11,
                "n_distinct_missense_evaluated": len(all_missense_vids),
                "n_coding_missense_aberrant_junction_scanned": len(aberrant_scanned_ms_vids),
                "n_coding_missense_canonical_flanking_only": len(all_missense_vids - aberrant_scanned_ms_vids),
                "n_gtex_matched_pairs": int(len(g)),
                "n_gtex_matched_snvs": len(gtex_vids),
                "n_distinct_snvs_total": len(all_snv_vids),
                "n_catalogued_s18_rows": int(len(t_s18)),
                "n_restored_aberrant_hits": len(restored_aberrant_hits),
            },
            "restored_11_junction_audit": restored_junction_audit,
            "clinvar368_stage52": {
                "primary_all3": _pack_metric(c_all, ["AUROC", "AP", "LogLoss", "Brier"]),
                "ablation_rna_only": _pack_metric(c_rna, ["AUROC", "LogLoss"]),
                "ablation_usage_only": _pack_metric(c_use, ["AUROC", "LogLoss"]),
                "stage0_all3": _pack_metric(c_stage0, ["AUROC", "LogLoss"]),
                "subset_ac0": _pack_metric(c_ac0, ["AUROC", "LogLoss"]),
                "subset_2star": _pack_metric(c_2s, ["AUROC", "LogLoss"]),
                "refit_no_met466val": _pack_metric(c_refit_367, ["AUROC", "LogLoss"]),
                "refit_no_6pilot": _pack_metric(c_refit_362, ["AUROC", "LogLoss"]),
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
        }
        (OUT_DIR / "v9_2_alphagenome2_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
