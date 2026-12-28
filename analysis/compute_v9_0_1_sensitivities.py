#!/usr/bin/env python3
"""Independently compute and verify targeted sensitivity numbers for DYNC1H1 Human Genomics (v9.4.21) from archived primary data."""
from __future__ import annotations

import argparse
import io
import json
import math
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import beta as beta_dist, chi2 as chi2_dist, norm as norm_dist
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] if len(HERE.parents) >= 2 else HERE.parent
DEFAULT_ARCHIVE_DIR = HERE.parent if (HERE.parent / "03_Frozen_Data_and_Extracts").is_dir() else None
_arch_cands = sorted((ROOT / "pre-final").glob("DYNC1H1_HumanGenomics_v9_*_Complete_Review_Archive_2026.zip"))
DEFAULT_ARCHIVE = (
    _arch_cands[-1]
    if _arch_cands
    else (ROOT / "pre-final" / "DYNC1H1_HumanGenomics_v9_4_21_Complete_Review_Archive_2026.zip")
)
DEFAULT_V9_ALL = (
    (DEFAULT_ARCHIVE_DIR / "03_Integrative_Model_Outputs_v9" / "all_missense_4386_v9.csv.gz")
    if DEFAULT_ARCHIVE_DIR is not None
    else (HERE / "results" / "all_missense_4386_v9.csv.gz")
)
DEFAULT_OUT_JSON = (
    (HERE / "reproduced_v9_results" / "v9_0_1_sensitivities.json")
    if DEFAULT_ARCHIVE_DIR is not None
    else (HERE / "results" / "v9_0_1_sensitivities.json")
)


def katz_lr_90ci(p_in: int, p_tot: int, b_in: int, b_tot: int) -> dict:
    """Two-sided 90% Katz CI for LR = (p_in/p_tot)/(b_in/b_tot) with 0.5 Haldane correction if any cell is 0."""
    z = 1.6448536269514722
    adj = (p_in == 0) or (b_in == 0) or (p_in == p_tot) or (b_in == b_tot)
    if adj:
        p1, pt = p_in + 0.5, p_tot + 1.0
        b1, bt = b_in + 0.5, b_tot + 1.0
    else:
        p1, pt = float(p_in), float(p_tot)
        b1, bt = float(b_in), float(b_tot)
    rate_p = p1 / pt
    rate_b = b1 / bt
    lr = rate_p / rate_b
    se = math.sqrt((1.0 - rate_p) / p1 + (1.0 - rate_b) / b1)
    lo = math.exp(math.log(lr) - z * se)
    hi = math.exp(math.log(lr) + z * se)
    return {
        "p_in": int(p_in),
        "p_tot": int(p_tot),
        "b_in": int(b_in),
        "b_tot": int(b_tot),
        "lr": round(lr, 6),
        "ci90_lo": round(lo, 6),
        "ci90_hi": round(hi, 6),
        "haldane_applied": bool(adj),
    }


def _koopman_chi2(x1: int, n1: int, x2: int, n2: int, phi: float) -> float:
    """Koopman (1984) score chi-square statistic for H0: p1 / p2 = phi."""
    if phi <= 0:
        return float("inf")
    a = phi * (n1 + n2)
    b = -(phi * (n1 + x2) + x1 + n2)
    c = x1 + x2
    disc = max(0.0, b * b - 4.0 * a * c)
    p2_hat = (-b - math.sqrt(disc)) / (2.0 * a)
    p2_hat = min(max(p2_hat, 1e-15), min(1.0 - 1e-15, (1.0 - 1e-15) / phi))
    p1_hat = min(max(phi * p2_hat, 1e-15), 1.0 - 1e-15)
    v = (1.0 - p1_hat) / (n1 * p1_hat) + (1.0 - p2_hat) / (n2 * p2_hat)
    if v <= 0:
        return float("inf")
    return ((x1 - n1 * p1_hat) ** 2) / (n1 * p1_hat * (1.0 - p1_hat)) + ((x2 - n2 * p2_hat) ** 2) / (n2 * p2_hat * (1.0 - p2_hat))


def koopman_lr_ci(p_in: int, p_tot: int, b_in: int, b_tot: int, alpha: float = 0.10) -> dict:
    """Exact boundary-valid Koopman (1984) asymptotic score CI for LR = (p_in/p_tot)/(b_in/b_tot)."""
    x1, n1, x2, n2 = int(p_in), int(p_tot), int(b_in), int(b_tot)
    z2 = float(chi2_dist.ppf(1.0 - alpha, df=1))
    # Point estimate (unadjusted)
    if x1 == 0 and x2 == 0:
        return {"koopman_ci90_lo": 0.0, "koopman_ci90_hi": None}
    f = lambda phi: _koopman_chi2(x1, n1, x2, n2, phi) - z2
    if x1 == 0:
        lo = 0.0
    else:
        phi_hat = (x1 / n1) / (x2 / n2) if x2 > 0 else (x1 / n1) / (0.25 / n2)
        lo_grid = 1e-9
        hi_grid = phi_hat
        if f(hi_grid) > 0:
            # Find minimum of _koopman_chi2 around phi_hat
            hi_grid = max(1e-6, (x1 / n1) / max(1e-6, x2 / n2 if x2 > 0 else 1e-6))
            while f(hi_grid) > 0 and hi_grid < 1e6:
                hi_grid *= 2.0
        lo = float(brentq(f, lo_grid, hi_grid, xtol=1e-9, maxiter=200)) if f(lo_grid) > 0 and f(hi_grid) <= 0 else 0.0
    if x2 == 0:
        hi = float("inf")
    else:
        phi_hat = (x1 / n1) / (x2 / n2) if x1 > 0 else 1e-7
        lo_grid = max(phi_hat, 1e-9)
        if f(lo_grid) > 0:
            lo_grid = 1e-9
        hi_grid = max(lo_grid * 2.0, 1.0)
        while f(hi_grid) <= 0 and hi_grid < 1e7:
            hi_grid *= 2.0
        hi = float(brentq(f, lo_grid, hi_grid, xtol=1e-9, maxiter=200)) if f(lo_grid) <= 0 and f(hi_grid) > 0 else float("inf")
    return {
        "koopman_ci90_lo": round(lo, 6),
        "koopman_ci90_hi": round(hi, 6) if math.isfinite(hi) else None,
    }


def profile_lrt_lr_ci(p_in: int, p_tot: int, b_in: int, b_tot: int, alpha: float = 0.10) -> dict:
    """Profile likelihood-ratio (Wilks chi2_1) CI for LR = (p_in/p_tot)/(b_in/b_tot)."""
    x1, n1, x2, n2 = int(p_in), int(p_tot), int(b_in), int(b_tot)
    z2 = float(chi2_dist.ppf(1.0 - alpha, df=1))

    def _ll(p1: float, p2: float) -> float:
        val = 0.0
        if x1 > 0:
            val += x1 * math.log(max(p1, 1e-300))
        if n1 - x1 > 0:
            val += (n1 - x1) * math.log(max(1.0 - p1, 1e-300))
        if x2 > 0:
            val += x2 * math.log(max(p2, 1e-300))
        if n2 - x2 > 0:
            val += (n2 - x2) * math.log(max(1.0 - p2, 1e-300))
        return val

    ll_max = _ll(x1 / n1, x2 / n2)

    def _lrt(phi: float) -> float:
        # Constrained MLE p2 under p1 = phi * p2 (exact Koopman/Miettinen-Nurminen quadratic)
        a = phi * (n1 + n2)
        b = -(phi * (n1 + x2) + x1 + n2)
        c = x1 + x2
        disc = max(0.0, b * b - 4.0 * a * c)
        p2 = (-b - math.sqrt(disc)) / (2.0 * a)
        p2 = min(max(p2, 0.0), min(1.0, 1.0 / phi))
        p1 = min(max(phi * p2, 0.0), 1.0)
        return max(0.0, 2.0 * (ll_max - _ll(p1, p2)))

    f = lambda phi: _lrt(phi) - z2
    if x1 == 0:
        lo = 0.0
    else:
        hi_g = (x1 / n1) / (x2 / n2) if x2 > 0 else 1e4
        while f(hi_g) > 0 and hi_g < 1e7:
            hi_g *= 2.0
        lo = float(brentq(f, 1e-9, hi_g, xtol=1e-9, maxiter=200)) if f(1e-9) > 0 and f(hi_g) <= 0 else 0.0
    if x2 == 0:
        hi = float("inf")
    else:
        lo_g = max((x1 / n1) / (x2 / n2) if x1 > 0 else 1e-9, 1e-9)
        hi_g = max(lo_g * 2.0, 1.0)
        while f(hi_g) <= 0 and hi_g < 1e7:
            hi_g *= 2.0
        hi = float(brentq(f, lo_g, hi_g, xtol=1e-9, maxiter=200)) if f(lo_g) <= 0 and f(hi_g) > 0 else float("inf")
    return {
        "lrt_ci90_lo": round(lo, 6),
        "lrt_ci90_hi": round(hi, 6) if math.isfinite(hi) else None,
    }


def bonferroni_cp_lr_lo(p_in: int, p_tot: int, b_in: int, b_tot: int, alpha_one_sided: float = 0.05) -> float:
    """Exact conservative Bonferroni Clopper-Pearson one-sided lower bound on p1/p2."""
    p1_lo = 0.0 if p_in == 0 else float(beta_dist.ppf(alpha_one_sided / 2.0, p_in, p_tot - p_in + 1))
    p2_hi = 1.0 if b_in == b_tot else float(beta_dist.ppf(1.0 - alpha_one_sided / 2.0, b_in + 1, b_tot - b_in))
    return round(p1_lo / p2_hi, 6) if p2_hi > 0 else float("inf")


def cluster_boot_lr_upper90(df_sub: pd.DataFrame, in_mask: np.ndarray, n_boot: int = 1_000_000, seed: int = 20261218) -> dict:
    """Vectorized 1,000,000-replicate cluster bootstrap matching primary study rules (conditional & Haldane)."""
    y = df_sub["y"].to_numpy(dtype=int)
    in_b = in_mask.astype(int)
    comps = df_sub["spatial_component_id"].to_numpy()
    uniq_comps = np.unique(comps)
    K = len(uniq_comps)
    p_tot_c = np.zeros(K, dtype=np.int32)
    b_tot_c = np.zeros(K, dtype=np.int32)
    p_in_c = np.zeros(K, dtype=np.int32)
    b_in_c = np.zeros(K, dtype=np.int32)
    for idx, cid in enumerate(uniq_comps):
        m = comps == cid
        p_tot_c[idx] = int((y[m] == 1).sum())
        b_tot_c[idx] = int((y[m] == 0).sum())
        p_in_c[idx] = int(((y[m] == 1) & (in_b[m] == 1)).sum())
        b_in_c[idx] = int(((y[m] == 0) & (in_b[m] == 1)).sum())

    rng = np.random.default_rng(seed)
    chunk = 100_000
    lr_cond = []
    lr_hald = []
    n_empty_b = 0
    for start in range(0, n_boot, chunk):
        sz = min(chunk, n_boot - start)
        draws = rng.multinomial(K, np.full(K, 1.0 / K), size=sz)
        pt = draws @ p_tot_c
        bt = draws @ b_tot_c
        pi = draws @ p_in_c
        bi = draws @ b_in_c

        valid = (pt > 0) & (bt > 0) & (bi > 0)
        n_empty_b += int((bi == 0).sum())
        lr_c = (pi[valid] / pt[valid]) / (bi[valid] / bt[valid])
        lr_cond.append(lr_c)

        valid_h = (pt > 0) & (bt > 0)
        pih = pi[valid_h].astype(float)
        pth = pt[valid_h].astype(float)
        bih = bi[valid_h].astype(float)
        bth = bt[valid_h].astype(float)
        zero_cell = (pih == 0) | (bih == 0)
        pih = np.where(zero_cell, pih + 0.5, pih)
        pth = np.where(zero_cell, pth + 1.0, pth)
        bih = np.where(zero_cell, bih + 0.5, bih)
        bth = np.where(zero_cell, bth + 1.0, bth)
        lr_hald.append((pih / pth) / (bih / bth))

    all_c = np.concatenate(lr_cond)
    all_h = np.concatenate(lr_hald)
    return {
        "n_boot": n_boot,
        "n_components": int(K),
        "n_empty_b_draws": int(n_empty_b),
        "cond_valid": int(len(all_c)),
        "cond_q95_upper90": round(float(np.quantile(all_c, 0.95)), 6),
        "haldane_q95_upper90": round(float(np.quantile(all_h, 0.95)), 6),
    }


def assign_5tier(val: float, bp4_mod: float, bp4_sup: float, pp3_sup: float, pp3_mod: float) -> str:
    if val <= bp4_mod:
        return "BP4_Mod+"
    if val <= bp4_sup:
        return "BP4_Sup"
    if val >= pp3_mod:
        return "PP3_Mod+"
    if val >= pp3_sup:
        return "PP3_Sup"
    return "None"


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute DYNC1H1 v9.4.21 sensitivity checks directly from a review archive.")
    ap.add_argument("--archive-dir", type=Path, default=DEFAULT_ARCHIVE_DIR, help="Unpacked Complete Review Archive directory (auto-detected when run from 04_Reproducible_Code_CC_BY_NC_4_0/).")
    ap.add_argument("--archive-zip", type=Path, default=None, help="Path to Complete Review Archive ZIP (overrides --archive-dir).")
    ap.add_argument("--all-missense", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = ap.parse_args()

    archive_dir = args.archive_dir
    archive_zip = args.archive_zip
    if archive_zip is not None:
        archive_dir = None
    elif archive_dir is None:
        archive_zip = DEFAULT_ARCHIVE

    if archive_dir is not None:
        def _find_in_dir(suffix: str) -> Path:
            hits = sorted(p for p in archive_dir.rglob("*") if p.is_file() and p.as_posix().endswith(suffix))
            assert len(hits) >= 1, f"Expected match for {suffix} under {archive_dir}"
            return hits[0]

        s2 = pd.read_csv(_find_in_dir("Table_S2_MultiMethod_Calibration_Matrix.csv"))
        master = pd.read_csv(_find_in_dir("Table_Full_Frozen_Master_Evaluation_v3.csv.gz"), compression="gzip", low_memory=False)
        cv_prov = json.loads(_find_in_dir("clinvar_v5_provenance_360.json").read_text(encoding="utf-8"))
        if args.all_missense is not None:
            all4386 = pd.read_csv(args.all_missense)
        else:
            all4386 = pd.read_csv(_find_in_dir("all_missense_4386_v9.csv.gz"), compression="gzip")
    else:
        with zipfile.ZipFile(archive_zip) as zf:
            names = zf.namelist()
            def read_csv_in_zip(suffix: str) -> pd.DataFrame:
                matches = [n for n in names if n.endswith(suffix)]
                assert len(matches) >= 1, f"Expected match for {suffix}, got {matches}"
                return pd.read_csv(io.BytesIO(zf.read(matches[0])))

            s2 = read_csv_in_zip("Table_S2_MultiMethod_Calibration_Matrix.csv")
            master = pd.read_csv(
                io.BytesIO(zf.read([n for n in names if n.endswith("Table_Full_Frozen_Master_Evaluation_v3.csv.gz")][0])),
                compression="gzip",
                low_memory=False,
            )
            cv_prov = json.loads(zf.read([n for n in names if n.endswith("clinvar_v5_provenance_360.json")][0]))
            if args.all_missense is not None:
                all4386 = pd.read_csv(args.all_missense)
            else:
                all_matches = [n for n in names if n.endswith("all_missense_4386_v9.csv.gz")]
                all4386 = pd.read_csv(io.BytesIO(zf.read(all_matches[0])), compression="gzip") if all_matches else pd.read_csv(DEFAULT_V9_ALL)
    # Link ClinVar variation IDs from master to all4386
    m_cols = [c for c in master.columns if "clinvar" in c.lower() or "variation" in c.lower() or c == "eval_id"]
    print("Master clinvar cols:", m_cols[:20])
    vid_col = "clinvar_uid"
    m4386 = all4386.merge(master[["eval_id", vid_col]], on="eval_id", how="left")
    m360 = m4386[m4386["label_clinvar_1star"].notna()].copy()
    assert len(m360) == 360, f"Expected 360 controls, got {len(m360)}"
    m360["y"] = m360["label_clinvar_1star"].astype(int)
    m360["vid_str"] = m360[vid_col].map(lambda x: str(int(float(x))) if pd.notna(x) else "")

    m360["cites_insilico"] = m360["vid_str"].map(lambda k: bool(cv_prov[k]["cites_insilico"]))
    m360["cites_func_or_seg"] = m360["vid_str"].map(lambda k: bool(cv_prov[k]["cites_functional_or_seg"]))
    m360["cites_denovo"] = m360["vid_str"].map(lambda k: bool(cv_prov[k]["cites_denovo"]))
    m360["earliest_scv_created"] = m360["vid_str"].map(lambda k: str(cv_prov[k]["earliest_scv_created"]))

    out: dict = {}

    # 1. Sentinel controls & n=225 sensitivity
    sub225 = m360[~m360["cites_insilico"]].copy()
    assert len(sub225) == 225, f"Expected 225, got {len(sub225)}"
    sub225_no_m = sub225[sub225["hgvs_p"] != "p.Met466Val"]
    sub225_no_mh = sub225[~sub225["hgvs_p"].isin(["p.Met466Val", "p.His306Arg"])]

    def auc_dict(df_x: pd.DataFrame) -> dict:
        return {
            "n_p": int((df_x["y"] == 1).sum()),
            "n_b": int((df_x["y"] == 0).sum()),
            "am_auroc": round(float(roc_auc_score(df_x["y"], df_x["ext_alphamissense"])), 4),
            "revel_auroc": round(float(roc_auc_score(df_x["y"], df_x["ext_revel"])), 4),
            "stage1c_auroc": round(float(roc_auc_score(df_x["y"], df_x["stage1c_oof_stacker"])), 4),
        }

    out["n225_sensitivity"] = {
        "full_225": auc_dict(sub225),
        "minus_Met466Val": auc_dict(sub225_no_m),
        "minus_Met466Val_and_His306Arg": auc_dict(sub225_no_mh),
    }

    # Sentinels
    out["sentinels"] = {}
    for p_name in ["p.Met466Val", "p.His306Arg", "p.Asp4314Gly"]:
        r = m360[m360["hgvs_p"] == p_name].iloc[0]
        out["sentinels"][p_name] = {
            "eval_id": str(r["eval_id"]),
            "variation_id": str(r["vid_str"]),
            "hgvs_c": str(r["hgvs_c"]),
            "am": float(r["ext_alphamissense"]),
            "revel": float(r["ext_revel"]),
            "spliceai_max_1d": float(r["spliceai_max_1d"]),
            "stage1c_oof": round(float(r["stage1c_oof_stacker"]), 4),
            "gnomad_ac": int(r["gnomad_ac"]),
            "spatial_component_id": str(r["spatial_component_id"]),
            "cites_insilico": bool(r["cites_insilico"]),
            "cites_denovo": bool(r["cites_denovo"]),
            "earliest_scv_created": str(r["earliest_scv_created"]),
        }

    # Earliest SCV <= 2025-01-31
    out["clinvar_jan2025_overlap_upper_bound"] = {
        "n_le_2025_01_31": int((m360["earliest_scv_created"] <= "2025-01-31").sum()),
        "n_total": int(len(m360)),
    }

    # AC=0 controls with SpliceAI >= 0.20
    ac0 = m360[m360["gnomad_ac"] == 0].copy()
    assert len(ac0) == 157 and int((ac0["y"] == 1).sum()) == 136 and int((ac0["y"] == 0).sum()) == 21
    ac0_sp = ac0[ac0["spliceai_max_1d"] >= 0.20]
    out["ac0_controls_spliceai_ge_020"] = [
        {"hgvs_p": str(r["hgvs_p"]), "y": int(r["y"]), "spliceai": float(r["spliceai_max_1d"]), "am": float(r["ext_alphamissense"]), "stage1c": round(float(r["stage1c_oof_stacker"]), 4)}
        for _, r in ac0_sp.iterrows()
    ]
    # Also all 360 controls with SpliceAI >= 0.20
    all360_sp = m360[m360["spliceai_max_1d"] >= 0.20]
    out["all360_controls_spliceai_ge_020"] = [
        {"hgvs_p": str(r["hgvs_p"]), "y": int(r["y"]), "ac": int(r["gnomad_ac"]), "spliceai": float(r["spliceai_max_1d"]), "am": float(r["ext_alphamissense"])}
        for _, r in all360_sp.iterrows()
    ]

    # 2. Leave-one-benign-control and leave-one-benign-component-out Katz upper bounds at AC=0
    intervals = {
        "le_0p099": lambda s: s <= 0.099,
        "le_0p169": lambda s: s <= 0.169,
        "0p099_to_0p169": lambda s: (s > 0.099) & (s <= 0.169),
        "exact_lower_0p169_to_0p3861": lambda s: (s > 0.169) & (s <= 0.3861),
        "predictmd_0p169_to_0p4928": lambda s: (s > 0.169) & (s <= 0.4928),
    }
    lobo_results = {}
    for name, fn in intervals.items():
        mask = fn(ac0["ext_alphamissense"])
        p_in = int(((ac0["y"] == 1) & mask).sum())
        b_in = int(((ac0["y"] == 0) & mask).sum())
        full_k = katz_lr_90ci(p_in, 136, b_in, 21)
        full_k.update(koopman_lr_ci(p_in, 136, b_in, 21))
        full_k.update(profile_lrt_lr_ci(p_in, 136, b_in, 21))
        one_b_k = katz_lr_90ci(p_in, 136, max(b_in - 1, 0), 20)
        one_b_k.update(koopman_lr_ci(p_in, 136, max(b_in - 1, 0), 20))
        one_b_k.update(profile_lrt_lr_ci(p_in, 136, max(b_in - 1, 0), 20))
        b_comps = sorted(ac0.loc[(ac0["y"] == 0) & mask, "spatial_component_id"].unique().tolist())
        comp_drops = []
        for bc in b_comps:
            sub = ac0[ac0["spatial_component_id"] != bc]
            m_sub = fn(sub["ext_alphamissense"])
            pi_s = int(((sub["y"] == 1) & m_sub).sum())
            pt_s = int((sub["y"] == 1).sum())
            bi_s = int(((sub["y"] == 0) & m_sub).sum())
            bt_s = int((sub["y"] == 0).sum())
            kd = katz_lr_90ci(pi_s, pt_s, bi_s, bt_s)
            kd.update(koopman_lr_ci(pi_s, pt_s, bi_s, bt_s))
            kd.update(profile_lrt_lr_ci(pi_s, pt_s, bi_s, bt_s))
            kd["dropped_component"] = str(bc)
            comp_drops.append(kd)
        hi_vals = [x["ci90_hi"] for x in comp_drops]
        kp_hi_vals = [x["koopman_ci90_hi"] for x in comp_drops if x["koopman_ci90_hi"] is not None]
        lobo_results[name] = {
            "full": full_k,
            "drop_one_benign_allele": one_b_k,
            "benign_components_in_band": len(b_comps),
            "drop_one_benign_component_hi_min": round(min(hi_vals), 4) if hi_vals else None,
            "drop_one_benign_component_hi_max": round(max(hi_vals), 4) if hi_vals else None,
            "drop_one_benign_component_koopman_hi_min": round(min(kp_hi_vals), 4) if kp_hi_vals else None,
            "drop_one_benign_component_koopman_hi_max": round(max(kp_hi_vals), 4) if kp_hi_vals else None,
        }
    out["ac0_bp4_lobo"] = lobo_results

    # 2b. Zero-cell bound comparison for AC=0 PP3 Moderate (n_P=136, n_B=21):
    #     Perfect oracle (136/136 TP, 0/21 FP) vs observed AlphaMissense >= 0.906 (116/136 TP, 2/21 FP)
    oracle_ac0 = katz_lr_90ci(136, 136, 0, 21)
    oracle_ac0.update(koopman_lr_ci(136, 136, 0, 21))
    oracle_ac0.update(profile_lrt_lr_ci(136, 136, 0, 21))
    oracle_ac0["koopman_ci95_lo"] = koopman_lr_ci(136, 136, 0, 21, alpha=0.05)["koopman_ci90_lo"]
    oracle_ac0["bonferroni_cp_one_sided_95_lo"] = bonferroni_cp_lr_lo(136, 136, 0, 21, alpha_one_sided=0.05)
    oracle_ac0["fixed_sens_cp_one_sided_95_lo"] = round(1.0 / (1.0 - 0.05 ** (1.0 / 21.0)), 6)
    oracle_ac0["pp3_moderate_lr_target"] = 5.790
    oracle_ac0["haldane_katz_exceeds_pp3_moderate"] = bool(oracle_ac0["ci90_lo"] >= 5.790)
    oracle_ac0["koopman_exceeds_pp3_moderate"] = bool(oracle_ac0["koopman_ci90_lo"] >= 5.790)
    out["ac0_perfect_oracle_pp3_ceiling"] = oracle_ac0

    am_ac0_ge906_p = int(((ac0["y"] == 1) & (ac0["ext_alphamissense"] >= 0.906)).sum())
    am_ac0_ge906_b = int(((ac0["y"] == 0) & (ac0["ext_alphamissense"] >= 0.906)).sum())
    obs_pp3_mod = katz_lr_90ci(am_ac0_ge906_p, 136, am_ac0_ge906_b, 21)
    obs_pp3_mod.update(koopman_lr_ci(am_ac0_ge906_p, 136, am_ac0_ge906_b, 21))
    obs_pp3_mod.update(profile_lrt_lr_ci(am_ac0_ge906_p, 136, am_ac0_ge906_b, 21))
    obs_pp3_mod["hypothetical_zero_fp_116_vs_0_koopman_lo"] = koopman_lr_ci(am_ac0_ge906_p, 136, 0, 21)["koopman_ci90_lo"]
    out["ac0_observed_am_pp3_mod_bounds"] = obs_pp3_mod

    # 3. AC=0 PredictMD (0.169, 0.4928] minus p.Met466Val and minus p.Met466Val + p.Asp4314Gly (Katz + Koopman + LRT + 1M cluster boot)
    pmd_sens = {}
    for label, excl in [
        ("full_ac0", []),
        ("minus_Met466Val", ["p.Met466Val"]),
        ("minus_Met466Val_Asp4314Gly", ["p.Met466Val", "p.Asp4314Gly"]),
    ]:
        sub = ac0[~ac0["hgvs_p"].isin(excl)].copy()
        m_sub = ((sub["ext_alphamissense"] > 0.169) & (sub["ext_alphamissense"] <= 0.4928)).to_numpy()
        p_in = int(((sub["y"] == 1) & m_sub).sum())
        p_tot = int((sub["y"] == 1).sum())
        b_in = int(((sub["y"] == 0) & m_sub).sum())
        b_tot = int((sub["y"] == 0).sum())
        kd_p = katz_lr_90ci(p_in, p_tot, b_in, b_tot)
        kd_p.update(koopman_lr_ci(p_in, p_tot, b_in, b_tot))
        kd_p.update(profile_lrt_lr_ci(p_in, p_tot, b_in, b_tot))
        pmd_sens[label] = {
            "katz": kd_p,
            "boot_1m": cluster_boot_lr_upper90(sub, m_sub, n_boot=1_000_000, seed=20261218),
        }
    out["ac0_predictmd_bp4_sensitivity"] = pmd_sens

    # 4. VUS (n=2,085) 5-tier transition matrix + SpliceAI >= 0.20 (n=58) sensitivity
    # Identify the exact 2,085 VUS/Conflicting set from clinical_tier_v2 / clinvar_clinsig
    print("clinvar_clinsig counts on unlabeled:", m4386[m4386["label_clinvar_1star"].isna()]["clinvar_clinsig"].value_counts().head(10).to_dict())
    print("clinical_tier_v2 counts:", m4386["clinical_tier_v2"].value_counts().to_dict())
    vus_mask = m4386["clinvar_clinsig"].astype(str).str.contains("Uncertain|Conflicting", case=False, na=False)
    vus_sc = m4386[vus_mask & m4386["ext_alphamissense"].notna() & m4386["ext_revel"].notna()].copy()
    print("vus_sc len:", len(vus_sc))
    assert len(vus_sc) == 2085, f"Expected 2085 scored VUS/Conflicting, got {len(vus_sc)}"

    def get_thr(pred: str, method_pat: str) -> dict:
        sub = s2[(s2["predictor"] == pred) & (s2["method"].str.contains(method_pat, case=False, na=False))]
        assert len(sub) >= 1, f"No match {pred} / {method_pat}"
        r = sub.iloc[0]
        return {
            "bp4_mod": float(r["bp4_mod"]),
            "bp4_sup": float(r["bp4_sup"]),
            "pp3_sup": float(r["pp3_sup"]),
            "pp3_mod": float(r["pp3_mod"]),
        }

    print("Table S2 columns:", list(s2.columns))
    am_ex = get_thr("AlphaMissense", "acmgscaler.*Exact|Exact")
    am_pm = get_thr("AlphaMissense", "PredictMD")
    rv_ex = get_thr("REVEL", "acmgscaler.*Exact|Exact")
    rv_pm = get_thr("REVEL", "PredictMD")

    tier_rank = {"BP4_Mod+": 0, "BP4_Sup": 1, "None": 2, "PP3_Sup": 3, "PP3_Mod+": 4}

    def analyze_vus_set(df_v: pd.DataFrame) -> dict:
        res = {"n": int(len(df_v))}
        for pred, col, tex, tpm in [
            ("AlphaMissense", "ext_alphamissense", am_ex, am_pm),
            ("REVEL", "ext_revel", rv_ex, rv_pm),
        ]:
            t_ex = df_v[col].map(lambda x: assign_5tier(x, **tex))
            t_pm = df_v[col].map(lambda x: assign_5tier(x, **tpm))
            diff_step = (t_ex.map(tier_rank) - t_pm.map(tier_rank)).abs()
            transitions = pd.crosstab(t_ex, t_pm)
            trans_dict = {}
            for r_k in transitions.index:
                for c_k in transitions.columns:
                    v_cnt = int(transitions.loc[r_k, c_k])
                    if v_cnt > 0 and r_k != c_k:
                        trans_dict[f"{r_k} -> {c_k}"] = v_cnt
            res[pred] = {
                "pp3_mod_exact": int((t_ex == "PP3_Mod+").sum()),
                "pp3_mod_predictmd": int((t_pm == "PP3_Mod+").sum()),
                "pp3_mod_diff": int(((t_ex == "PP3_Mod+") != (t_pm == "PP3_Mod+")).sum()),
                "five_tier_total_diff": int((t_ex != t_pm).sum()),
                "max_tier_step": int(diff_step.max()),
                "count_step_gt_1": int((diff_step > 1).sum()),
                "transitions": trans_dict,
                "none_to_pp3sup_alleles": df_v.loc[(t_ex == "None") & (t_pm == "PP3_Sup"), "hgvs_p"].tolist(),
            }
        return res

    vus_splice = vus_sc[vus_sc["spliceai_max_1d"] >= 0.20]
    vus_nosplice = vus_sc[vus_sc["spliceai_max_1d"] < 0.20]
    out["vus_5tier_and_spliceai_sensitivity"] = {
        "n_vus_spliceai_ge_020": int(len(vus_splice)),
        "all_2085": analyze_vus_set(vus_sc),
        "excluding_58_spliceai": analyze_vus_set(vus_nosplice),
        "ac0_vus_in_exact_lower_0p169_to_0p3861": int(((vus_sc["gnomad_ac"] == 0) & (vus_sc["ext_alphamissense"] > 0.169) & (vus_sc["ext_alphamissense"] <= 0.3861)).sum()),
    }

    # 5. Table_S2 rows with W=40 or W=30 having W=50 / 86-component boilerplate in calibration_notes
    bad_s2 = s2[
        (s2["method"].str.contains("W=40|W=30", na=False))
        & (s2["calibration_notes"].str.contains("W=50|86-component", na=False))
    ]
    out["table_s2_note_mismatches"] = {
        "count": int(len(bad_s2)),
        "rows": bad_s2[["predictor", "method", "n_p", "n_b", "calibration_notes"]].to_dict(orient="records"),
    }

    # 6. Seven-calibrator 5-tier span (220 AM, 1 REVEL two-tier) & double-exclusion 86-cluster/W=50 Katz bounds
    methods_7 = [
        "PredictMD Platt (Chen 2026)", "PredictMD MixSkewNorm (Chen 2026)",
        "Matched_Platt_86Cluster_0p0441", "Matched_LogitSkewNorm_86Cluster_0p0441",
        "acmgscaler_Exact_0p0441", "acmgscaler_CompBoot5pct_0p0441",
        "acmgscaler_Logit_CompBoot5pct_0p0441", "Pejaver_W50_CompBoot5pct_0p0441",
    ]
    sev_cal = {}
    for pred, col in [("AlphaMissense", "ext_alphamissense"), ("REVEL", "ext_revel")]:
        sub_s2 = s2[(s2["predictor"] == pred) & (s2["regime"].isin(["Full_n360", "PredictMD_Live_DYNC1H1_GeneSpecific"])) & (s2["method"].isin(methods_7))]
        tdf = pd.DataFrame({
            r["method"]: vus_sc[col].map(lambda x: tier_rank[assign_5tier(x, float(r["bp4_mod"]), float(r["bp4_sup"]), float(r["pp3_sup"]), float(r["pp3_mod"]))])
            for _, r in sub_s2.iterrows()
        })
        span = tdf.max(axis=1) - tdf.min(axis=1)
        mod_disc = vus_sc[(tdf == 4).any(axis=1) & ~(tdf == 4).all(axis=1)]
        sev_cal[pred] = {
            "span_counts": {str(int(k)): int(v) for k, v in span.value_counts().sort_index().items()},
            "pp3_mod_disagreed_total": int(len(mod_disc)),
            "pp3_mod_disagreed_by_clinsig": {str(k): int(v) for k, v in mod_disc["clinvar_clinsig"].value_counts().items()},
        }
    out["seven_calibrator_5tier_span"] = sev_cal

    # 6b. Explicit 8-regime (7 gene-level + genome-wide) PP3 Moderate discordance verification (fixes Results M3)
    eight_reg = {}
    gw_cuts = {"AlphaMissense": 0.9060, "REVEL": 0.7730}
    for pred, col in [("AlphaMissense", "ext_alphamissense"), ("REVEL", "ext_revel")]:
        sub_s2 = s2[(s2["predictor"] == pred) & (s2["regime"].isin(["Full_n360", "PredictMD_Live_DYNC1H1_GeneSpecific"])) & (s2["method"].isin(methods_7))]
        cuts_7 = [float(r["pp3_mod"]) for _, r in sub_s2.iterrows()]
        cuts_8 = cuts_7 + [gw_cuts[pred]]
        flags_7 = pd.DataFrame({f"m{i}": vus_sc[col] >= c for i, c in enumerate(cuts_7)})
        flags_8 = pd.DataFrame({f"m{i}": vus_sc[col] >= c for i, c in enumerate(cuts_8)})
        eight_reg[pred] = {
            "seven_gene_level_disagreed": int((flags_7.any(axis=1) & ~flags_7.all(axis=1)).sum()),
            "eight_regimes_incl_gw_disagreed": int((flags_8.any(axis=1) & ~flags_8.all(axis=1)).sum()),
            "eight_regimes_incl_gw_pct": round(100.0 * float((flags_8.any(axis=1) & ~flags_8.all(axis=1)).mean()), 1),
        }
    assert eight_reg["AlphaMissense"]["seven_gene_level_disagreed"] == 301
    assert eight_reg["REVEL"]["seven_gene_level_disagreed"] == 204
    assert eight_reg["AlphaMissense"]["eight_regimes_incl_gw_disagreed"] == 301
    assert eight_reg["REVEL"]["eight_regimes_incl_gw_disagreed"] == 480
    out["seven_vs_eight_regime_pp3_mod_discordance"] = eight_reg

    dbl_cl_w50 = {}
    for label, excl in [("minus_Asp4314Gly", ["p.Asp4314Gly"]), ("minus_Asp4314Gly_and_Met466Val", ["p.Asp4314Gly", "p.Met466Val"])]:
        sub = ac0[~ac0["hgvs_p"].isin(excl)]
        pt, bt = int((sub["y"] == 1).sum()), int((sub["y"] == 0).sum())
        dbl_cl_w50[label] = {}
        for bname, hi_thr in [("cluster86", 0.4251), ("w50", 0.3550)]:
            m_b = (sub["ext_alphamissense"] > 0.169) & (sub["ext_alphamissense"] <= hi_thr)
            pi_b, bi_b = int(((sub["y"] == 1) & m_b).sum()), int(((sub["y"] == 0) & m_b).sum())
            kd_b = katz_lr_90ci(pi_b, pt, bi_b, bt)
            kd_b.update(koopman_lr_ci(pi_b, pt, bi_b, bt))
            kd_b.update(profile_lrt_lr_ci(pi_b, pt, bi_b, bt))
            dbl_cl_w50[label][bname] = kd_b
    out["ac0_cluster86_w50_exclusions"] = dbl_cl_w50

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
