#!/usr/bin/env python3
"""Generate the primary calibration main tables (Tables 2-3) and 14 supplemental tables (Tables S1-S14) for the DYNC1H1 study.

Exports deterministic CSV files and formatted Excel workbooks (Main Tables 1-2 and
Supplemental Tables S1-S14) from SUMMARY_METRICS_v8_5_GiM.json and frozen seed inputs.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1] if len(HERE.parents) >= 2 else HERE.parent
UNPACKED_ARCHIVE_IN = (HERE.parent / "03_Frozen_Data_and_Extracts") if (HERE.parent / "03_Frozen_Data_and_Extracts").is_dir() else None
IN_DIR = UNPACKED_ARCHIVE_IN if UNPACKED_ARCHIVE_IN is not None else Path("/tmp/v85_work/in")
OUT_DIR = (HERE / "reproduced_v8_out") if UNPACKED_ARCHIVE_IN is not None else Path("/tmp/v85_work/out")
TABLES_DIR = OUT_DIR / "tables_v8"


def _resolve_in(in_dir: Path, filename: str) -> Path:
    p1 = in_dir / filename
    if p1.exists():
        return p1
    p2 = in_dir / "seed_inputs" / filename
    if p2.exists():
        return p2
    raise FileNotFoundError(f"Missing input {filename} in {in_dir}")


def _clean_val(v):
    if v is None:
        return ""
    if isinstance(v, float):
        if math.isnan(v) or not math.isfinite(v):
            return ""
        if abs(v) < 1e-12:
            return 0.0
    if isinstance(v, str) and v.strip() in {"-0.0", "-0.00", "-0.000", "-0.0000"}:
        return "0.0"
    return v


def _clean_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].apply(
                lambda x: 0.0 if (pd.notna(x) and abs(float(x)) < 1e-12) else (round(float(x), 6) if pd.notna(x) else x)
            )
        else:
            out[c] = out[c].apply(lambda x: "0.0" if isinstance(x, str) and x.strip() in {"-0.0", "-0.00", "-0.000"} else x)
    return out


def _round_opt(v: float | None, ndigits: int = 4) -> float | None:
    if v is None:
        return None
    fv = float(v)
    if math.isnan(fv) or not math.isfinite(fv):
        return None
    r = round(fv, ndigits)
    return 0.0 if abs(r) < 1e-12 else r


def write_formatted_workbook(sheets: list[tuple[str, pd.DataFrame]], out_xlsx: Path, title: str) -> None:
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
    wb.properties.creator = "Sebahattin Cirak, MD"
    wb.properties.lastModifiedBy = "Sebahattin Cirak, MD"
    wb.properties.created = now_utc
    wb.properties.modified = now_utc
    wb.properties.title = title
    wb.properties.description = (
        "DYNC1H1 Calibration and Clinical Safety Tables (Author-derived thresholds and summary tables: CC-BY-4.0; "
        "third-party per-variant scores in S5/S10/S11 governed by upstream source versions and licenses)"
    )

    hdr_font = Font(name="Arial", size=10, bold=True, color="FFFFFF")
    hdr_fill = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
    body_font = Font(name="Arial", size=9.5, color="111827")
    zebra_fill = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")
    thin = Side(border_style="thin", color="CBD5E1")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    for sh_name, raw_df in sheets:
        df = _clean_df(raw_df)
        ws = wb.create_sheet(title=sh_name[:31])
        ws.freeze_panes = "A2"
        cols = list(df.columns)
        for ci, col in enumerate(cols, 1):
            cell = ws.cell(row=1, column=ci, value=str(col))
            cell.font = hdr_font
            cell.fill = hdr_fill
            cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
            cell.border = border
        ws.row_dimensions[1].height = 24

        for ri, row in enumerate(df.itertuples(index=False), 2):
            for ci, val in enumerate(row, 1):
                cval = _clean_val(val)
                cell = ws.cell(row=ri, column=ci, value=cval)
                cell.font = body_font
                if ri % 2 == 1:
                    cell.fill = zebra_fill
                cell.alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)
                cell.border = border

        for ci, col in enumerate(cols, 1):
            max_len = max(
                len(str(col)),
                max((len(str(_clean_val(v))) for v in df[col].head(120)), default=8),
            )
            ws.column_dimensions[get_column_letter(ci)].width = min(46, max(12, max_len + 3))

    out_xlsx.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_xlsx)


def fmt_cut(v: float | None) -> str:
    return "-" if v is None else f"{v:.4f}"


def main() -> None:
    global IN_DIR, OUT_DIR, TABLES_DIR
    ap = argparse.ArgumentParser(description="Export DYNC1H1 calibration and clinical safety CSV and XLSX tables.")
    ap.add_argument("--work-dir", type=Path, default=None)
    ap.add_argument("--in-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()
    if args.work_dir is not None:
        IN_DIR = args.in_dir if args.in_dir is not None else (args.work_dir / "in")
        OUT_DIR = args.out_dir if args.out_dir is not None else (args.work_dir / "out")
    elif UNPACKED_ARCHIVE_IN is not None:
        IN_DIR = args.in_dir if args.in_dir is not None else UNPACKED_ARCHIVE_IN
        OUT_DIR = args.out_dir if args.out_dir is not None else (HERE / "reproduced_v8_out")
    else:
        IN_DIR = args.in_dir if args.in_dir is not None else Path("/tmp/v85_work/in")
        OUT_DIR = args.out_dir if args.out_dir is not None else Path("/tmp/v85_work/out")
    TABLES_DIR = OUT_DIR / "tables_v8"
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    sm = json.loads((OUT_DIR / "SUMMARY_METRICS_v8_5_GiM.json").read_text(encoding="utf-8"))
    master = pd.read_csv(_resolve_in(IN_DIR, "Table_Full_Frozen_Master_Evaluation_v3.csv.gz"), low_memory=False)
    bm = master[(master["is_coding_missense"] == True) & (master["label_clinvar_1star"].isin([0, 1]))].copy()
    y_bm = bm["label_clinvar_1star"].astype(int).to_numpy()
    vus_2085 = master[
        (master["is_coding_missense"] == True)
        & (master["clinical_tier_v2"].astype(str) == "ClinVar_VUS_or_Conflicting")
        & (master["ext_alphamissense"].notna())
    ].copy()
    vus_ac0 = (vus_2085["gnomad_ac"].fillna(0) == 0).to_numpy()
    hom_9 = master[
        (master["is_coding_missense"] == True)
        & (master["gnomad_hom"].fillna(0) > 0)
        & (~master["label_clinvar_1star"].isin([0, 1]))
    ].copy()
    hom_pass = hom_9["gnomad_pass_hom"].fillna(False).astype(bool).to_numpy()

    # =========================================================================
    # MAIN TABLE 1: Missense Benchmarking, gnomAD v2/v3-Absent Controls,
    #               gnomAD AC=0, and High-Specificity (>=95.4% & >=99.0%) PPV
    # =========================================================================
    t1_raw = pd.DataFrame(sm["analysis6_table1_high_spec_and_loco_15aa"]["table1_rows"])
    t1_df = pd.DataFrame({
        "predictor": t1_raw["predictor"],
        "category": t1_raw["category"],
        "auroc_all368": t1_raw["auroc"].round(4),
        "auroc_ci95_lo": t1_raw["auroc_ci95_lo"].round(4),
        "auroc_ci95_hi": t1_raw["auroc_ci95_hi"].round(4),
        "auroc_2star_n91": t1_raw["auroc_2star_n90"].round(4),
        "auroc_v2v3_absent_26B": t1_raw["v2v3_absent_benign_auroc"].round(4),
        "auroc_ac0_21B": t1_raw["ac0_auroc"].round(4),
        "insample_sens_at_95p4_spec_pct": (100.0 * t1_raw["sens_95p4"]).round(1),
        "insample_ppv_95p4_prior_0p0441_pct": (100.0 * t1_raw["ppv_95p4"]).round(1),
        "insample_ppv_95p4_ci95_lo_pct": (100.0 * t1_raw["ppv_95p4_katz_ci95_lo"]).round(1),
        "insample_ppv_95p4_ci95_hi_pct": (100.0 * t1_raw["ppv_95p4_katz_ci95_hi"]).round(1),
        "insample_sens_at_nom99_realized99p1_pct": (100.0 * t1_raw["sens_99p0"]).round(1),
        "insample_tp_fp_at_nom99_spec": t1_raw.apply(lambda r: f"{int(r['tp_99p0'])}/{int(r['fp_99p0'])}", axis=1),
        "insample_ppv_nom99_prior_0p0441_pct": (100.0 * t1_raw["ppv_99p0"]).round(1),
        "insample_ppv_nom99_ci95_lo_pct": (100.0 * t1_raw["ppv_99p0_katz_ci95_lo"]).round(1),
        "insample_ppv_nom99_ci95_hi_pct": (100.0 * t1_raw["ppv_99p0_katz_ci95_hi"]).round(1),
        "oof_nom99_sens_pct": (100.0 * t1_raw["oof99_sens"]).round(1),
        "oof_achieved_test_spec_pct": (100.0 * t1_raw["oof99_spec"]).round(1),
        "oof_nom99_tp_fp": t1_raw.apply(lambda r: f"{int(r['oof99_tp'])}/{int(r['oof99_fp'])}", axis=1),
        "oof_nom99_ppv_prior_0p0441_pct": (100.0 * t1_raw["oof99_ppv_prior_0p0441"]).round(1),
    })

    # =========================================================================
    # MAIN TABLE 2: Streamlined Multi-Method Calibration & Clinical Safety Audit
    # =========================================================================
    s19a_raw = pd.read_csv(_resolve_in(IN_DIR, "Table_S19A_v7_ThreeMethod_Calibration_Comparison.csv"))

    def _s19_v(pred: str, method: str, col: str) -> float | None:
        sub = s19a_raw[(s19a_raw["predictor"] == pred) & (s19a_raw["regime"] == "Full_n368") & (s19a_raw["method"] == method)]
        assert len(sub) == 1, f"Missing s19a Full_n368 row for {pred}/{method}"
        v = sub.iloc[0][col]
        return None if pd.isna(v) else round(float(v), 4)

    n_bm = int(len(bm))
    n_p_bm = int(np.sum(y_bm == 1))
    n_b_bm = int(np.sum(y_bm == 0))
    n_vus = int(len(vus_2085))
    n_vus_ac0 = int(np.sum(vus_ac0))
    n_vus_acgt0 = int(np.sum(~vus_ac0))
    n_p_ac0 = int(sm["analysis3_gnomad_v2v3_benign_leakage_audit"]["subgroup_performance"]["AlphaMissense"]["gnomad_v4_ac0"]["n_p"])
    n_b_ac0 = int(sm["analysis3_gnomad_v2v3_benign_leakage_audit"]["subgroup_performance"]["AlphaMissense"]["gnomad_v4_ac0"]["n_b"])
    am_ex_mod, am_ex_str, am_ex_bp4_sup, am_ex_bp4_mod = (
        _s19_v("AlphaMissense", "acmgscaler_Exact_0p0441", "pp3_mod"),
        _s19_v("AlphaMissense", "acmgscaler_Exact_0p0441", "pp3_str"),
        _s19_v("AlphaMissense", "acmgscaler_Exact_0p0441", "bp4_sup"),
        _s19_v("AlphaMissense", "acmgscaler_Exact_0p0441", "bp4_mod"),
    )
    am_cl_mod, am_cl_bp4_sup, am_cl_bp4_mod = (
        _s19_v("AlphaMissense", "acmgscaler_CompBoot5pct_0p0441", "pp3_mod"),
        _s19_v("AlphaMissense", "acmgscaler_CompBoot5pct_0p0441", "bp4_sup"),
        _s19_v("AlphaMissense", "acmgscaler_CompBoot5pct_0p0441", "bp4_mod"),
    )
    am_lg_mod, am_lg_str, am_lg_bp4_sup, am_lg_bp4_mod = (
        _s19_v("AlphaMissense", "acmgscaler_Logit_CompBoot5pct_0p0441", "pp3_mod"),
        _s19_v("AlphaMissense", "acmgscaler_Logit_CompBoot5pct_0p0441", "pp3_str"),
        _s19_v("AlphaMissense", "acmgscaler_Logit_CompBoot5pct_0p0441", "bp4_sup"),
        _s19_v("AlphaMissense", "acmgscaler_Logit_CompBoot5pct_0p0441", "bp4_mod"),
    )
    am_w50_mod, am_w50_sup, am_w50_bp4_sup, am_w50_bp4_mod = (
        _s19_v("AlphaMissense", "Pejaver_W50_CompBoot5pct_0p0441", "pp3_mod"),
        _s19_v("AlphaMissense", "Pejaver_W50_CompBoot5pct_0p0441", "pp3_sup"),
        _s19_v("AlphaMissense", "Pejaver_W50_CompBoot5pct_0p0441", "bp4_sup"),
        _s19_v("AlphaMissense", "Pejaver_W50_CompBoot5pct_0p0441", "bp4_mod"),
    )
    rv_ex_mod, rv_ex_str, rv_ex_bp4_sup, rv_ex_bp4_mod = (
        _s19_v("REVEL", "acmgscaler_Exact_0p0441", "pp3_mod"),
        _s19_v("REVEL", "acmgscaler_Exact_0p0441", "pp3_str"),
        _s19_v("REVEL", "acmgscaler_Exact_0p0441", "bp4_sup"),
        _s19_v("REVEL", "acmgscaler_Exact_0p0441", "bp4_mod"),
    )
    rv_cl_mod, rv_cl_str, rv_cl_bp4_sup, rv_cl_bp4_mod = (
        _s19_v("REVEL", "acmgscaler_CompBoot5pct_0p0441", "pp3_mod"),
        _s19_v("REVEL", "acmgscaler_CompBoot5pct_0p0441", "pp3_str"),
        _s19_v("REVEL", "acmgscaler_CompBoot5pct_0p0441", "bp4_sup"),
        _s19_v("REVEL", "acmgscaler_CompBoot5pct_0p0441", "bp4_mod"),
    )
    rv_lg_mod, rv_lg_str, rv_lg_bp4_sup, rv_lg_bp4_mod = (
        _s19_v("REVEL", "acmgscaler_Logit_CompBoot5pct_0p0441", "pp3_mod"),
        _s19_v("REVEL", "acmgscaler_Logit_CompBoot5pct_0p0441", "pp3_str"),
        _s19_v("REVEL", "acmgscaler_Logit_CompBoot5pct_0p0441", "bp4_sup"),
        _s19_v("REVEL", "acmgscaler_Logit_CompBoot5pct_0p0441", "bp4_mod"),
    )
    rv_w50_mod, rv_w50_bp4_sup, rv_w50_bp4_mod = (
        _s19_v("REVEL", "Pejaver_W50_CompBoot5pct_0p0441", "pp3_mod"),
        _s19_v("REVEL", "Pejaver_W50_CompBoot5pct_0p0441", "bp4_sup"),
        _s19_v("REVEL", "Pejaver_W50_CompBoot5pct_0p0441", "bp4_mod"),
    )
    bd_w50_mod, bd_w50_bp4_sup, bd_w50_bp4_mod = (
        _s19_v("BayesDel_noAF", "Pejaver_W50_CompBoot5pct_0p0441", "pp3_mod"),
        _s19_v("BayesDel_noAF", "Pejaver_W50_CompBoot5pct_0p0441", "bp4_sup"),
        _s19_v("BayesDel_noAF", "Pejaver_W50_CompBoot5pct_0p0441", "bp4_mod"),
    )
    mpc_w50_mod, mpc_w50_bp4_sup, mpc_w50_bp4_mod = (
        _s19_v("MPC", "Pejaver_W50_CompBoot5pct_0p0441", "pp3_mod"),
        _s19_v("MPC", "Pejaver_W50_CompBoot5pct_0p0441", "bp4_sup"),
        _s19_v("MPC", "Pejaver_W50_CompBoot5pct_0p0441", "bp4_mod"),
    )

    func_map = {r["regime"]: r for r in sm["analysis4_cleaned_functional_hoang_and_marzo_n14"]["functional_regime_sensitivity"]}
    mc = sm["analysis1_matched_calibration_and_asymmetric_priors"]["tools"]

    def build_t2_row(
        tool: str,
        method: str,
        col: str,
        pp3_mod: float | None,
        pp3_str: float | None,
        bp4_sup: float | None,
        bp4_mod: float | None,
        func_key: str,
    ) -> dict:
        s_bm = bm[col].astype(float).to_numpy()
        s_vus = vus_2085[col].astype(float).to_numpy()
        s_hom = hom_9[col].astype(float).to_numpy()
        p_mod = int(np.sum((s_bm >= pp3_mod) & (y_bm == 1))) if pp3_mod is not None else 0
        b_mod = int(np.sum((s_bm >= pp3_mod) & (y_bm == 0))) if pp3_mod is not None else 0
        vus_mod = int(np.sum(s_vus >= pp3_mod)) if pp3_mod is not None else 0
        hom_all_n = int(np.sum(s_hom >= pp3_mod)) if pp3_mod is not None else 0
        hom_pass_n = int(np.sum((s_hom >= pp3_mod) & hom_pass)) if pp3_mod is not None else 0
        p_bp4_sup = int(np.sum((s_bm <= bp4_sup) & (y_bm == 1))) if bp4_sup is not None else 0
        p_bp4_mod = int(np.sum((s_bm <= bp4_mod) & (y_bm == 1))) if bp4_mod is not None else 0
        b_bp4_sup = int(np.sum((s_bm <= bp4_sup) & (y_bm == 0))) if bp4_sup is not None else 0
        vus_bp4_any = int(np.sum(s_vus <= bp4_sup)) if bp4_sup is not None else 0
        # Rare AC=0 VUS net <= -1 sums (PM2_Sup +1 + BP4) across all three policies:
        # (1) Collapsed Uncapped (-2), (2) Primary Extension-only Cap (retain predictor GW Moderate floor),
        # (3) Sensitivity Blanket Cap (all BP4 at -1 -> 0).
        gw_mod_floors = {
            "AlphaMissense": 0.0990,
            "REVEL": 0.1830,
            "BayesDel-noAF": -0.3600,
            "MPC": None,
        }
        gw_fl = gw_mod_floors.get(tool)
        vus_ac0_lb_uncapped = int(np.sum((s_vus <= bp4_mod) & vus_ac0)) if bp4_mod is not None else 0
        if bp4_mod is not None and gw_fl is not None:
            eff_ext_mod = min(bp4_mod, gw_fl)
            vus_ac0_lb_ext_cap = int(np.sum((s_vus <= eff_ext_mod) & vus_ac0))
        else:
            vus_ac0_lb_ext_cap = 0
        f = func_map.get(func_key, {})
        return {
            "predictor": tool,
            "calibration_method": method,
            "pp3_mod_cutoff": pp3_mod,
            "pp3_str_cutoff": pp3_str,
            "bp4_sup_cutoff": bp4_sup,
            "bp4_mod_cutoff": bp4_mod,
            "bench_mod_p_of_145": p_mod,
            "bench_mod_b_of_223": b_mod,
            "bp4_pathogenic_sup_of_145": p_bp4_sup,
            "bp4_pathogenic_mod_of_145": p_bp4_mod,
            "bp4_benign_recall_of_223": b_bp4_sup,
            "unresolved_mod_plus_of_2175": vus_mod,
            "unresolved_bp4_any_of_2175": vus_bp4_any,
            "ac0_unresolved_net_le_m1_collapsed_uncapped": vus_ac0_lb_uncapped,
            "ac0_unresolved_net_le_m1_primary_ext_cap": vus_ac0_lb_ext_cap,
            "ac0_unresolved_net_le_m1_sens_blanket_cap": 0,
            "hoang_disjoint_of_3": f.get("hoang_strict_disjoint4", ""),
            "hoang_all_of_12": f.get("hoang_all12", ""),
            "marzo_disjoint_of_4": f.get("marzo_strict_disjoint4", ""),
            "marzo_out_of_bm_of_5": f.get("marzo_out_bm5", ""),
            "marzo_cleaned_of_14": f.get("marzo_all14", ""),
            "unlabeled_hom_flags_all9_pass8": f"{hom_all_n}/9 ({hom_pass_n}/8)",
        }

    am_pl = mc["AlphaMissense"]["matched_platt"]["by_prior"]["0.0441"]["cluster90_cutoffs"]
    am_sk = mc["AlphaMissense"]["matched_mixskewnorm"]["by_prior"]["0.0441"]["cluster90_cutoffs"]
    rev_pl = mc["REVEL"]["matched_platt"]["by_prior"]["0.0441"]["cluster90_cutoffs"]
    rev_sk = mc["REVEL"]["matched_mixskewnorm"]["by_prior"]["0.0441"]["cluster90_cutoffs"]
    bd_pl = mc["BayesDel_noAF"]["matched_platt"]["by_prior"]["0.0441"]["cluster90_cutoffs"]
    mpc_pl = mc["MPC"]["matched_platt"]["by_prior"]["0.0441"]["cluster90_cutoffs"]

    t2_rows = [
        build_t2_row("AlphaMissense", "Genome-wide (Bergquist 2025; +3pt 0.972, ref. ceiling)", "ext_alphamissense", 0.9060, 0.9900, 0.1690, 0.0990, "AlphaMissense_GW_Mod (>=0.9060)"),
        build_t2_row("AlphaMissense", "PredictMD live API (Platt; hierarchical prior)", "ext_alphamissense", 0.9289, None, 0.4928, 0.3630, "AlphaMissense_PredictMD (>=0.9289)"),
        build_t2_row("AlphaMissense", f"Matched Platt (n={n_bm}, prior 0.0441)", "ext_alphamissense", _round_opt(am_pl["pp3_mod"], 4), _round_opt(am_pl["pp3_str"], 4), _round_opt(am_pl["bp4_sup"], 4), _round_opt(am_pl["bp4_mod"], 4), "AlphaMissense_MatchedPlatt_0p0441"),
        build_t2_row("AlphaMissense", f"Matched Logit-SkewNorm (n={n_bm}, prior 0.0441)", "ext_alphamissense", _round_opt(am_sk["pp3_mod"], 4), _round_opt(am_sk["pp3_str"], 4), _round_opt(am_sk["bp4_sup"], 4), _round_opt(am_sk["bp4_mod"], 4), "AlphaMissense_MatchedSkew_0p0441"),
        build_t2_row("AlphaMissense", "acmgscaler Exact (Conover median CI)", "ext_alphamissense", am_ex_mod, am_ex_str, am_ex_bp4_sup, am_ex_bp4_mod, f"AlphaMissense_acmgscaler_Exact (>={am_ex_mod:.4f})"),
        build_t2_row("AlphaMissense", "acmgscaler 89-Cluster 5%/95%", "ext_alphamissense", am_cl_mod, None, am_cl_bp4_sup, am_cl_bp4_mod, f"AlphaMissense_acmgscaler_89Cl (>={am_cl_mod:.4f})"),
        build_t2_row("AlphaMissense", "acmgscaler Logit-Cluster 5%/95%", "ext_alphamissense", am_lg_mod, am_lg_str, am_lg_bp4_sup, am_lg_bp4_mod, f"AlphaMissense_acmgscaler_Logit (>={am_lg_mod:.4f})"),
        build_t2_row("AlphaMissense", "Pejaver fixed-window W=50", "ext_alphamissense", am_w50_mod, None, am_w50_bp4_sup, am_w50_bp4_mod, f"AlphaMissense_Pejaver_W50 (>={am_w50_mod:.4f})"),
        build_t2_row("REVEL", "Genome-wide (Pejaver 2022)", "ext_revel", 0.7730, 0.9320, 0.2900, 0.1830, "REVEL_GW_Mod (>=0.7730)"),
        build_t2_row("REVEL", "PredictMD live API (MixSkewNorm; hierarchical prior)", "ext_revel", 0.4899, None, 0.3103, 0.2561, "REVEL_PredictMD (>=0.4899)"),
        build_t2_row("REVEL", f"Matched Platt (n={n_bm}, prior 0.0441)", "ext_revel", _round_opt(rev_pl["pp3_mod"], 4), _round_opt(rev_pl["pp3_str"], 4), _round_opt(rev_pl["bp4_sup"], 4), _round_opt(rev_pl["bp4_mod"], 4), "REVEL_MatchedPlatt_0p0441"),
        build_t2_row("REVEL", f"Matched Logit-SkewNorm (n={n_bm}, prior 0.0441)", "ext_revel", _round_opt(rev_sk["pp3_mod"], 4), _round_opt(rev_sk["pp3_str"], 4), _round_opt(rev_sk["bp4_sup"], 4), _round_opt(rev_sk["bp4_mod"], 4), "REVEL_MatchedSkew_0p0441"),
        build_t2_row("REVEL", "acmgscaler Exact (Conover median CI)", "ext_revel", rv_ex_mod, rv_ex_str, rv_ex_bp4_sup, rv_ex_bp4_mod, f"REVEL_acmgscaler_Exact (>={rv_ex_mod:.4f})"),
        build_t2_row("REVEL", "acmgscaler 89-Cluster 5%/95%", "ext_revel", rv_cl_mod, rv_cl_str, rv_cl_bp4_sup, rv_cl_bp4_mod, f"REVEL_acmgscaler_89Cl (>={rv_cl_mod:.4f})"),
        build_t2_row("REVEL", "acmgscaler Logit-Cluster 5%/95%", "ext_revel", rv_lg_mod, rv_lg_str, rv_lg_bp4_sup, rv_lg_bp4_mod, f"REVEL_acmgscaler_Logit (>={rv_lg_mod:.4f})"),
        build_t2_row("REVEL", "Pejaver fixed-window W=50", "ext_revel", rv_w50_mod, None, rv_w50_bp4_sup, rv_w50_bp4_mod, f"REVEL_Pejaver_W50 (>={rv_w50_mod:.4f})"),
        build_t2_row("BayesDel-noAF", "Genome-wide (Pejaver 2022)", "ext_bayesdel_noaf", 0.2700, 0.5000, -0.1800, -0.3600, "BayesDel_noAF_GW (>=0.2700)"),
        build_t2_row("BayesDel-noAF", f"Matched Platt (n={n_bm}, prior 0.0441)", "ext_bayesdel_noaf", _round_opt(bd_pl["pp3_mod"], 4), _round_opt(bd_pl["pp3_str"], 4), _round_opt(bd_pl["bp4_sup"], 4), _round_opt(bd_pl["bp4_mod"], 4), "BayesDel_noAF_MatchedPlatt_0p0441"),
        build_t2_row("BayesDel-noAF", "Pejaver fixed-window W=50", "ext_bayesdel_noaf", bd_w50_mod, None, bd_w50_bp4_sup, bd_w50_bp4_mod, f"BayesDel_noAF_W50 (>={bd_w50_mod:.4f})"),
        build_t2_row("MPC", "Genome-wide (Pejaver 2022)", "ext_mpc", 1.8280, None, None, None, "MPC_GW (>=1.8280)"),
        build_t2_row("MPC", f"Matched Platt (n={n_bm}, prior 0.0441)", "ext_mpc", _round_opt(mpc_pl["pp3_mod"], 4), _round_opt(mpc_pl["pp3_str"], 4), _round_opt(mpc_pl["bp4_sup"], 4), _round_opt(mpc_pl["bp4_mod"], 4), ""),
        build_t2_row("MPC", "Pejaver fixed-window W=50", "ext_mpc", mpc_w50_mod, None, mpc_w50_bp4_sup, mpc_w50_bp4_mod, f"MPC_W50 (>={mpc_w50_mod:.4f})"),
    ]
    # Add exact functional counts for MPC Matched Platt
    s11_mot = pd.read_csv(_resolve_in(IN_DIR, "Table_S11_Hoang2017_SingleMolecule_Validation.csv"))
    s11_mot = s11_mot[s11_mot["assay_category"] == "Single_Molecule_Motility_Assayed"]
    s17_14 = pd.read_csv(_resolve_in(IN_DIR, "Table_S17_v6_Marzo2019_Yeast_Dynein_Validation.csv"))
    s17_14 = s17_14[(s17_14["mutant_residue_matched_nonbenign_n15"].astype(str).str.lower().isin(["true", "1", "yes"])) & (s17_14["human_hgvs_p"] != "p.Val2734Met")]
    mpc_p_cut = round(mpc_pl["pp3_mod"], 4)
    bm_hp_set = set(bm["hgvs_p"].astype(str))
    bm_aa_arr = bm["aa_pos"].astype(int).to_numpy()
    m14_out_mask = ~s17_14["human_hgvs_p"].astype(str).isin(bm_hp_set)
    m14_dmin = np.array([int(np.min(np.abs(bm_aa_arr - int(a)))) for a in s17_14["aa_pos"].astype(int)], dtype=int)
    m14_disj_mask = m14_out_mask.to_numpy() & (m14_dmin > 5)
    t2_rows[-2]["hoang_all_of_12"] = int((s11_mot["ext_mpc"] >= mpc_p_cut).sum())
    t2_rows[-2]["hoang_disjoint_of_3"] = int(((s11_mot["ext_mpc"] >= mpc_p_cut) & s11_mot["benchmark_membership"].str.startswith("Out_of_Benchmark_Disjoint")).sum())
    t2_rows[-2]["marzo_cleaned_of_14"] = int((s17_14["MPC"] >= mpc_p_cut).sum())
    t2_rows[-2]["marzo_out_of_bm_of_5"] = int(((s17_14["MPC"] >= mpc_p_cut) & m14_out_mask).sum())
    t2_rows[-2]["marzo_disjoint_of_4"] = int(((s17_14["MPC"] >= mpc_p_cut).to_numpy() & m14_disj_mask).sum())

    t2_df = pd.DataFrame(t2_rows)

    # Save 2 Main Tables CSV + 2-sheet Main XLSX
    t1_df.to_csv(TABLES_DIR / "Table1_GiM_Missense_Benchmark_and_HighSpec_PPV.csv", index=False)
    t2_df.to_csv(TABLES_DIR / "Table2_GiM_MultiMethod_Calibration_and_Safety.csv", index=False)
    write_formatted_workbook(
        [
            ("Table1_Missense_Benchmark", t1_df),
            ("Table2_MultiMethod_Calibration", t2_df),
        ],
        TABLES_DIR / "GiM_DYNC1H1_Main_Tables_2026.xlsx",
        "DYNC1H1 Calibration and Benchmark Main Tables",
    )

    # =========================================================================
    # 14 STREAMLINED SUPPLEMENTAL TABLES (Table S1 - Table S14)
    # =========================================================================
    # Table S1: 78 Canonical Exons (canonical symmetry, NMD, and constraint columns).
    s1_raw = pd.read_csv(_resolve_in(IN_DIR, "Table_S1_78_Canonical_Exons_Symmetry_NMD_and_DualTrack_Summary.csv"))
    ts1 = s1_raw[[
        "exon_number", "exon_id", "genomic_start_grch38", "genomic_end_grch38",
        "exon_genomic_len_bp", "cds_start_1based", "cds_end_1based", "cds_length_nt",
        "is_internal_frame_preserving_3n", "exon_frame_class", "aa_start", "aa_end",
        "contains_55nt_nmd_escape_zone_gt_c13757", "mean_loco_cpg_oe_depletion",
        "n_clinvar_plp_1star", "n_clinvar_blb_1star", "n_clinvar_vus",
    ]].copy()

    # Table S2: Complete Multi-Method Calibration Matrix (16-column schema with calibration_notes).
    ts2_base = s19a_raw[
        (~s19a_raw["predictor"].astype(str).str.contains(r"Compact|Track\s*1A|Track1A", case=False, na=False, regex=True))
        & (~s19a_raw["method"].astype(str).str.contains("prior0p10", case=False, na=False))
    ].copy()
    for c in ["pp3_sup", "pp3_mod", "pp3_str", "bp4_sup", "bp4_mod", "pp3_mod_point", "bp4_sup_point"]:
        if c in ts2_base.columns:
            ts2_base[c] = ts2_base[c].apply(lambda x: _round_opt(x, 4) if pd.notna(x) else None)
    for c in ["bw_p", "bw_b"]:
        if c in ts2_base.columns:
            ts2_base[c] = ts2_base[c].apply(lambda x: _round_opt(x, 5) if pd.notna(x) else None)
    ts2_base["provenance_type"] = ts2_base.apply(
        lambda r: (
            "Frozen_upstream_API_reference_input"
            if "PredictMD" in str(r["method"]) or "PredictMD" in str(r["regime"])
            else "Re_estimated_in_code_offline"
        ),
        axis=1,
    )
    ts2_base["calibration_notes"] = ts2_base.apply(
        lambda r: (
            f"Imported from archived PredictMD API JSON (2026-12-05; ClinVar Jan 2025 upstream cohort and internal hierarchical gene/Pfam prior, not fixed at 0.0441); see Matched_Platt / Matched_LogitSkewNorm rows below for in-code re-estimated matched n={n_bm} prior=0.0441 fits."
            if "PredictMD" in str(r["method"]) or "PredictMD" in str(r["regime"])
            else (
                "Re-estimated in code using deterministic Python port of acmgscaler (Badonyi & Marsh 2025; n_boot=1,000, seed=42, 1,024-point grid, bw.bcv KDE, MAD lambda, PAV isotonic). Exact uses variant-level bootstrap + Conover 95% median CI; 89-Cluster uses 89-component cluster bootstrap + 5th/95th percentiles, which shifts both bounds and bootstrap-median point estimates slightly."
                if "acmgscaler" in str(r["method"])
                else "Re-estimated in code (Pejaver W=50 local posterior with 89-component bootstrap 5% LCB at prior=0.0441; seed=42); see Table S3 for prior sensitivity (0.0441, 0.10, 0.253)."
            )
        ),
        axis=1,
    )
    disc_s2 = sm["analysis1_calibrator_moderate_discordance"]
    rdep = disc_s2["raw_vs_logit_model_dependence"]
    raw_add_am = disc_s2["alphamissense_raw_skewnorm_added_below_exact"]
    raw_env_am = disc_s2["alphamissense_raw_skewnorm_sensitivity_envelope"]
    raw_env_rv = disc_s2["revel_raw_skewnorm_sensitivity_envelope"]
    rv_raw_c = _round_opt(mc["REVEL"]["matched_mixskewnorm_raw_sensitivity"]["by_prior"]["0.0441"]["cluster90_cutoffs"]["pp3_mod"], 4)
    rv_log_c = _round_opt(mc["REVEL"]["matched_mixskewnorm"]["by_prior"]["0.0441"]["cluster90_cutoffs"]["pp3_mod"], 4)
    rv_raw_fp = int(np.sum((bm["ext_revel"].astype(float).to_numpy() >= rv_raw_c) & (y_bm == 0)))
    extra_s2 = []
    for tn in ["AlphaMissense", "REVEL", "BayesDel_noAF", "MPC"]:
        sk_lbl = "Matched_LogitSkewNorm_89Cluster_0p0441" if tn in {"AlphaMissense", "REVEL"} else "Matched_RawSkewNorm_89Cluster_0p0441"
        entries = [
            ("Matched_Platt_89Cluster_0p0441", "matched_platt", f"Re-estimated in code on repaired n={n_bm} (prior 0.0441, 89 bridged components, 1,000 cluster replicates, 5%/95% bounds); isolates estimator choice from cohort/prior differences."),
            (sk_lbl, "matched_mixskewnorm", f"Re-estimated in code on repaired n={n_bm} (prior 0.0441, 89 bridged components, 1,000 cluster replicates): class-conditional skew-normal density ratio (logit-transformed for bounded [0,1] scores) with isotonic monotonization."),
        ]
        if "matched_mixskewnorm_raw_sensitivity" in mc[tn]:
            raw_note = (
                f"Re-estimated in code (model-dependence sensitivity): raw-scale [0,1] skew-normal fit without logit transform "
                f"(admits {rdep['am_raw_bench_p']}/{n_p_bm} P and {rdep['am_raw_bench_b']}/{n_b_bm} B vs {rdep['am_logit_bench_p']}/{n_p_bm} P and {rdep['am_logit_bench_b']}/{n_b_bm} B on logit scale; "
                f"adds {raw_add_am['vus_2085_n']} unresolved alleles [{raw_add_am['vus_only_1812_n']} VUS + {raw_add_am['conflicting_273_n']} Conflicting] below acmgscaler Exact, widening gene-level range to {raw_env_am['vus_2085_n']}/{n_vus:,} unresolved alleles)."
                if tn == "AlphaMissense"
                else f"Re-estimated in code (model-dependence sensitivity): raw-scale [0,1] skew-normal fit without logit transform on REVEL "
                f"(Moderate {rv_raw_c:.4f} vs logit-scale {rv_log_c:.4f}; {rv_raw_fp}/{n_b_bm} benign FP; overall REVEL gene-level range including raw-scale is {raw_env_rv['vus_2085_n']}/{n_vus:,} unresolved alleles)."
            )
            entries.append((
                "Matched_RawSkewNorm_ModelDependence_0p0441",
                "matched_mixskewnorm_raw_sensitivity",
                raw_note,
            ))
        for m_lbl, m_key, m_note in entries:
            d0 = mc[tn][m_key]["by_prior"]["0.0441"]
            c90 = d0["cluster90_cutoffs"]
            pt = d0["point_cutoffs"]
            extra_s2.append({
                "predictor": tn,
                "regime": "Full_n368",
                "method": m_lbl,
                "n_p": n_p_bm,
                "n_b": n_b_bm,
                "pp3_sup": _round_opt(c90["pp3_sup"], 4),
                "pp3_mod": _round_opt(c90["pp3_mod"], 4),
                "pp3_str": _round_opt(c90["pp3_str"], 4),
                "bp4_sup": _round_opt(c90["bp4_sup"], 4),
                "bp4_mod": _round_opt(c90["bp4_mod"], 4),
                "bw_p": None,
                "bw_b": None,
                "pp3_mod_point": _round_opt(pt["pp3_mod"], 4),
                "bp4_sup_point": _round_opt(pt["bp4_sup"], 4),
                "provenance_type": "Re_estimated_in_code_offline",
                "calibration_notes": m_note,
            })
    ts2 = pd.concat([ts2_base, pd.DataFrame(extra_s2)], ignore_index=True)

    # Table S3: Exact Continuous Asymmetric vs Unconstrained Symmetric Tavtigian 2018/2020 Bayesian Prior Sensitivity (0.0441, 0.10, 0.253)
    s3_rows = []
    for pr_str, od in sm["analysis1_matched_calibration_and_asymmetric_priors"]["priors_asymmetric_odds"].items():
        for tn in ["AlphaMissense", "REVEL", "BayesDel_noAF", "MPC"]:
            sk_est = "Matched_LogitSkewNorm_86Cluster" if tn in {"AlphaMissense", "REVEL"} else "Matched_RawSkewNorm_86Cluster"
            for m_lbl, m_key in [("Matched_Platt_86Cluster", "matched_platt"), (sk_est, "matched_mixskewnorm")]:
                d_pr = mc[tn][m_key]["by_prior"][pr_str]
                c90 = d_pr["cluster90_cutoffs"]
                c90_sym = d_pr.get("cluster90_symmetric_cutoffs", {})
                opp = d_pr.get("cluster90_opposite_bound", {})
                s3_rows.append({
                    "prior_pathogenic": float(pr_str),
                    "prior_odds": round(od["prior_odds"], 4),
                    "o_pvst_tavtigian2018": round(od["o_pvst"], 1),
                    "pp3_sup_lr_target": round(od["pp3_sup"], 3),
                    "pp3_mod_lr_target": round(od["pp3_mod"], 3),
                    "pp3_str_lr_target": round(od["pp3_str"], 2),
                    "bp4_sup_lr_target_gw_capped_asym": round(od["bp4_sup"], 4),
                    "bp4_mod_lr_target_gw_capped_asym": round(od["bp4_mod"], 4),
                    "bp4_str_lr_target_gw_capped_asym": round(od["bp4_str"], 4),
                    "bp4_sup_lr_target_symmetric_1_over_pp3": round(od["bp4_sup_symmetric_1_over_pp3"], 4),
                    "bp4_mod_lr_target_symmetric_1_over_pp3": round(od["bp4_mod_symmetric_1_over_pp3"], 4),
                    "gw_floor_binding_on_asym": bool(od.get("gw_floor_binding_on_asym", False)),
                    "pp3_sup_times_bp4_sup_asym": round(od["pp3_sup_times_bp4_sup_asym"], 3),
                    "post_asym_zero_points_1pp3_1bp4": round(od["post_asym_zero_points_1pp3_1bp4"], 4),
                    "post_path_given_1_bp4_sup_asym": round(od["post_path_given_1_bp4_sup"], 4),
                    "post_sym_given_1_bp4_sup": round(od["post_sym_given_1_bp4_sup"], 4),
                    "post_sym_given_2_bp4_sup": round(od["post_sym_given_2_bp4_sup"], 4),
                    "post_sym_given_2_bs": round(od["post_sym_given_2_bs"], 5),
                    "predictor": tn,
                    "estimator": m_lbl,
                    "pp3_sup_cut": _round_opt(c90["pp3_sup"], 4),
                    "pp3_mod_cut": _round_opt(c90["pp3_mod"], 4),
                    "pp3_mod_ci90_opp": _round_opt(opp.get("pp3_mod"), 4),
                    "pp3_str_cut": _round_opt(c90["pp3_str"], 4),
                    "bp4_sup_cut_asym": _round_opt(c90["bp4_sup"], 4),
                    "bp4_sup_cut_symmetric": _round_opt(c90_sym.get("bp4_sup"), 4),
                    "bp4_sup_ci90_opp_asym": _round_opt(opp.get("bp4_sup"), 4),
                    "bp4_mod_cut_asym": _round_opt(c90["bp4_mod"], 4),
                    "bp4_mod_cut_symmetric": _round_opt(c90_sym.get("bp4_mod"), 4),
                    "bp4_mod_ci90_opp_asym": _round_opt(opp.get("bp4_mod"), 4),
                })
    ts3 = pd.DataFrame(s3_rows)

    # Table S4: Local Interval LR- Upper-Bound Audits (Full + Target AC=0 Spectrum + LOO/p.Asp4314Gly) & Disjoint/Cumulative PP3 Audits
    def _fmt_kp(kp_ci, ndigits=3):
        if not kp_ci:
            return ""
        lo_s = f"{kp_ci[0]:.{ndigits}f}" if kp_ci[0] is not None else "0"
        hi_s = f"{kp_ci[1]:.{ndigits}f}" if kp_ci[1] is not None else "inf"
        return f"{lo_s}-{hi_s}"

    s4_rows = []
    for r in sm["analysis2_bp4_local_interval_lr_audits"]:
        sparse_note = ""
        if r["n_pathogenic"] == 0:
            sparse_note = (
                f"Zero P observed: nonparametric cluster bootstrap upper bound is not informative; "
                f"exact one-sided 95% upper proportion for 0/{n_p_bm} is {100.0 * r['zero_p_exact_onesided95_prop']:.2f}% "
                f"(fixed-B ratio {r['zero_p_sparse_upper_lr_ratio']:.3f})."
            )
        if "PredictMD_API_Strong" in r["interval"]:
            sparse_note = f"Native PredictMD API Strong target is 0.030 (-4 pts; unconfirmed at Katz upper {r['katz_90_ci'][1]:.3f}); confirms Moderate (<=0.173) only. " + sparse_note
        elif "PredictMD_API_ModeratePlus" in r["interval"]:
            sparse_note = f"Native PredictMD API Moderate Plus target is 0.072 (-3 pts; unconfirmed at Katz upper {r['katz_90_ci'][1]:.3f}); confirms Moderate (<=0.173) only. " + sparse_note
        elif "PredictMD_API_Moderate_" in r["interval"]:
            sparse_note = "Native PredictMD Moderate tier (3 P: p.Thr2745Lys, p.Asp4314Gly, p.His306Arg); Moderate unconfirmed (90% CI spans 0.173)."
        elif "PredictMD_API_Supporting_" in r["interval"]:
            sparse_note = f"Native PredictMD Supporting tier; Supporting unconfirmed (Katz upper {r['katz_90_ci'][1]:.3f} > 0.416)."
        s4_rows.append({
            "tail": f"BP4_Full_Benchmark_n{n_bm}",
            "interval_type": r["interval_type"],
            "interval_or_band": r["interval"],
            "tier_tested": r["tier_tested"],
            "n_pathogenic": r["n_pathogenic"],
            "n_benign": r["n_benign"],
            "vus_ac0_in_band": r["vus_ac0_in_band"],
            "point_lr": round(r["lr_point"], 3),
            "katz_90_ci": f"{r['katz_90_ci'][0]:.3f}-{r['katz_90_ci'][1]:.3f}",
            "koopman_90_ci": _fmt_kp(r.get("koopman_90_ci"), 3),
            "katz_95_ci": f"{r['katz_95_ci'][0]:.3f}-{r['katz_95_ci'][1]:.3f}",
            "cluster_90_bound": r["cluster86_upper_display"],
            "sensitivity_calc_ratio": "",
            "target_lr": round(r["target_lr_minus"], 3),
            "native_tier_target_lr": round(r["native_tier_target_lr"], 3),
            "confirms_target_at_katz_90": not r["violates_katz_90_upper"],
            "confirms_native_tier_at_katz_90": bool(r["katz_90_ci"][1] <= r["native_tier_target_lr"]),
            "sparse_data_or_audit_note": sparse_note.strip(),
        })
    for r in sm["analysis2_bp4_ac0_spectrum_audits"]:
        blk_note = (
            f" 10k-block clearing: {r['ac0_blocks_10k_clearing_cond']}/100 cond vs {r['ac0_blocks_10k_clearing_haldane']}/100 Haldane."
            if r.get("ac0_blocks_10k_clearing_cond") is not None
            else ""
        )
        shared_note = (
            " Captures exact same 10 AC=0 controls (5 P / 5 B) as the paired cluster-based extension."
            if r.get("shares_identical_10_controls_with_other_cluster_method")
            else ""
        )
        loco_rng = r.get("ac0_loco_koopman90_upper_range")
        loco_note = (
            f" Leave-1-benign-component-out ({r.get('ac0_loco_benign_components_n', 0)} comps): "
            f"Katz upper {r['ac0_loco_katz90_upper_range'][0]:.3f}-{r['ac0_loco_katz90_upper_range'][1]:.3f} "
            f"({r['ac0_loco_n_exceeding_target_katz']} > target), "
            f"Koopman upper {loco_rng[0]:.3f}-{loco_rng[1]:.3f} ({r['ac0_loco_n_exceeding_target_koopman']} > target)."
            if loco_rng else ""
        )
        s4_rows.append({
            "tail": f"BP4_Target_AC0_{n_p_ac0}P_{n_b_ac0}B",
            "interval_type": "Cumulative" if r["role"] == "Cumulative_GW_floor" else "Disjoint",
            "interval_or_band": r["interval"],
            "tier_tested": r["role"],
            "n_pathogenic": r["ac0_p"],
            "n_benign": r["ac0_b"],
            "vus_ac0_in_band": "",
            "point_lr": round(r["ac0_lr_point"], 3),
            "katz_90_ci": f"{r['ac0_katz90_ci'][0]:.3f}-{r['ac0_katz90_ci'][1]:.3f}",
            "koopman_90_ci": _fmt_kp(r.get("ac0_koopman90_ci"), 3),
            "katz_95_ci": f"{r['ac0_katz95_ci'][0]:.3f}-{r['ac0_katz95_ci'][1]:.3f}",
            "cluster_90_bound": r["ac0_cluster90_upper_display"],
            "sensitivity_calc_ratio": round(r["ac0_cluster90_upper_haldane_uncond"], 3) if r["ac0_cluster90_upper_haldane_uncond"] is not None else "",
            "target_lr": round(r["target_lr_minus"], 3),
            "native_tier_target_lr": round(r["target_lr_minus"], 3),
            "confirms_target_at_katz_90": bool(r["ac0_katz90_ci"][1] <= r["target_lr_minus"]),
            "confirms_native_tier_at_katz_90": bool(r["ac0_katz90_ci"][1] <= r["target_lr_minus"]),
            "sparse_data_or_audit_note": (
                f"AC=0 spectrum (62 components, 1,000,000 resamples in 100 x 10,000 blocks); "
                f"{r['ac0_boot_missing_b_in_band']:,}/{r['ac0_boot_valid_denom']:,} ({r['ac0_boot_missing_b_pct']:.2f}%) replicates lacked B in band "
                f"(conditionally excluded in cluster_90_bound; unconditional Haldane 95th in sensitivity_calc_ratio)."
                f"{blk_note}{loco_note}{shared_note} Full-sample Katz upper={r['full_katz90_upper']:.3f}."
            ),
        })
    ex_sub = sm["analysis2_bp4_ac0_subgroup_extra"]
    for skey, slbl in [
        ("predictmd_0p169_to_0p4928_earlier_release_neg_B_141P_25B", f"PredictMD_(0.1690,0.4928]_in_EarlierReleaseNegB_{n_p_bm}P_26B"),
        ("predictmd_0p169_to_0p4928_2star_37P_53B", "PredictMD_(0.1690,0.4928]_in_TwoStar_38P_53B"),
    ]:
        d = ex_sub[skey]
        s4_rows.append({
            "tail": "BP4_Subgroup_Sensitivity",
            "interval_type": "Disjoint",
            "interval_or_band": slbl,
            "tier_tested": "BP4_Supporting_0p416",
            "n_pathogenic": d["tp"],
            "n_benign": d["fp"],
            "vus_ac0_in_band": "",
            "point_lr": round(d["lr_point"], 3),
            "katz_90_ci": f"{d['katz90_ci'][0]:.3f}-{d['katz90_ci'][1]:.3f}",
            "koopman_90_ci": "",
            "katz_95_ci": "",
            "cluster_90_bound": "",
            "sensitivity_calc_ratio": "",
            "target_lr": 0.416,
            "native_tier_target_lr": 0.416,
            "confirms_target_at_katz_90": bool(d["katz90_ci"][1] <= 0.41559),
            "confirms_native_tier_at_katz_90": bool(d["katz90_ci"][1] <= 0.41559),
            "sparse_data_or_audit_note": f"Subgroup denominators: {d['n_p']} P / {d['n_b']} B.",
        })
    d4s = sm["analysis2_bp4_sensitivity_d4314g_and_loo"]
    d_loo = d4s["predictmd_mod_loo_2_of_140_vs_26_of_219"]
    d_nd4 = d4s["excl_pAsp4314Gly_n140P_predictmd_0p169_to_0p4928_all"]
    for d, slbl, target_v, note_v in [
        (d_loo, f"PredictMD_API_Moderate_(0.2327,0.3630]_LOO_drop_any_1_of_3P_n{d_loo['n_p']}P", 0.173, f"Exact leave-one-out ({d_loo['tp']}/{d_loo['n_p']} vs {d_loo['fp']}/{d_loo['n_b']}) dropping any 1 of the 3 P alleles (p.His306Arg, p.Thr2745Lys, or incorporation-bias-flagged p.Asp4314Gly SCV001818063.2 yields identical LR- {d_loo['lr_point']:.3f}, 90% CI {d_loo['katz_90_ci'][0]:.3f}-{d_loo['katz_90_ci'][1]:.3f}); Moderate remains unconfirmed."),
        (d_nd4, f"PredictMD_(0.1690,0.4928]_all_excl_pAsp4314Gly_n{d_nd4['n_p']}P", 0.416, f"Incorporation-bias sensitivity excluding p.Asp4314Gly ({d_nd4['tp']}/{d_nd4['n_p']} vs {d_nd4['fp']}/{d_nd4['n_b']})."),
    ]:
        s4_rows.append({
            "tail": "BP4_LOO_and_IncorporationBias_Sens",
            "interval_type": "Disjoint",
            "interval_or_band": slbl,
            "tier_tested": "Sensitivity_check",
            "n_pathogenic": d.get("tp", 2),
            "n_benign": d.get("fp", 26),
            "vus_ac0_in_band": "",
            "point_lr": round(d["lr_point"], 3),
            "katz_90_ci": f"{d['katz_90_ci'][0]:.3f}-{d['katz_90_ci'][1]:.3f}",
            "koopman_90_ci": "",
            "katz_95_ci": "",
            "cluster_90_bound": "",
            "sensitivity_calc_ratio": "",
            "target_lr": target_v,
            "native_tier_target_lr": target_v,
            "confirms_target_at_katz_90": bool(d["katz_90_ci"][1] <= target_v),
            "confirms_native_tier_at_katz_90": bool(d["katz_90_ci"][1] <= target_v),
            "sparse_data_or_audit_note": note_v,
        })
    for r in d4s["excl_pAsp4314Gly_ac0_1m_all_methods"]:
        s4_rows.append({
            "tail": "BP4_LOO_and_IncorporationBias_Sens",
            "interval_type": "Disjoint",
            "interval_or_band": r["interval"],
            "tier_tested": "AC0_excl_pAsp4314Gly_1M_boot",
            "n_pathogenic": r["ac0_p"],
            "n_benign": r["ac0_b"],
            "vus_ac0_in_band": "",
            "point_lr": round(r["ac0_lr_point"], 3),
            "katz_90_ci": f"{r['ac0_katz90_ci'][0]:.3f}-{r['ac0_katz90_ci'][1]:.3f}",
            "koopman_90_ci": _fmt_kp(r.get("ac0_koopman90_ci"), 3),
            "katz_95_ci": "",
            "cluster_90_bound": f"{r['ac0_cluster90_upper_cond_excl']:.3f}",
            "sensitivity_calc_ratio": round(r["ac0_cluster90_upper_haldane_uncond"], 3),
            "target_lr": round(r["target_lr_minus"], 3),
            "native_tier_target_lr": round(r["target_lr_minus"], 3),
            "confirms_target_at_katz_90": bool(r["ac0_katz90_ci"][1] <= r["target_lr_minus"]),
            "confirms_native_tier_at_katz_90": bool(r["ac0_katz90_ci"][1] <= r["target_lr_minus"]),
            "sparse_data_or_audit_note": (
                f"AC=0 excl p.Asp4314Gly ({n_p_ac0 - 1} P / {n_b_ac0} B, 62 components, 1,000,000 resamples); "
                f"{r['ac0_boot_missing_b_pct']:.2f}% empty B cells; 10k-block clearing: "
                f"{r['ac0_blocks_10k_clearing_cond']}/100 cond vs {r['ac0_blocks_10k_clearing_haldane']}/100 Haldane. "
                f"{r['shared_component_note']}"
            ),
        })
    for r in sm["analysis2_local_pp3_band_audits"]:
        t_lbl = "PP3_3pt_Bergquist" if "Bergquist_3pt" in r["band"] else "PP3_Moderate"
        p_note = ""
        if "Bergquist_3pt_cumul" in r["band"]:
            p_note = "Cumulative tail >=0.972 (includes >=0.990 Strong alleles); does not validate local [0.972, 0.990) +3-point tier independently."
        elif "Mod_excl_3pt_disjoint" in r["band"]:
            p_note = f"Residual Moderate band [0.906, 0.972) after splitting off Bergquist +3-pt tier; Katz 90% lower bound {r['katz_90_ci'][0]:.2f} vs 5.79."
        elif "Mod_to_Str" in r["band"]:
            p_note = f"Combined [0.906, 0.990) Moderate band Katz 90% lower bound {r['katz_90_ci'][0]:.2f} vs 5.79."
        s4_rows.append({
            "tail": "PP3_Local_or_Cumulative_Band",
            "interval_type": r["interval_type"],
            "interval_or_band": r["band"],
            "tier_tested": t_lbl,
            "n_pathogenic": r["n_pathogenic"],
            "n_benign": r["n_benign"],
            "vus_ac0_in_band": "",
            "point_lr": round(r["lr_point"], 2) if r["lr_point"] is not None else None,
            "katz_90_ci": f"{r['katz_90_ci'][0]:.2f}-{r['katz_90_ci'][1]:.2f}",
            "koopman_90_ci": _fmt_kp(r.get("koopman_90_ci"), 2),
            "katz_95_ci": f"{r['katz_95_ci'][0]:.2f}-{r['katz_95_ci'][1]:.2f}",
            "cluster_90_bound": "",
            "sensitivity_calc_ratio": "",
            "target_lr": round(r["target_lr"], 3),
            "native_tier_target_lr": round(r["target_lr"], 3),
            "confirms_target_at_katz_90": r["clears_target_katz_90_lo"],
            "confirms_native_tier_at_katz_90": r["clears_target_katz_90_lo"],
            "sparse_data_or_audit_note": p_note,
        })
    for r in sm.get("analysis2_local_pp3_ac0_audits", []):
        s4_rows.append({
            "tail": f"PP3_AC0_Target_Stratum_{n_p_ac0}P_{n_b_ac0}B",
            "interval_type": r["interval_type"],
            "interval_or_band": r["band"],
            "tier_tested": "PP3_Moderate_AC0",
            "n_pathogenic": r["n_pathogenic"],
            "n_benign": r["n_benign"],
            "vus_ac0_in_band": r["n_unresolved_ac0_in_band"],
            "point_lr": round(r["lr_point"], 2),
            "katz_90_ci": f"{r['katz_90_ci'][0]:.2f}-{r['katz_90_ci'][1]:.2f}",
            "koopman_90_ci": _fmt_kp(r.get("koopman_90_ci"), 2),
            "katz_95_ci": f"{r['katz_95_ci'][0]:.2f}-{r['katz_95_ci'][1]:.2f}",
            "cluster_90_bound": f"{r['cluster_boot_100k_5pct_lo_cond']:.2f}",
            "sensitivity_calc_ratio": round(r["cluster_boot_100k_5pct_lo_haldane"], 2),
            "target_lr": round(r["target_lr"], 3),
            "native_tier_target_lr": round(r["target_lr"], 3),
            "confirms_target_at_katz_90": r["clears_target_katz_90_lo"],
            "confirms_native_tier_at_katz_90": r["clears_target_katz_90_lo"],
            "sparse_data_or_audit_note": (
                f"AC=0 stratum ({n_p_ac0} P / {n_b_ac0} B, all 1-star B, {r['n_components']} components, 100,000 cluster resamples); "
                f"AC=0 benign controls in band: {', '.join(r['ac0_benign_in_band'])}; "
                f"cluster 5% lower bound {r['cluster_boot_100k_5pct_lo_cond']:.2f} (Haldane {r['cluster_boot_100k_5pct_lo_haldane']:.2f}; "
                f"{r['cluster_boot_100k_zero_fp_draws']:,} zero-FP draws); LOO drop 1 benign Katz 90% lower {r['loo_drop_1_benign_katz_90_lo']:.2f}; "
                f"genome-wide threshold remains external reference."
            ),
        })
    sa = sm["analysis2_pp3_strong_0p99_lower_bound_audit"]
    n_vus_ac0_ge99 = int(np.sum((vus_2085["ext_alphamissense"].astype(float).to_numpy() >= 0.9900) & vus_ac0))
    s4_rows.append({
        "tail": "PP3_Strong_Tail_Audit",
        "interval_type": "Cumulative",
        "interval_or_band": "AlphaMissense_Strong_(>=0.9900)",
        "tier_tested": "PP3_Strong",
        "n_pathogenic": sa["tp"],
        "n_benign": sa["fp"],
        "vus_ac0_in_band": n_vus_ac0_ge99,
        "point_lr": round(sa["point_lr_plus"], 1),
        "katz_90_ci": f"{sa['katz_90_ci'][0]:.1f}-{sa['katz_90_ci'][1]:.1f}",
        "koopman_90_ci": _fmt_kp(sa.get("koopman_90_ci"), 1),
        "katz_95_ci": f"{sa['katz_95_ci'][0]:.1f}-{sa['katz_95_ci'][1]:.1f}",
        "cluster_90_bound": "",
        "sensitivity_calc_ratio": round(sa["sensitivity_calc_fixed_sens_over_fpr_hi95"], 1),
        "target_lr": sa["target_strong_lr"],
        "native_tier_target_lr": sa["target_strong_lr"],
        "confirms_target_at_katz_90": sa["clears_33p53_katz_90_lo"],
        "confirms_native_tier_at_katz_90": sa["clears_33p53_katz_90_lo"],
        "sparse_data_or_audit_note": sa["sensitivity_calc_note"],
    })
    ts4 = pd.DataFrame(s4_rows)

    # Table S5: Symmetric ClinVar XML Extract Provenance (6 Upper-Tail B/LB + 9 Lower-Tail P/LP).
    upper_lb_xml = json.loads((OUT_DIR / "clinvar_upper_tail_lb_xml_audit_20261207.json").read_text(encoding="utf-8"))["alleles"]
    bp4_xml = json.loads((OUT_DIR / "clinvar_bp4_pathogenic_xml_audit_20261207.json").read_text(encoding="utf-8"))["alleles"]
    s5_rows = []
    for x in upper_lb_xml:
        subs = sorted(set(s["submitter"] for s in x["live_scvs"] if s["submitter"]))
        origs = sorted(set(o for s in x["live_scvs"] for o in s["origins"]))
        codes = sorted(set(c for s in x["live_scvs"] for c in s["acmg_codes"]))
        am_val = round(float(x["alphamissense"]), 4)
        tg = "Upper_Tail_Benign_in_AM_0p906_to_0p9774" if am_val < 0.9774 else "Upper_Tail_Benign_in_AM_ge_0p9774"
        s5_rows.append({
            "tail_group": tg,
            "hgvs_p": x["hgvs_p"],
            "aa_pos": int(x["aa_pos"]),
            "domain": x["fine_domain"],
            "alphamissense": am_val,
            "revel": round(float(x["revel"]), 3) if x["revel"] is not None else None,
            "gnomad_ac": int(x["gnomad_ac"]),
            "live_vcv": x.get("live_vcv_accession_ver") or x["frozen_clinvar_accession"],
            "clinvar_classification": x["live_germline_classification"] or x["frozen_clinvar_clinsig"],
            "review_status": f"{x['live_review_status']} ({x['frozen_clinvar_stars']}-star)",
            "n_scvs": int(x["live_scv_count"]),
            "submitters": "; ".join(subs),
            "acmg_codes_or_origins": f"origins: {','.join(origs) or 'unknown'}" + (f"; codes: {','.join(codes)}" if codes else ""),
            "scv_provenance_audit": "ClinVar XML extract verified reported classification on retrieval date (2026-12-07); third-party per-variant scores (AlphaMissense, REVEL) remain under upstream source licenses.",
        })
    for x in bp4_xml:
        subs = sorted(set(s["submitter"] for s in x["live_scvs"] if s["submitter"]))
        origs = sorted(set(o for s in x["live_scvs"] for o in s["origins"]))
        codes = sorted(set(c for s in x["live_scvs"] for c in s["acmg_codes"]))
        hp = x["hgvs_p"]
        if hp == "p.Thr2745Lys":
            prov = "1 Pathogenic SCV (SCV002559162.1, CHU Lille); archived ClinVar extract contains no supporting narrative or evidence codes (independent evidence unavailable; frozen label retained)."
        elif hp == "p.Asp4314Gly":
            prov = "1 Likely pathogenic SCV (SCV001818063.2, GeneDx); comment cites in silico support without identifying predictor (flagged for possible incorporation bias; exclusion sensitivity in Table S4)."
        elif hp == "p.His306Arg":
            prov = "VCV000030029.48 (2-star P/LP aggregate); 9 archived SCVs across 8 submitter names: 5 P, 1 LP, 2 VUS, 1 not provided; 4 criteria-providing clinical laboratories (SCV001440993.1 [P], SCV001450155.1 [LP], SCV003443445.4 [P], SCV001247023.40 [P]) generate the conflict-free 2-star aggregate while 2 non-criteria OMIM entries, 2 consortium VUS entries, and 1 unclassified entry do not create a criteria-provided conflict; Weedon et al. max LOD 3.6."
        else:
            prov = "ClinVar XML extract verified reported classification on retrieval date (2026-12-07); third-party per-variant scores remain under upstream source licenses."
        s5_rows.append({
            "tail_group": "Lower_Tail_Pathogenic_in_AM_BP4_le_0p6416",
            "hgvs_p": hp,
            "aa_pos": int(x["aa_pos"]),
            "domain": x["fine_domain"],
            "alphamissense": round(float(x["alphamissense"]), 4),
            "revel": round(float(x["revel"]), 3) if x["revel"] is not None else None,
            "gnomad_ac": int(x["gnomad_ac"]),
            "live_vcv": x.get("live_vcv_accession_ver") or x["frozen_clinvar_accession"],
            "clinvar_classification": x["live_germline_classification"] or x["frozen_clinvar_clinsig"],
            "review_status": f"{x['live_review_status']} ({x['frozen_clinvar_stars']}-star)",
            "n_scvs": int(x["live_scv_count"]),
            "submitters": "; ".join(subs),
            "acmg_codes_or_origins": f"origins: {','.join(origs) or 'unknown'}" + (f"; codes: {','.join(codes)}" if codes else ""),
            "scv_provenance_audit": prov,
        })
    ts5 = pd.DataFrame(s5_rows)

    # Table S6: Two-Criterion ACMG/AMP Point-Balance Modeling (Collapsed Uncapped vs Primary Extension-only vs Sensitivity Blanket)
    #           + PP3 Reach (with VUS/Conflicting splits) + 21-Pair Calibrator Discordance Summary on 2,085 Alleles.
    s6_rows = []
    for r in sm["analysis2_acmg_bp4_class_transitions"]:
        ac0_p = r.get("pathogenic_141_ac0_downgraded_to_lb_minus1", 0)
        acgt0_p = r.get("pathogenic_141_ac_gt0_downgraded_to_lb_minus1", 0)
        tot_p = r["pathogenic_141_singleton_downgraded_to_lb_minus1"]
        pm2_acle1_p = r.get("pathogenic_141_singleton_downgraded_pm2_ac_le1", tot_p)
        acgt0_tag = f"{acgt0_p} AC>0 [p.Arg3759His, AC=1]" if acgt0_p > 0 else "0 AC>0"
        vus_split = f"({r.get('vus_ac0_downgraded_vus_only', 0)} VUS + {r.get('vus_ac0_downgraded_conflicting', 0)} Conflicting)"
        pt3_b_tag = (
            f"Optional -3pt <=0.070: {r.get('vus_ac0_bp4_3pt', 0)} AC=0 at net -2 "
            f"({r.get('vus_ac0_bp4_3pt_vus_only', 0)} VUS + {r.get('vus_ac0_bp4_3pt_conflicting', 0)} Conflicting [p.Ile105Thr]), "
            f"other {r.get('vus_ac0_net_minus1_exact', 0)} at net -1 ({r.get('benign_219_bp4_3pt', 0)}/{n_b_bm} B); "
            if r.get("bp4_3pt_cut") else ""
        )
        collapse_note = (
            "Note: PredictMD native Strong/Moderate Plus tiers collapsed to -2 in collapsed_uncapped comparison. "
            if "PredictMD_AM_Collapsed_Uncapped" in r["regime"]
            else ""
        )
        ext_dec = sm["analysis2_bp4_extension_cap_ac0_decomposition"]
        ext_split_note = ""
        if r["policy_mode"] == "extension_only_cap":
            pol2_caveat = "Policy 2 models capping gene-level Moderate calls at -1 while retaining each tool's Supporting cutoff; Table S4 confirms local BP4 <=0.416 across full and AC=0 strata only under strict genome-wide <=0.0990 / <=0.1690 retention (0 above 0.1690). "
            if "PredictMD" in r["regime"]:
                ext_split_note = f"Reduction of {ext_dec['predictmd_total_above_0p099_reduced']} above 0.099 = {ext_dec['gw_sup_0p099_to_0p169_restored_to_minus1']} in (0.099,0.169] + {ext_dec['predictmd_above_0p169_to_0p363']} in (0.169,0.363]. {pol2_caveat}"
            elif "Exact" in r["regime"]:
                ext_split_note = f"Reduction of {ext_dec['exact_total_above_0p099_reduced']} above 0.099 = {ext_dec['gw_sup_0p099_to_0p169_restored_to_minus1']} in (0.099,0.169] + {ext_dec['exact_above_0p169_to_0p3861']} in (0.169,0.3868]. {pol2_caveat}"
            elif "86Cluster" in r["regime"]:
                ext_split_note = f"Reduction of {ext_dec['cluster86_total_above_0p099_reduced']} above 0.099 = {ext_dec['gw_sup_0p099_to_0p169_restored_to_minus1']} in (0.099,0.169] + {ext_dec['cluster86_above_0p169_to_0p2747']} in (0.169,0.2786]. {pol2_caveat}"
        s6_rows.append({
            "axis": "BP4_TwoCriterion_PointBalance",
            "regime": r["regime"],
            "policy_mode": r["policy_mode"],
            "unresolved_flagged_total_2175": r["vus_total_bp4_any"],
            "unresolved_ac0_flagged_1160": r["vus_ac0_bp4_any"],
            "ac0_net_le_minus1": r["vus_ac0_net_le_minus1"],
            "ac0_net_zero": r["vus_ac0_net_zero"],
            "ac0_net_plus1": r["vus_ac0_net_plus1"],
            "ac_gt0_at_le_minus1_of_1015": r["vus_ac_gt0_downgraded_to_lb_minus1"],
            "pp3_ac0_ge_plus6_pts": "",
            "am_switched_2175": "",
            "revel_switched_2175": "",
            "both_switched_2175": "",
            "benchmark_safety_or_context": (
                f"AC=0 <=-1 split {vus_split}; {pt3_b_tag}{collapse_note}{ext_split_note}"
                f"Pathogenic {n_p_bm} flagged: {r['pathogenic_141_bp4_any']} any; "
                f"net <=-1 pt (PM2 AC=0): {ac0_p} AC=0 + {acgt0_tag} (total {tot_p}; PM2 AC<=1: {pm2_acle1_p}); "
                f"Benign recall: {r['benign_219_bp4_any']}/{n_b_bm}"
            ),
        })
    for r in sm["analysis2_acmg_pp3_class_transitions"]:
        pt3_str = (
            f"PP3_+3pt [0.972,0.990): {r.get('vus_all2085_pp3_3pt_only', 0)} all / {r.get('vus_ac0_pp3_3pt_only', 0)} AC=0 "
            f"(>=0.972 AC=0: {r.get('vus_ac0_pp3_3pt_plus', 0)} = {r.get('vus_ac0_pp3_3pt_plus_vus_only', 0)} VUS + {r.get('vus_ac0_pp3_3pt_plus_conflicting', 0)} Conflicting); "
            if r.get("vus_all2085_pp3_3pt_only", 0) > 0 else ""
        )
        str_split = (
            f"({r.get('vus_ac0_pp3_strong_vus_only', 0)} VUS + {r.get('vus_ac0_pp3_strong_conflicting', 0)} Conflicting)"
            if r.get("vus_ac0_pp3_strong", 0) > 0 else ""
        )
        s6_rows.append({
            "axis": "PP3_PointBalance_Yield_AC0_Unresolved",
            "regime": r["regime"],
            "policy_mode": "Assumes_PM2_Sup_plus_1_extra_Moderate_criterion",
            "unresolved_flagged_total_2175": r["vus_all2085_pp3_mod_plus"],
            "unresolved_ac0_flagged_1160": r["vus_ac0_pp3_mod_plus"],
            "ac0_net_le_minus1": "",
            "ac0_net_zero": "",
            "ac0_net_plus1": "",
            "ac_gt0_at_le_minus1_of_1015": "",
            "pp3_ac0_ge_plus6_pts": r["vus_ac0_lp_with_pm2_plus_1mod"],
            "am_switched_2175": "",
            "revel_switched_2175": "",
            "both_switched_2175": "",
            "benchmark_safety_or_context": (
                f"pp3_ac0_ge_plus6_pts counts AC=0 alleles reaching >=+6 pts under PM2_Sup (+1) + PP3 + 1 extra Moderate (+2) "
                f"({r.get('vus_ac0_lp_with_pm2_plus_1mod_vus_only', 0)} VUS + {r.get('vus_ac0_lp_with_pm2_plus_1mod_conflicting', 0)} Conflicting). "
                f"PP3_Sup+: {r['vus_all2085_pp3_sup_plus']} all / {r['vus_ac0_pp3_sup_plus']} AC=0; "
                f"{pt3_str}"
                f"PP3_Strong (+4): {r['vus_all2085_pp3_strong']} all / {r['vus_ac0_pp3_strong']} AC=0 {str_split}; "
                f"LP with +1Mod+1Sup: {r['vus_ac0_lp_with_pm2_plus_1mod_1sup']}; with +1Strong: {r['vus_ac0_lp_with_pm2_plus_1strong']}"
            ),
        })
    # Append complete calibrator-choice comparison summary on 2,085 alleles.
    disc = sm["analysis1_calibrator_moderate_discordance"]
    pd_dir = disc["primary_directional_exact_vs_predictmd"]
    mpl = disc["matched_platt_vs_logit_skewnorm"]
    sm7 = disc["seven_method_gene_level_summary"]
    ex_cl_am = disc["alphamissense_exact_vs_cluster86"]
    ex_cl_rv = disc["revel_exact_vs_cluster86"]
    ex_cl_both = [p["both_n"] for p in sm7["all_21_pairs"] if {p["method_a"], p["method_b"]} == {"acmgscaler_Exact", "acmgscaler_89Cluster"}][0]
    ft5 = disc["five_tier_shared_scale_exact_vs_predictmd"]
    ext_dec_s6 = sm["analysis2_bp4_extension_cap_ac0_decomposition"]
    gw_ac0_le099 = ext_dec_s6["gw_mod_le_0p099_retained"]
    gw_ac0_099_169 = ext_dec_s6["gw_sup_0p099_to_0p169_restored_to_minus1"]
    for lbl, pmode, am_n, rv_n, both_n, ctx in [
        ("Primary published-tool pair: acmgscaler Exact vs PredictMD (PP3 >= Moderate)", "PP3_Moderate_or_higher_reassignment", pd_dir["am_exact_minus_predictmd_n"], pd_dir["revel_exact_minus_predictmd_n"], pd_dir["changed_in_both_am_and_revel"], f"AM Exact {pd_dir['am_exact_mod_plus_2085']} vs PredictMD {pd_dir['am_predictmd_mod_plus_2085']} (+{pd_dir['am_exact_minus_predictmd_n']}, {pd_dir['am_exact_minus_predictmd_ac0_n']} AC=0, VUS-only {pd_dir['am_exact_minus_predictmd_vus_only_1812_n']}, excl benchmark-shared subs {pd_dir['am_exact_minus_predictmd_excl_3_bm_hp_n']}, unique subs {pd_dir['am_exact_minus_predictmd_uniq_sub_n']}, bench {pd_dir['am_extra_band_bench_p']}P/{pd_dir['am_extra_band_bench_b']}B); REVEL Exact {pd_dir['revel_exact_mod_plus_2085']} vs PredictMD {pd_dir['revel_predictmd_mod_plus_2085']} ({pd_dir.get('revel_exact_minus_predictmd_signed_n', pd_dir['revel_exact_minus_predictmd_n']):+d}, {pd_dir['revel_exact_minus_predictmd_ac0_n']} AC=0, bench {pd_dir['revel_extra_band_bench_p']}P/{pd_dir['revel_extra_band_bench_b']}B)."),
        ("Five-tier shared scale: acmgscaler Exact vs PredictMD (any tier change)", "Five_tier_shared_scale_reassignment", ft5["AlphaMissense"]["any_tier_diff_n"], ft5["REVEL"]["any_tier_diff_n"], ft5["both_any_tier_diff_n"], f"5 tiers (BP4>=Mod, BP4 Sup, None, PP3 Sup, PP3>=Mod): AM {ft5['AlphaMissense']['any_tier_diff_n']} ({ft5['AlphaMissense']['any_tier_diff_pct']}%, incl. {ft5['AlphaMissense']['evidence_in_one_only_n']} [{ft5['AlphaMissense']['evidence_in_one_only_pct']}%] evidence in one tool only: {ft5['AlphaMissense']['exact_bp4_sup_vs_pmd_none_n']} Exact BP4 Sup vs None + {ft5['AlphaMissense']['pmd_pp3_sup_vs_exact_none_n']} PredictMD PP3 Sup vs None; {ft5['AlphaMissense']['same_direction_strength_diff_n']} strength shifts; 0 PP3/BP4 flips); REVEL {ft5['REVEL']['any_tier_diff_n']} ({ft5['REVEL']['any_tier_diff_pct']}%, {ft5['REVEL']['evidence_in_one_only_n']} one-only, 0 flips); {ft5['both_any_tier_diff_n']} alleles switch tier in both AM and REVEL. Distinct from 7-method PP3 Moderate span ({sm7['am_any_disagreement']['vus_2085_n']} / {sm7['am_any_disagreement']['vus_2085_pct']}%)."),
        ("Strictly matched estimator contrast: Matched Platt vs Matched Logit-SkewNorm", "PP3_Moderate_or_higher_reassignment", mpl["am"]["vus_2085_n"], mpl["revel"]["vus_2085_n"], mpl["changed_in_both"], f"Same n={n_bm} cohort & prior 0.0441 (1,000 cluster replicates each): AM {mpl['am']['vus_2085_n']} ({mpl['am']['vus_2085_pct']}%) vs REVEL {mpl['revel']['vus_2085_n']} ({mpl['revel']['vus_2085_pct']}%)."),
        ("Resampling-unit and bound-rule contrast: acmgscaler Exact vs acmgscaler 89-Cluster", "PP3_Moderate_or_higher_reassignment", ex_cl_am["vus_2085_n"], ex_cl_rv["vus_2085_n"], ex_cl_both, f"Differs in both resampling unit (variant vs 89-cluster) and bound rule (Conover median CI vs 5th/95th percentile): AM {ex_cl_am['vus_2085_n']} ({ex_cl_am['vus_2085_pct']}%) vs REVEL {ex_cl_rv['vus_2085_n']} ({ex_cl_rv['vus_2085_pct']}%)."),
        ("Any disagreement across all 7 gene-level PP3 Moderate methods", "PP3_Moderate_or_higher_reassignment", sm7["am_any_disagreement"]["vus_2085_n"], sm7["revel_any_disagreement"]["vus_2085_n"], sm7["both_any_disagreement_n"], f"All {n_vus:,} unresolved: AM {sm7['am_any_disagreement']['vus_2085_n']} ({sm7['am_any_disagreement']['vus_2085_pct']}%; excl W=50: {sm7['am_any_disagreement_excl_w50_n']}), REVEL {sm7['revel_any_disagreement']['vus_2085_n']} ({sm7['revel_any_disagreement']['vus_2085_pct']}%). Pure VUS: AM {sm7['am_any_disagreement']['vus_only_1812_n']} ({sm7['am_any_disagreement_vus_only_1812_pct']}%), REVEL {sm7['revel_any_disagreement']['vus_only_1812_n']} ({sm7['revel_any_disagreement_vus_only_1812_pct']}%)."),
        ("Median across all 21 gene-level pairwise contrasts", "PP3_Moderate_or_higher_reassignment", sm7["median_21_pairs_am_n"], sm7["median_21_pairs_revel_n"], "", f"AM median {sm7['median_21_pairs_am_n']} ({sm7['median_21_pairs_am_pct']}%) vs REVEL {sm7['median_21_pairs_revel_n']} ({sm7['median_21_pairs_revel_pct']}%); AM exceeds REVEL in {sm7['n_pairs_am_gt_revel']}/21 pairs (REVEL exceeds AM in {sm7['n_pairs_revel_gt_am']}/21)."),
        ("Including genome-wide thresholds in range", "PP3_Moderate_or_higher_reassignment", sm7["incl_gw_am_n"], sm7["incl_gw_revel_n"], sm7["incl_gw_both_n"], f"AM unchanged at {sm7['incl_gw_am_n']} ({100.0*sm7['incl_gw_am_n']/n_vus:.1f}%); REVEL widens to {sm7['incl_gw_revel_n']} ({100.0*sm7['incl_gw_revel_n']/n_vus:.1f}%) when GW 0.7730 is included."),
        ("Including raw-scale SkewNorm fit in gene-level range", "PP3_Moderate_or_higher_reassignment", sm7["incl_raw_skew_am_n"], sm7["incl_raw_skew_revel_n"], sm7["incl_raw_skew_both_n"], f"Model-dependence sensitivity: AM raw SkewNorm widens range to {sm7['incl_raw_skew_am_n']} ({100.0*sm7['incl_raw_skew_am_n']/n_vus:.1f}%); REVEL is {sm7['incl_raw_skew_revel_n']} ({100.0*sm7['incl_raw_skew_revel_n']/n_vus:.1f}%)."),
    ]:
        s6_rows.append({
            "axis": f"Calibrator_PP3_Moderate_Discordance_{n_vus}",
            "regime": lbl,
            "policy_mode": pmode,
            "unresolved_flagged_total_2175": "",
            "unresolved_ac0_flagged_1160": "",
            "ac0_net_le_minus1": "",
            "ac0_net_zero": "",
            "ac0_net_plus1": "",
            "ac_gt0_at_le_minus1_of_1015": "",
            "pp3_ac0_ge_plus6_pts": "",
            "am_switched_2175": am_n,
            "revel_switched_2175": rv_n,
            "both_switched_2175": both_n,
            "benchmark_safety_or_context": f"Columns show AM switches / REVEL switches / Changed-with-both on n={n_vus:,} unresolved alleles. {ctx}",
        })
    # Dedicated rows for Policy 2 modeling scenario incremental AC=0 Net 0 shifts vs genome-wide <=0.169.
    for tool_lbl, extra_n, cut_hi in [
        ("AlphaMissense PredictMD Policy 2 scenario vs GW <=0.169", ext_dec_s6["policy2_extra_bp4_sup_net0_predictmd_vs_gw"], "0.4928"),
        ("AlphaMissense acmgscaler Exact Policy 2 scenario vs GW <=0.169", ext_dec_s6["policy2_extra_bp4_sup_net0_exact_vs_gw"], f"{am_ex_bp4_sup:.4f}"),
        ("AlphaMissense acmgscaler 89-Cluster Policy 2 scenario vs GW <=0.169", ext_dec_s6["policy2_extra_bp4_sup_net0_cluster86_vs_gw"], f"{am_cl_bp4_sup:.4f}"),
    ]:
        tot_n0 = gw_ac0_099_169 + extra_n
        tot_p1 = n_vus_ac0 - gw_ac0_le099 - tot_n0
        s6_rows.append({
            "axis": "Policy2_Extra_AC0_Net0_vs_GW_0p169",
            "regime": tool_lbl,
            "policy_mode": "Policy2_modeling_scenario_extra_AC0_Net0",
            "unresolved_flagged_total_2175": "",
            "unresolved_ac0_flagged_1160": extra_n,
            "ac0_net_le_minus1": gw_ac0_le099,
            "ac0_net_zero": tot_n0,
            "ac0_net_plus1": tot_p1,
            "ac_gt0_at_le_minus1_of_1015": "",
            "pp3_ac0_ge_plus6_pts": "",
            "am_switched_2175": "",
            "revel_switched_2175": "",
            "both_switched_2175": "",
            "benchmark_safety_or_context": (
                f"Incremental AC=0 Net 0 alleles above GW <=0.169 ({gw_ac0_099_169} Net 0): +{extra_n} alleles in (0.1690, {cut_hi}] "
                f"(total Policy 2 partition: {gw_ac0_le099} Net -1 / {tot_n0} Net 0 / {tot_p1} Net +1 = {n_vus_ac0:,} AC=0). "
                "Modeling scenario only; local AC=0 BP4 support is confirmed only at GW <=0.1690."
            ),
        })
    ts6 = pd.DataFrame(s6_rows)

    # Table S7: gnomAD v2.1.1 / v3.1.2 Overlap Proxy Summary, Subgroup Performance, and 5 Paired 10,000-Resample AUROC Contrasts.
    la3 = sm["analysis3_gnomad_v2v3_benign_leakage_audit"]
    n_b_r23_s7 = la3["benign_219_in_gnomad_v2_or_v3"]
    n_b_r2_s7 = la3["benign_219_in_gnomad_v2_1"]
    n_b_r3_s7 = la3["benign_219_in_gnomad_v3_1"]
    n_b_abs_s7 = la3["benign_219_absent_gnomad_v2_and_v3"]
    n_b_v4only_s7 = la3["benign_219_in_gnomad_v4_only_not_v2v3"]
    n_b_allabs_s7 = la3["benign_219_absent_all_gnomad"]
    s7_rows = []
    for tn, sd in la3["subgroup_performance"].items():
        for skey, slbl in [
            ("all_n360", f"All benchmark ({n_p_bm} P vs {n_b_bm} B)"),
            ("v2v3_absent_benign", f"Absent from queried gnomAD v2.1/v3.1 releases ({n_p_bm} P vs {n_b_abs_s7} B)"),
            ("all_releases_absent_benign", f"Absent from all queried gnomAD v2.1/v3.1/v4.1 releases ({n_p_bm} P vs {n_b_allabs_s7} B)"),
            ("v4_only_novel_benign", f"Present only in gnomAD v4.1 ({n_p_bm} P vs {n_b_v4only_s7} B)"),
            ("gnomad_v4_ac0", f"gnomAD v4.1 AC=0 stratum ({n_p_ac0} P vs {n_b_ac0} B)"),
        ]:
            d = sd[skey]
            s7_rows.append({
                "section": "Subgroup_AUROC",
                "predictor_or_contrast": tn,
                "stratum": slbl,
                "n_pathogenic": d["n_p"],
                "n_benign": d["n_b"],
                "auroc_or_diff": round(d["auroc"], 4),
                "ci95_or_am_bp4_0p169": round(d["am_bp4_recall_0p169"], 3) if d["am_bp4_recall_0p169"] is not None else "",
                "am_bp4_recall_0p4928": round(d["am_bp4_recall_0p4928"], 3) if d["am_bp4_recall_0p4928"] is not None else "",
                "note": f"{n_b_r23_s7}/{n_b_bm} ({100.0*n_b_r23_s7/n_b_bm:.1f}%) benigns appear in gnomAD v2.1 ({n_b_r2_s7}) or v3.1 ({n_b_r3_s7}), a proxy for possible training-era overlap; {n_b_abs_s7}/{n_b_bm} ({100.0*n_b_abs_s7/n_b_bm:.1f}%) are absent from those queried releases.",
            })
    for cr in sm["analysis6_table1_high_spec_and_loco_15aa"]["paired_auroc_contrasts_10k"]:
        s7_rows.append({
            "section": "Paired_10k_Cluster_Bootstrap_AUROC_Contrast",
            "predictor_or_contrast": cr["comparison"],
            "stratum": f"AUROC A={cr['auroc_a']:.4f} vs B={cr['auroc_b']:.4f} ({cr['n_components']} components)",
            "n_pathogenic": cr["n_p"],
            "n_benign": cr["n_b"],
            "auroc_or_diff": round(cr["diff_a_minus_b"], 4),
            "ci95_or_am_bp4_0p169": f"{cr['ci95_cluster_boot'][0]:+.4f} to {cr['ci95_cluster_boot'][1]:+.4f}",
            "am_bp4_recall_0p4928": "",
            "note": f"10,000 paired cluster resamples of represented spatial components (valid={cr['n_boot_valid']}); conditions on observed fits (including OOF LOCO scores).",
        })
    ts7 = pd.DataFrame(s7_rows)

    # Table S8: Domain-Stratified Error Architecture (recomputed live on repaired n=368), Low-vs-High REVEL Drivers,
    #           89-Component Bridging Provenance, and LOCO vs gnomAD v4.1.1 RMC.
    from scipy import stats as _sp_stats
    from sklearn.metrics import roc_auc_score as _roc_auc
    s18b = pd.read_csv(_resolve_in(IN_DIR, "Table_S18B_v6_LOCO_vs_gnomAD_v411_RMC_MPC.csv"))
    a6 = sm["analysis6_table1_high_spec_and_loco_15aa"]
    dm_map = {x["domain"]: x for x in a6["domain_miss_numerators"]}
    dom_labels_6 = [
        ("Tail", "Tail (1-200, 406-1,373)"),
        ("Dimerization", "Dimerization (201-405)"),
        ("Linker", "Linker (1,374-1,867)"),
        ("Motor_AAA", "AAA Motor Ring (1,868-4,221 excl. stalk)"),
        ("Stalk_MTBD", "Stalk, MTBD & Buttress"),
        ("C_Terminal", "C-Terminal (4,222-4,646)"),
    ]
    s8_rows = []
    for mkey, rlbl in dom_labels_6:
        dm_df = bm[bm["major_region"].astype(str) == mkey]
        dp_df = dm_df[dm_df["label_clinvar_1star"] == 1]
        db_df = dm_df[dm_df["label_clinvar_1star"] == 0]
        dm = dm_map.get(mkey, {})
        np_d, nb_d = int(len(dp_df)), int(len(db_df))
        y_d = dm_df["label_clinvar_1star"].astype(int).to_numpy()
        am_auc_d = float(_roc_auc(y_d, dm_df["ext_alphamissense"].astype(float).to_numpy()))
        rv_auc_d = float(_roc_auc(y_d, dm_df["ext_revel"].astype(float).to_numpy()))
        med_rv_p = round(float(dp_df["ext_revel"].astype(float).median()), 4)
        b_mpc_n = int((db_df["ext_mpc"].astype(float) >= 1.8280).sum())
        gw_rev_m = dm.get("gw_revel_misses_lt_0p773", int((dp_df["ext_revel"] < 0.7730).sum()))
        pmd_rev_m = dm.get("predictmd_revel_misses_lt_0p4899", "")
        pmd_rev_fp = dm.get("predictmd_revel_fp_ge_0p490", 0)
        gw_am_m = dm.get("gw_am_misses_lt_0p906", "")
        gw_am_fp = dm.get("gw_am_fp_ge_0p906", int((db_df["ext_alphamissense"] >= 0.9060).sum()))
        small_n_note = f" (small n={np_d} P; interpret as raw counts rather than percentages)" if np_d <= 2 else ""
        s8_rows.append({
            "section": "Domain_Error_Architecture",
            "item": rlbl,
            "n_pathogenic": np_d,
            "n_benign": nb_d,
            "metric_1": f"AM AUROC={am_auc_d:.4f}; GW AM misses={gw_am_m}/{np_d}; GW AM FP={gw_am_fp}/{nb_d}",
            "metric_2": f"REVEL AUROC={rv_auc_d:.4f}; GW REVEL misses={gw_rev_m}/{np_d}; PredictMD REVEL misses={pmd_rev_m}/{np_d}; PredictMD REVEL FP={pmd_rev_fp}/{nb_d}",
            "detail": (
                f"median_revel_pathogenic={med_rv_p}; b_mpc_ge_1p828_n={b_mpc_n}{small_n_note}"
            ),
        })
    bm_p_all = bm[bm["label_clinvar_1star"] == 1].copy()
    p_low_rv = bm_p_all[bm_p_all["ext_revel"].astype(float) < 0.7730]
    p_hi_rv = bm_p_all[bm_p_all["ext_revel"].astype(float) >= 0.7730]
    n_low_rv, n_hi_rv = int(len(p_low_rv)), int(len(p_hi_rv))
    # Domain contrast (TDS vs AAA)
    tds_p = bm_p_all[bm_p_all["major_region"].isin(["Tail", "Dimerization", "Stalk_MTBD"])]
    aaa_p = bm_p_all[bm_p_all["major_region"] == "Motor_AAA"]
    tds_lo = int((tds_p["ext_revel"] < 0.7730).sum())
    aaa_lo = int((aaa_p["ext_revel"] < 0.7730).sum())
    _, p_dom_rv = _sp_stats.fisher_exact([[tds_lo, len(tds_p) - tds_lo], [aaa_lo, len(aaa_p) - aaa_lo]])
    s8_rows.append({
        "section": f"Low_vs_High_REVEL_Pathogenic_n{n_low_rv}_vs_n{n_hi_rv}",
        "item": "Domain: Tail+Dimer+Stalk vs AAA Ring (<0.773 fraction)",
        "n_pathogenic": n_p_bm,
        "n_benign": 0,
        "metric_1": f"low_med={tds_lo}/{len(tds_p)} ({100.0*tds_lo/len(tds_p):.1f}%) TDS",
        "metric_2": f"high_med={aaa_lo}/{len(aaa_p)} ({100.0*aaa_lo/len(aaa_p):.1f}%) AAA",
        "detail": f"p_value={p_dom_rv:.4g}",
    })
    for feat_clean, col_f in [
        ("Ortholog/paralog sequence conservation", "s3_conservation_gate"),
        ("3D hydrophobic core burial", "s1_burial_packing_3d"),
        ("Coiled-coil heptad periodicity", "s2_coiled_coil_heptad"),
        ("31-codon LOCO CpG depletion", "s2_1_loco_oe_depletion"),
        ("AlphaMissense score", "ext_alphamissense"),
        ("BayesDel-noAF score", "ext_bayesdel_noaf"),
        ("ESM1b score", "ext_esm1b_raw"),
        ("MPC score", "ext_mpc"),
    ]:
        v_lo = p_low_rv[col_f].dropna().astype(float).to_numpy()
        v_hi = p_hi_rv[col_f].dropna().astype(float).to_numpy()
        _, pv = _sp_stats.mannwhitneyu(v_lo, v_hi, alternative="two-sided")
        s8_rows.append({
            "section": f"Low_vs_High_REVEL_Pathogenic_n{n_low_rv}_vs_n{n_hi_rv}",
            "item": feat_clean,
            "n_pathogenic": n_p_bm,
            "n_benign": 0,
            "metric_1": f"low_med={np.median(v_lo):.4f} (IQR {np.percentile(v_lo,25):.4f}-{np.percentile(v_lo,75):.4f})",
            "metric_2": f"high_med={np.median(v_hi):.4f} (IQR {np.percentile(v_hi,25):.4f}-{np.percentile(v_hi,75):.4f})",
            "detail": f"p_value={pv:.4g}",
        })
    n15 = a6["n_strict_union_15aa_clusters"]
    n30 = a6["n_strict_union_30aa_clusters"]
    cp_a = a6["component_provenance_audit"]
    f1w = a6["fig1_window_audit"]
    csz = cp_a["component_size_min_median_max_singletons"]
    top2_sp = cp_a["largest_percolation_spans_top2"]
    fb_cnts = "/".join(str(cp_a["fold_benign_counts"][str(k)]) for k in range(5))
    n_comp_s8 = cp_a["frozen_bridged_components_on_360"]
    n_tot_c_s8 = cp_a["frozen_total_components_on_2884"]
    n_lab_s8 = cp_a["n_labeled_alleles_in_master"]
    s8_rows.append({
        "section": "Component_Bridging_and_LOCO_Coarser_CV",
        "item": f"Spatial clustering provenance & AlphaMissense + LOCO CV ({n_comp_s8} bridged vs {n15} union-15aa vs {n30} union-30aa)",
        "n_pathogenic": n_p_bm,
        "n_benign": n_b_bm,
        "metric_1": f"{n_comp_s8}cl_AUROC={a6['am_loco_oof_auroc_86clusters_5aa']:.4f}; union15AA={a6['am_loco_oof_auroc_strict_union_15aa_clusters']:.4f}; union30AA={a6['am_loco_oof_auroc_strict_union_30aa_clusters']:.4f}",
        "metric_2": f"ARI_{n_lab_s8}={cp_a['exact_reconstruction_ari_2884']:.4f}, ARI_{n_bm}={cp_a['exact_reconstruction_ari_360']:.4f} ({n_tot_c_s8}/{n_comp_s8} exact vs {cp_a['contrast_all_annotated_aa_components_360']}/{cp_a['contrast_all_annotated_aa_ari_360']:.4f} all-aa, {cp_a['contrast_missense_only_aa_components_360']}/{cp_a['contrast_missense_only_aa_ari_360']:.4f} missense-only); seq-only 5/15/30aa={cp_a['seq_only_5aa_on_360']}/{cp_a['seq_only_15aa_on_360']}/{cp_a['seq_only_30aa_on_360']}; direct <=5aa splits={cp_a['direct_le5aa_splits_across_5folds']}",
        "detail": (
            f"{cp_a['formation_rule']} Component sizes range {csz['min']}-{csz['max']} (median {csz['median']:.0f}, {csz['n_singletons']} singletons); "
            f"single-linkage chaining spans up to {top2_sp[0]['span_aa']} residues (aa {top2_sp[0]['aa_min']}-{top2_sp[0]['aa_max']}, {top2_sp[0]['n_alleles']} alleles) "
            f"and {top2_sp[1]['span_aa']} residues (aa {top2_sp[1]['aa_min']}-{top2_sp[1]['aa_max']}, {top2_sp[1]['n_alleles']} alleles); fold benign counts {fb_cnts}. "
            f"Concrete stop_gained bridge: {cp_a['concrete_stop_gained_bridge_example']['stop_gained_variant']} "
            f"joins {cp_a['concrete_stop_gained_bridge_example']['missense_variant']} across {cp_a['concrete_stop_gained_bridge_example']['genomic_distance_bp']} bp "
            f"({cp_a['concrete_stop_gained_bridge_example']['residue_distance_aa']} aa, {cp_a['concrete_stop_gained_bridge_example']['component_id']}). "
            f"Figure 1B 25-observed-position rolling window: {f1w['n_full_25pos_windows']} windows spanning {f1w['span_min_aa']}-{f1w['span_max_aa']} aa (median {f1w['span_median_aa']:.0f}). "
            f"LOCO vs RMC rho={f1w['loco_vs_rmc_rho_360']:.4f} on n={n_bm} controls."
        ),
    })
    for _, r in s18b.iterrows():
        s8_rows.append({
            "section": "LOCO_vs_gnomAD_v411_RMC_Intervals",
            "item": str(r.iloc[0]),
            "n_pathogenic": "",
            "n_benign": "",
            "metric_1": str(r.iloc[1]) if len(r) > 1 else "",
            "metric_2": str(r.iloc[2]) if len(r) > 2 else "",
            "detail": str(r.iloc[3]) if len(r) > 3 and pd.notna(r.iloc[3]) else "",
        })
    ts8 = pd.DataFrame(s8_rows)

    # Table S9: Bootstrap Uncertainty, Sample-Size Learning Curve, OOF Platt Recalibration & Circularity/Spectrum Sensitivities
    legacy_pat = re.compile(r"Compact|Track\s*1A|Track1A|GNM|\bM[0-3](?:_|B|\b)|\bS[1-3]_|3-tool|3-Tool|Three-Tool", flags=re.I)
    s15a = pd.read_csv(_resolve_in(IN_DIR, "Table_S15A_v6_Cutoff_Bootstrap500_and_EB_Shrinkage.csv"))
    s15b = pd.read_csv(_resolve_in(IN_DIR, "Table_S15B_v6_SampleSize_Learning_Curve.csv"))
    s12c = pd.read_csv(_resolve_in(IN_DIR, "Table_S12C_v5_Nested_Spectrum_Circularity_Sensitivities.csv"))
    s9_rows = []
    def _clean_legacy_refs(txt: str) -> str:
        txt = txt.replace("Table_S12B_S16C", "Tables S4 and S5")
        txt = txt.replace("Table S12B and Table S16C", "Tables S4 and S5")
        txt = txt.replace("Table S12B", "Table S4")
        txt = txt.replace("Table S16C", "Table S5")
        txt = txt.replace("adopted_clinical_bp4_sup", "modeled_bp4_sup_ceiling")
        txt = txt.replace("ADOPTED_safe_GW_BP4_le_0p1690", "GW_reference_BP4_le_0p1690")
        txt = txt.replace("ADOPTED safe GW BP4 <=0.1690", "GW reference BP4 ceiling <=0.1690")
        txt = txt.replace("ADOPTED_safe_GW", "GW_reference_ceiling")
        txt = txt.replace("Operational_DYNC1H1_BP4_Supporting_see_Tables S4 and S5", "Empirical_W50_BP4_Supporting_model_scenario_see_Tables_S4_and_S5")
        txt = txt.replace("Adopted fixed genome-wide safe BP4 guardrail", "Modeled fixed genome-wide BP4 ceiling")
        txt = txt.replace("Adopted clinical guardrail retains", "Modeled reference ceiling retains")
        txt = txt.replace("Pre-specified clinical guardrail:", "Modeled reference ceiling:")
        txt = txt.replace("NOT adopted", "not retained in reference ceiling")
        txt = txt.replace("adopted safe genome-wide BP4", "reference genome-wide BP4 ceiling")
        return txt

    for _, r in s15a.iterrows():
        if legacy_pat.search(str(r.iloc[0])):
            continue
        summary_txt = _clean_legacy_refs("; ".join(f"{c}={r[c]}" for c in s15a.columns[1:] if pd.notna(r[c])))
        s9_rows.append({
            "section": "Outer_500_Bootstrap_W50_and_EB_Shrinkage_n360_Ref",
            "predictor_or_stratum": str(r.iloc[0]),
            "summary": summary_txt,
        })
    for _, r in s15b.iterrows():
        row_str = " ".join(str(x) for x in r.values)
        if legacy_pat.search(row_str):
            continue
        s9_rows.append({
            "section": "Fixed_W50_SampleSize_Learning_Curve_n360_to_1500",
            "predictor_or_stratum": f"{r.iloc[0]}_{r.iloc[1]}_n={r.iloc[2]}",
            "summary": _clean_legacy_refs("; ".join(f"{c}={r[c]}" for c in s15b.columns[3:] if pd.notna(r[c]))),
        })
    for _, r in s12c.iterrows():
        sec = str(r.iloc[0])
        row_str = " ".join(str(x) for x in r.values)
        if any(k in sec.lower() for k in ["prior", "ablation", "loco_proxy", "component attribution", "intronic, gnm"]):
            continue
        if legacy_pat.search(row_str):
            continue
        raw_sum = _clean_legacy_refs("; ".join(f"{c}={r[c]}" for c in s12c.columns[3:] if pd.notna(r[c])))
        if sec == "Nested 5-Fold OOF" and "91/141" in raw_sum:
            raw_sum = "[Historical n=360 evidence-tier OOF calibration endpoint (91/2), distinct from Table S20 specificity operating-threshold OOF] " + raw_sum
        s9_rows.append({
            "section": f"Spectrum_Circularity_{sec}_n360_Ref",
            "predictor_or_stratum": _clean_legacy_refs(f"{r.iloc[1]} | {r.iloc[2]}" if len(r) > 2 else sec),
            "summary": raw_sum,
        })
    # Append internal 5-fold OOF Platt BP4 recalibration and q99 operating-rule specificity summary.
    oof_p = a6["oof_platt_bp4_internal_validation"]
    oof_d = a6["oof99_discretization_audit"]
    s9_rows.append({
        "section": "Internal_5Fold_OOF_Platt_BP4_Recalibration",
        "predictor_or_stratum": "AlphaMissense Platt BP4 Moderate/Supporting (1,000 cluster resamples/fold)",
        "summary": (
            f"Training-fold BP4 Moderate cutoffs ranged {oof_p['bp4_mod_cut_range'][0]:.4f}-{oof_p['bp4_mod_cut_range'][1]:.4f}, "
            f"capturing {oof_p['heldout_bp4_mod_p']} P and {oof_p['heldout_bp4_mod_b']} B in held-out folds "
            f"(BP4 Supporting: {oof_p['heldout_bp4_sup_p']} P and {oof_p['heldout_bp4_sup_b']} B); internal validation only."
        ),
    })
    s9_rows.append({
        "section": "Operating_Threshold_Discretization_and_20x5_CV",
        "predictor_or_stratum": "Integer-floor (1 train FP/fold) vs continuous q99 (2 train FP/fold) operating rules",
        "summary": (
            f"AM 5-fold q99: {oof_d['AlphaMissense']['fixed_5fold_continuous_q99']['tp']} TP/{oof_d['AlphaMissense']['fixed_5fold_continuous_q99']['fp']} FP "
            f"(sens {100*oof_d['AlphaMissense']['fixed_5fold_continuous_q99']['sens']:.1f}%, spec {100*oof_d['AlphaMissense']['fixed_5fold_continuous_q99']['spec']:.1f}%, PPV {100*oof_d['AlphaMissense']['fixed_5fold_continuous_q99']['ppv_prior_0p0441']:.1f}%); "
            f"20x5 q99 mean spec AM {100*oof_d['AlphaMissense']['repeated_20x5_q99']['spec_mean']:.2f}% vs REVEL {100*oof_d['REVEL']['repeated_20x5_q99']['spec_mean']:.2f}% (different operating rule than integer floor)."
        ),
    })
    bi361 = a6["benchmark_inclusion_and_n361_sensitivity"]
    vr = bi361["v9_5_0_restoration_summary"]
    s9_rows.append({
        "section": "Benchmark_Inclusion_and_v9_5_0_Restoration_Audit",
        "predictor_or_stratum": f"{n_bm} alleles ({bi361['n_unique_amino_acid_substitutions']} unique substitutions; p.Phe623Leu x2) after restoring 250 exons 11/46-48 small variants",
        "summary": (
            f"{vr['provenance_note']} Restored >=1-star P/LP ({', '.join(vr['restored_plp'])}) and B/LB ({', '.join(vr['restored_blb'])}) expand the primary benchmark to "
            f"n={n_bm} ({n_p_bm} P / {n_b_bm} B, {vr['n_components']} bridged components) and move p.Tyr970Cys into the primary benchmark (leaving 3 >5-residue disjoint Hoang constructs). "
            f"8/9 unlabeled homozygotes (all PASS) are nested within the {n_vus:,} unresolved missense set (only non-PASS p.Glu188Asp lies outside); "
            f"{len(bi361['vus_2085_sharing_benchmark_hgvs_p'])} of {n_vus:,} unresolved alleles share amino-acid substitutions with benchmark alleles ({', '.join(bi361['vus_2085_sharing_benchmark_hgvs_p'])})."
        ),
    })
    psr = a6["oof_proper_scoring_rules_5fold"]
    for t_ps in ["AlphaMissense", "REVEL"]:
        rp = psr[t_ps]
        s9_rows.append({
            "section": "Internal_5Fold_OOF_Proper_Scoring_Rules",
            "predictor_or_stratum": f"{t_ps} 5-fold grouped OOF Brier score, log-loss, and calibration slope (training-only 512-pt isotonic grid; n={n_bm})",
            "summary": (
                f"Matched Platt: Brier {rp['Matched_Platt']['oof_brier']:.4f}, log-loss {rp['Matched_Platt']['oof_log_loss']:.4f}, cal slope {rp['Matched_Platt']['oof_cal_slope']:.3f}; "
                f"Matched Logit-SkewNorm: Brier {rp['Matched_Logit_SkewNorm']['oof_brier']:.4f}, log-loss {rp['Matched_Logit_SkewNorm']['oof_log_loss']:.4f}, cal slope {rp['Matched_Logit_SkewNorm']['oof_cal_slope']:.3f}; "
                f"Raw-SkewNorm: Brier {rp['Raw_SkewNorm']['oof_brier']:.4f}, log-loss {rp['Raw_SkewNorm']['oof_log_loss']:.4f}, cal slope {rp['Raw_SkewNorm']['oof_cal_slope']:.3f} (evaluated at internal training-fold prevalence {n_p_bm}/{n_bm} ~{100.0*n_p_bm/n_bm:.1f}%, not clinical prior 4.41%)."
            ),
        })
    c360 = a6.get("circularity_360_provenance_audit", {})
    if c360:
        s9_rows.append({
            "section": "Circularity_Control_Provenance_Audit",
            "predictor_or_stratum": f"Per-control ClinVar SCV provenance file (clinvar_360_circularity_provenance.csv; n={n_bm})",
            "summary": (
                f"Without recorded computational citation: n={c360['n_no_recorded_insilico']} ({c360['n_no_recorded_insilico_p']} P / {c360['n_no_recorded_insilico_b']} B; "
                f"AM AUROC {c360['n225_am_auroc']:.4f}, REVEL {c360['n225_revel_auroc']:.4f}; absence of citation reflects automated SCV text search scope); "
                f"Benign plus functional/segregation/de-novo pathogenic: n={c360['n_alt_evidence_p_vs_all_b']} ({c360['n_alt_evidence_p']} P / {c360['n_alt_evidence_b']} B; "
                f"AM AUROC {c360['n316_am_auroc']:.4f}, REVEL {c360['n316_revel_auroc']:.4f}). Full per-control inclusion/exclusion list archived in Zenodo companion archive."
            ),
        })
    ts9 = pd.DataFrame(s9_rows)

    # Table S10: Hoang 2017 Recombinant Human Motility Validation (strictly split by benchmark overlap;
    # exact programmatic Pejaver W=50 and GW Safe tiers matching Table 2.
    s11_raw = pd.read_csv(_resolve_in(IN_DIR, "Table_S11_Hoang2017_SingleMolecule_Validation.csv"))
    ts10 = s11_raw[[
        "hgvs_p", "short", "aa_pos", "clin_group", "domain", "assay_category",
        "severity_class", "benchmark_membership", "min_dist_to_benchmark_aa",
        "clinvar_hoang_evidence_status", "processive_frequency", "run_length",
        "velocity", "ext_alphamissense",
        "ext_revel", "ext_bayesdel_noaf", "ext_mpc",
    ]].copy()
    for c in ["ext_alphamissense", "ext_revel", "ext_bayesdel_noaf", "ext_mpc"]:
        ts10[c] = ts10[c].apply(lambda x: _round_opt(x, 4) if pd.notna(x) else None)

    def _am_w50_tier(v) -> str:
        if pd.isna(v):
            return ""
        fv = float(v)
        if fv >= 0.9774:
            return "PP3_Moderate"
        if fv >= 0.9324:
            return "PP3_Supporting"
        if fv <= 0.0990:
            return "BP4_Moderate"
        if fv <= 0.3550:
            return "BP4_Supporting"
        return "Indeterminate"

    def _am_gw_tier(v) -> str:
        if pd.isna(v):
            return ""
        fv = float(v)
        if fv >= 0.9900:
            return "PP3_Strong"
        if fv >= 0.9720:
            return "PP3_3pt_Bergquist"
        if fv >= 0.9060:
            return "PP3_Moderate"
        if fv >= 0.7920:
            return "PP3_Supporting"
        if fv <= 0.0990:
            return "BP4_Moderate"
        if fv <= 0.1690:
            return "BP4_Supporting"
        return "Indeterminate"

    ts10.insert(14, "alphamissense_pejaver_w50_tier", ts10["ext_alphamissense"].apply(_am_w50_tier))
    ts10.insert(15, "alphamissense_gw_safe_tier", ts10["ext_alphamissense"].apply(_am_gw_tier))

    # Table S11: Marzo 2019 Yeast DYN1 Validation (all 17 documented; cleaned n=14 flag and structure atom source).
    s17_raw = pd.read_csv(_resolve_in(IN_DIR, "Table_S17_v6_Marzo2019_Yeast_Dynein_Validation.csv"))
    s2c_raw = pd.read_csv(_resolve_in(IN_DIR, "Table_S2C_Native_Experimental_Contacts_Provenance.csv")).drop_duplicates("aa_pos").set_index("aa_pos")
    ts11 = s17_raw[[
        "human_hgvs_p", "aa_pos", "yeast_dyn1_mutant", "domain", "marzo_clinical_group",
        "marzo_cdd_score", "marzo_severity_band", "in_hoang_2017", "benchmark_membership",
        "clinvar_clinsig", "gnomad_ac", "wt_residue_identical", "AlphaMissense",
        "REVEL", "BayesDel_noAF", "MPC", "pole_3d_score", "note",
    ]].copy()
    for c in ["marzo_cdd_score", "AlphaMissense", "REVEL", "BayesDel_noAF", "MPC", "pole_3d_score"]:
        ts11[c] = ts11[c].apply(lambda x: _round_opt(x, 4) if pd.notna(x) else None)
    ts11["d_nucleotide_mg_native_A"] = [_round_opt(s2c_raw.loc[a, "d_nucleotide_mg_native_A"], 3) if a in s2c_raw.index else None for a in ts11["aa_pos"]]
    ts11["delta_phi_opening_A"] = [_round_opt(s2c_raw.loc[a, "delta_phi_opening_A"], 3) if a in s2c_raw.index else None for a in ts11["aa_pos"]]
    ts11["opening_atom_source"] = [str(s2c_raw.loc[a, "delta_phi_opening_source"]) if a in s2c_raw.index else "" for a in ts11["aa_pos"]]
    ts11["included_in_cleaned_n14"] = (
        s17_raw["mutant_residue_matched_nonbenign_n15"].astype(str).str.lower().isin(["true", "1", "yes"])
        & (s17_raw["human_hgvs_p"] != "p.Val2734Met")
    )
    # Exact amino-acid substitution vs nucleotide allele benchmark matching and symmetric >5-residue disjoint partition.
    ts11_dmin = [int(np.min(np.abs(bm_aa_arr - int(a)))) for a in ts11["aa_pos"].astype(int)]
    ts11.insert(9, "nearest_benchmark_aa_dist", ts11_dmin)
    ts11.insert(10, "benchmark_nucleotide_allele_match", [
        "c.2019G>T (1-star LP, V3COMP_0030; alternate c.2019G>C is 0-star VUS)"
        if str(hp11) == "p.Trp673Cys"
        else ("; ".join(sorted(bm.loc[bm["hgvs_p"].astype(str) == str(hp11), "hgvs_c"].astype(str).tolist())) if str(hp11) in bm_hp_set else "None")
        for hp11 in ts11["human_hgvs_p"]
    ])
    new_bm_status = []
    for _, r11 in ts11.iterrows():
        hp11 = str(r11["human_hgvs_p"])
        d11 = int(r11["nearest_benchmark_aa_dist"])
        if hp11 == "p.Val236Ile":
            new_bm_status.append("Benign_Control_0 (>=1-star B/LB)")
        elif hp11 == "p.Trp673Cys":
            new_bm_status.append("In_Benchmark_by_Substitution (>=1-star LP c.2019G>T)")
        elif hp11 in bm_hp_set:
            new_bm_status.append("In_Benchmark (>=1-star P/LP)")
        elif hp11 == "p.Val2734Met":
            new_bm_status.append("Excluded_Polymorphism (gnomAD AC=314)")
        elif d11 <= 5:
            new_bm_status.append(f"Out_of_Benchmark_ProxNbr ({d11} residues from benchmark)")
        else:
            new_bm_status.append(f"Out_of_Benchmark_Disjoint (>{5} residues: {d11} residues from benchmark)")
    ts11["benchmark_membership"] = new_bm_status
    ts11.loc[ts11["human_hgvs_p"] == "p.Trp673Cys", "clinvar_clinsig"] = "Likely pathogenic (c.2019G>T, 1-star) / VUS (c.2019G>C, 0-star)"
    ts11.loc[ts11["human_hgvs_p"] == "p.Trp673Cys", "note"] = (
        f"Classified as in-benchmark by amino-acid substitution (n=9): p.Trp673Cys is encoded in the n={n_bm} benchmark by 1-star LP c.2019G>T (alternate nucleotide allele c.2019G>C is a 0-star VUS)."
    )
    ts11.loc[ts11["human_hgvs_p"] == "p.Lys129Ile", "note"] = (
        "Same-codon proximal construct (0 residues to benchmark pathogenic allele p.Lys129Glu); excluded from >5-residue disjoint M4 (n=4) symmetrically with Hoang."
    )
    ts11.loc[ts11["human_hgvs_p"] == "p.Val2734Met", "note"] = (
        "Excluded from primary n=14 but retained in n=15 sensitivity (partial rho=0.423, P=0.131, df=12): gnomAD v4.1 AC=314 polymorphism (AF ~2e-4, ClinVar Conflicting)"
    )

    # Table S12: Clinical Phenotype Provenance, Domain ORs, and Same-Codon Discordance.
    s10b_raw = pd.read_csv(_resolve_in(IN_DIR, "Table_S10B_PerVariant_Phenotype_Curation_Provenance.csv"))
    s10b_clean = s10b_raw[[
        "hgvs_c", "hgvs_p", "aa_pos", "fine_domain", "curated_phenotype_v2_1", "y_mcd",
        "clinvar_clinsig", "clinvar_stars", "gnomad_hom", "phenotype_source_class",
        "brain_mri_status", "cns_developmental_status", "peripheral_neuromuscular_status",
        "phenotype_pmid_table_ref", "verbatim_phenotype_evidence",
    ]].copy()
    s10b_clean = s10b_clean.rename(columns={"curated_phenotype_v2_1": "curated_phenotype_group"})
    # Normalize internal upstream pipeline prefixes if present.
    for col in s10b_clean.select_dtypes(include=["object", "string"]).columns:
        s10b_clean[col] = s10b_clean[col].astype(str).apply(
            lambda s: re.sub(r"_v3[0-9]\b", "", re.sub(r"DYNC1H1_V3_\d+", "", s)).strip()
        )
    # Add clean gnomAD AC and flag same-codon discordant loci
    same_aa = {x["aa_pos"] for x in sm["analysis4_cleaned_phenotype_and_same_codon"]["same_codon_discordant_loci"]}
    m_ac = master.drop_duplicates("hgvs_p").set_index("hgvs_p")["gnomad_ac"]
    s10b_clean["gnomad_ac"] = s10b_clean["hgvs_p"].map(m_ac).fillna(0).astype(int)
    s10b_clean["same_codon_discordant_locus"] = s10b_clean["aa_pos"].isin(same_aa)
    s10b_clean["included_in_published_literature_table_only_n96"] = (
        s10b_clean["phenotype_source_class"].astype(str) == "Published_Literature_Table"
    )
    ts12 = s10b_clean

    # Table S13: Strictly MANE Select (ENST00000360184) gnomAD v4.1 PASS HC-LOFTEE (n=112) vs 15 ClinVar P/LP Truncating Variants
    g_lof = pd.read_csv(OUT_DIR / "gnomad_r4_mane_enst00000360184_pass_hc_loftee_variants.csv")
    s18a = pd.read_csv(_resolve_in(IN_DIR, "Table_S18A_v6_15_ClinVar_PLP_Truncating_Provenance.csv"))
    s18a_m = s18a.merge(
        master[["eval_id", "pos", "ref", "alt", "mapped_exon", "exon_internal_3n", "aa_pos", "fine_domain", "major_region"]],
        on="eval_id", how="left",
    )
    s18a_m["variant_id"] = s18a_m.apply(lambda r: f"14-{int(r['pos'])}-{r['ref']}-{r['alt']}", axis=1)
    shared_vids = set(s18a_m["variant_id"]) & set(g_lof["variant_id"])
    domain_harmonize_map = {
        "Tail": "Tail_Dim",
        "Dimerization": "Tail_Dim",
        "Tail_Dim": "Tail_Dim",
        "Linker": "Linker",
        "Motor_AAA": "Motor_AAA",
        "AAA1_4a": "Motor_AAA",
        "AAA4b_6": "Motor_AAA",
        "Stalk_MTBD": "Stalk_MTBD",
        "C_Terminal": "C_Terminal",
        "CTD": "C_Terminal",
    }
    s13_rows = []
    for _, r in s18a_m.iterrows():
        raw_dom = str(r["major_region"]) if pd.notna(r["major_region"]) else ""
        hc_str = str(r["hgvs_c"])
        # Populate c.11838_11842dup (VCV005001751.1) from ClinVar XML extract when missing in seed CSV
        hp_val = str(r["hgvs_p"]) if (pd.notna(r["hgvs_p"]) and str(r["hgvs_p"]).strip()) else ""
        aa_val = int(r["aa_pos"]) if pd.notna(r["aa_pos"]) else ""
        if hc_str == "c.11838_11842dup" and not hp_val:
            hp_val = "p.Ile3948delinsThrTer"
            aa_val = 3948
        vep_c = "frameshift_variant" if ("fs" in hp_val or "delins" in hp_val or "del" in hc_str or "dup" in hc_str or "ins" in hc_str) else "stop_gained"
        s13_rows.append({
            "cohort": f"ClinVar_PLP_Benchmark_PTV (n={len(s18a_m)})",
            "transcript_id": "ENST00000360184",
            "curated_vep_class": "ClinVar_PLP_Coding_PTV",
            "variant_or_hgvs_c": hc_str,
            "hgvs_p": hp_val,
            "vep_consequence": vep_c,
            "exon": int(r["mapped_exon"]) if pd.notna(r["mapped_exon"]) else "",
            "exon_is_3n_inframe": bool(r["exon_internal_3n"]) if pd.notna(r["exon_internal_3n"]) else False,
            "nmd_escape_zone": str(r["nmd_escape_zone"]).lower() in {"true", "1", "yes"},
            "aa_pos": aa_val,
            "domain": domain_harmonize_map.get(raw_dom, raw_dom),
            "gnomad_ac": int(r["gnomad_ac"]) if pd.notna(r["gnomad_ac"]) else 0,
            "shared_across_cohorts": bool(str(r["variant_id"]) in shared_vids),
            "clinvar_or_flags": f"{r['clinvar_accession']} | {r['clinvar_clinsig']} ({r['clinvar_stars']}-star) | {r['clinvar_origins']} | {str(r['clinvar_traits']).strip()}",
        })
    for _, r in g_lof.iterrows():
        lf_raw = r["lof_flags"]
        lf_str = str(lf_raw).strip() if (pd.notna(lf_raw) and str(lf_raw).strip() and str(lf_raw).strip().lower() != "nan") else "none"
        hgvsp_raw = r["hgvsp"]
        # Separate protein-level HGVS (p. only) from VEP consequence.
        hgvsp_clean = str(hgvsp_raw).strip() if (pd.notna(hgvsp_raw) and str(hgvsp_raw).strip().startswith("p.")) else ""
        cons_str = str(r["consequence"]).strip()
        flags_str = f"consequence={cons_str}; hgvsc={r['hgvsc']}; hom={int(r['hom'])}; lof_flags={lf_str}"
        if str(r["variant_id"]) == "14-102050558-GAGTA-G":
            hgvsp_clean = "p.(Ter4647LeuextTer3)"
            flags_str = (
                f"vep_hgvsp=p.Ter4647LeufsTer3; frozen_master=p.(Ter4647LeuextTer2); "
                f"transcript_reconciled=p.(Ter4647LeuextTer3) (NM_001376.5 adds Leu4647-Phe4648 before Ter4649); "
                + flags_str
            )
        raw_gdom = str(r["domain"])
        s13_rows.append({
            "cohort": "gnomAD_v4.1_MANE_PASS_HC_LOFTEE (n=112)",
            "transcript_id": "ENST00000360184",
            "curated_vep_class": str(r.get("curated_vep_class", "")),
            "variant_or_hgvs_c": str(r["variant_id"]),
            "hgvs_p": hgvsp_clean,
            "vep_consequence": cons_str,
            "exon": int(r["exon"]),
            "exon_is_3n_inframe": bool(r["exon_is_3n_inframe"]),
            "nmd_escape_zone": bool(r["nmd_escape_zone"]),
            "aa_pos": int(r["aa_approx"]),
            "domain": domain_harmonize_map.get(raw_gdom, raw_gdom),
            "gnomad_ac": int(r["ac"]),
            "shared_across_cohorts": bool(str(r["variant_id"]) in shared_vids),
            "clinvar_or_flags": flags_str,
        })
    ts13 = pd.DataFrame(s13_rows)

    # Table S14: Splicing Guardrails & 275,613-SNV Reference Atlas Summary
    s14a_raw = pd.read_csv(_resolve_in(IN_DIR, "Table_S14A_FullLocus_275613_SNV_Atlas_Summary_and_Benchmark.csv"))
    ts14 = s14a_raw[
        ~s14a_raw.apply(lambda r: bool(legacy_pat.search(" ".join(str(x) for x in r.values))), axis=1)
    ].copy()
    ts14["notes"] = ts14["notes"].astype(str).str.replace(
        "88 gnomAD v4.1 PTVs",
        "112 gnomAD v4.1 MANE Select (ENST00000360184) PASS HC-LOFTEE variants (82 clean coding truncations, 20 clean +/-1/2 splice, 10 VEP/LOFTEE edge cases; 0 homozygotes; ClinGen HI = 0; Table S13)",
        regex=False,
    )
    ib = sm["analysis5_intronic_benchmark_snv_audit"]
    s14_guardrails = pd.DataFrame([
        {
            "section": "Splicing_Guardrails_Walker2023",
            "category": "Full-locus SpliceAI >= 0.20",
            "metric_or_label": "All DYNC1H1 GRCh38 SNVs with five-model SpliceAI >= 0.20",
            "n_snvs": 4889,
            "pct_or_secondary": "1.77% of 275,613 SNVs",
            "spliceai_ge_0p20": 4889,
            "spliceai_ge_0p50": "",
            "spliceai_ge_0p80": "",
            "median_avi_phred": "",
            "notes": "Sum of all 13 consequence classes (3,424 in three highlighted subsets + 1,465 in remaining classes; 3,342 concordant with AlphaGenome Atlas splicing >= 0.15 plus 1,547 SpliceAI-only).",
        },
        {
            "section": "Splicing_Guardrails_Walker2023",
            "category": "Canonical +/-1/+/-2 bp",
            "metric_or_label": "Canonical splice acceptor/donor SNVs with SpliceAI >= 0.20",
            "n_snvs": 918,
            "pct_or_secondary": "99.35% of 924 canonical SNVs",
            "spliceai_ge_0p20": 918,
            "spliceai_ge_0p50": 911,
            "spliceai_ge_0p80": 891,
            "median_avi_phred": "",
            "notes": (
                f"462/462 acceptor (-1/-2 bp) plus 456/462 donor (+1/+2 bp); frozen intronic benchmark at >=0.20 "
                f"(n={ib['n_intronic_total_atlas_benchmark']}: {ib['at_0p20_p_detected']}/7 P [exact 95% CI {ib['at_0p20_sens_clopper_pearson_ci95_pct'][0]:.1f}-{ib['at_0p20_sens_clopper_pearson_ci95_pct'][1]:.1f}%], "
                f"{ib['at_0p20_b_flagged']}/{ib['n_intronic_benign_snvs_atlas_benchmark']} B, AUROC={ib['auroc_frozen_intronic_benchmark']:.5f}, AP={ib['ap_frozen_intronic_benchmark']:.5f}) "
                f"comprises 4 canonical +/-1/2 bp SNVs (SpliceAI 0.994-0.998) and 3 non-canonical flanking SNVs (c.256+5G>C=0.377, c.3016-11T>A=0.998, c.12684+5G>T=0.885)."
            ),
        },
        {
            "section": "Splicing_Guardrails_Walker2023",
            "category": "Deep intronic (>20 bp)",
            "metric_or_label": "Intronic SNVs >20 bp from exon boundaries with SpliceAI >= 0.20",
            "n_snvs": 1335,
            "pct_or_secondary": "0.64% of >20 bp intronic SNVs",
            "spliceai_ge_0p20": 1335,
            "spliceai_ge_0p50": "",
            "spliceai_ge_0p80": "",
            "median_avi_phred": "",
            "notes": "Excludes 83 donor +9 to +20 bp SNVs included in the 1,418 deep-intronic class row above; 0 deep-intronic pathogenic ClinVar >=1-star alleles (unvalidated research priorities).",
        },
        {
            "section": "Splicing_Guardrails_Walker2023",
            "category": "Internal exonic (>3 bp)",
            "metric_or_label": "Coding SNVs >3 bp from exon boundaries with SpliceAI >= 0.20",
            "n_snvs": 1171,
            "pct_or_secondary": "2.80% of coding SNVs",
            "spliceai_ge_0p20": 1171,
            "spliceai_ge_0p50": "",
            "spliceai_ge_0p80": "",
            "median_avi_phred": "",
            "notes": "Internal-exon cryptic splice alerts across missense, synonymous, and nonsense sites (>3 bp from junctions; excludes 365 coding <=3 bp and stop-site SNVs); requires RNA confirmation.",
        },
        {
            "section": "Splicing_Guardrails_Walker2023",
            "category": "Remaining classes (1,465 alerts)",
            "metric_or_label": "Intronic flanking (3-20 bp), coding <=3 bp / stop sites, and UTRs with SpliceAI >= 0.20",
            "n_snvs": 1465,
            "pct_or_secondary": "29.97% of 4,889 alerts (3,424 + 1,465 = 4,889)",
            "spliceai_ge_0p20": 1465,
            "spliceai_ge_0p50": "",
            "spliceai_ge_0p80": "",
            "median_avi_phred": "",
            "notes": "Exact complement to the 3,424 alerts in the three highlighted subsets above: 972 intronic flanking 3-20 bp (598 acceptor -3 to -20 + 291 donor +3 to +8 + 83 donor +9 to +20), 365 coding <=3 bp and stop-loss/stop-retained, and 128 UTR (118 3'-UTR + 10 5'-UTR).",
        },
        {
            "section": "Splicing_Guardrails_Walker2023",
            "category": "False-negative RNA guardrail",
            "metric_or_label": "c.8343+5G>A (intron 41 flanking donor variant)",
            "n_snvs": 1,
            "pct_or_secondary": "SpliceAI = 0.0029; gnomAD v4.1 AC = 35, 0 recorded homozygotes",
            "spliceai_ge_0p20": 0,
            "spliceai_ge_0p50": 0,
            "spliceai_ge_0p80": 0,
            "median_avi_phred": "",
            "notes": "Innella et al. (Clin Genet 2025; Case 4, Fig 2E) classified c.8343+5G>A as Likely Pathogenic after blood RT-PCR showed qualitative exon 41 skipping with an unquantified transcript effect (no percent spliced in); the frozen ClinVar record is Conflicting classifications of pathogenicity.",
        },
    ])
    ts14 = pd.concat([ts14, s14_guardrails], ignore_index=True)
    # Distinguish AlphaGenome Atlas splicing (medRxiv Ref S12) from the base Nature model.
    for col14 in ts14.select_dtypes(include=["object", "string"]).columns:
        ts14[col14] = ts14[col14].apply(
            lambda s: (
                s.replace("AlphaGenome splicing", "AlphaGenome Atlas splicing")
                .replace("AG splicing", "AlphaGenome Atlas splicing")
                .replace("AlphaGenome AVI-PHRED", "AlphaGenome Atlas Variant Impact (AVI)-PHRED")
                .replace("AlphaGenome Atlas Atlas", "AlphaGenome Atlas")
            ) if isinstance(s, str) else s
        )

    supp_tables = [
        ("Table_S1_Canonical_78_Exons", "Table_S1_Canonical_78_Exons.csv", ts1),
        ("Table_S2_MultiMethod_Calib", "Table_S2_MultiMethod_Calibration_Matrix.csv", ts2),
        ("Table_S3_Asym_Prior_Sens", "Table_S3_Asymmetric_Bayesian_Prior_Sensitivity.csv", ts3),
        ("Table_S4_Local_Interval_LR", "Table_S4_Local_Interval_LR_and_Strong_Audit.csv", ts4),
        ("Table_S5_ClinVar_XML_Audit", "Table_S5_ClinVar_XML_Provenance_Upper_and_Lower_Tails.csv", ts5),
        ("Table_S6_ACMG_Transitions", "Table_S6_ACMG_AMP_VUS_Class_Transition_Modeling.csv", ts6),
        ("Table_S7_gnomAD_v2v3_Overlap", "Table_S7_gnomAD_v2v3_Benign_Overlap_and_Subgroups.csv", ts7),
        ("Table_S8_Domain_Error_LOCO", "Table_S8_Domain_Error_Architecture_and_LOCO_RMC.csv", ts8),
        ("Table_S9_Boot_Learn_Circ", "Table_S9_Bootstrap_LearningCurve_and_Circularity.csv", ts9),
        ("Table_S10_Hoang2017_Split", "Table_S10_Hoang2017_Human_Motility_Benchmark_Split.csv", ts10),
        ("Table_S11_Marzo2019_n14", "Table_S11_Marzo2019_Yeast_DYN1_Cleaned_n14.csv", ts11),
        ("Table_S12_Phenotype_Codon", "Table_S12_Clinical_Phenotype_Provenance_and_SameCodon.csv", ts12),
        ("Table_S13_LoF_gnomAD_ClinVar", "Table_S13_LoF_gnomAD_v41_HC_LOFTEE_vs_ClinVar_PTV.csv", ts13),
        ("Table_S14_Splice_Atlas_Ref", "Table_S14_Splicing_Guardrails_and_FullLocus_Atlas_Ref.csv", ts14),
    ]

    for sh_name, fname, df in supp_tables:
        _clean_df(df).to_csv(TABLES_DIR / fname, index=False)

    write_formatted_workbook(
        [(sh, df) for sh, _, df in supp_tables],
        TABLES_DIR / "Table_S1_to_S14_GiM_Supplemental_Spreadsheets_2026.xlsx",
        "DYNC1H1 Supplemental Tables S1-S14",
    )

    # Verify zero negative zeros, zero internal tags, zero literal NaNs, and S13/S4 integrity.
    for p in sorted(TABLES_DIR.glob("*.csv")):
        txt = p.read_text(encoding="utf-8")
        assert not re.search(r"(?:^|,)-0\.0+(?:,|$)", txt, flags=re.M), f"Negative zero in {p.name}"
        assert not re.search(r"_v3[2-8]\b", txt), f"Internal pipeline tag leaked into {p.name}"
        assert not re.search(r"lof_flags=nan\b|(?:^|,)nan(?:,|$)", txt, flags=re.I | re.M), f"Literal nan leaked into {p.name}"
        assert not re.search(r"Compact|Track\s*1A|Track1A|\bGNM\b|\bM[0-3]_|Table_S12B|Table S12B|Table S16C|S16C", txt, flags=re.I), f"Legacy internal model/table leaked into {p.name}"

    # Verify Table S13 hgvs_p has zero non-p. consequence labels.
    s13_chk = pd.read_csv(TABLES_DIR / "Table_S13_LoF_gnomAD_v41_HC_LOFTEE_vs_ClinVar_PTV.csv")
    bad_hp = [v for v in s13_chk["hgvs_p"].dropna().astype(str) if v.strip() and not v.strip().startswith("p.")]
    assert not bad_hp, f"Non-p. strings leaked into Table S13 hgvs_p: {bad_hp}"

    # Verify Table S4 zero-P rows display "not informative" in cluster_90_bound.
    s4_chk = pd.read_csv(TABLES_DIR / "Table_S4_Local_Interval_LR_and_Strong_Audit.csv")
    zero_p_bp4 = s4_chk[(s4_chk["tail"].isin([f"BP4_Full_Benchmark_n{n_bm}", f"BP4_Target_AC0_{n_p_ac0}P_{n_b_ac0}B"])) & (s4_chk["n_pathogenic"] == 0)]
    assert (zero_p_bp4["cluster_90_bound"] == "not informative").all(), "Zero-P BP4 rows must display 'not informative' for bootstrap upper bound!"

    print(json.dumps({
        "status": "V8_5_GIM_TABLES_FROZEN",
        "main_tables": {"Table1_rows": len(t1_df), "Table2_rows": len(t2_df)},
        "supplemental_tables_count": len(supp_tables),
        "supplemental_row_counts": {sh: len(df) for sh, _, df in supp_tables},
    }, indent=2))


if __name__ == "__main__":
    main()
