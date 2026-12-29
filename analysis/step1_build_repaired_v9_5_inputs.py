#!/usr/bin/env python3
"""Step 1 (v9.5.0 Option A): Root-cause repair of Stage 1 ClinVar gene_count > 1 misclassification.

Restores all 250 genuine NM_001376.5 (DYNC1H1) small variants (244 SNVs + 6 small indels)
that were misclassified into dync1h1_clinvar_multigene_cnvs.parquet solely because GRCh38
Exon 11 and Exons 46-48 overlap antisense/readthrough loci (LINC03003, ENSG00000285509 /
HSP90AA1-DYNC1H1), while keeping all 51 genuine multi-gene CNVs excluded.

Writes a completely self-contained, immutable v9.5.0 input directory:
  src/v9_5_hgg_option_a/data_v9_5/
and leaves src/v9_5_hgg_option_a/data_in/ and pre-final/ strictly untouched.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path("/Users/sebinho1/Documents/dynein")
WORK = ROOT / "src" / "v9_5_hgg_option_a"
DATA_IN = WORK / "data_in"
DATA_OUT = WORK / "data_v9_5"
STAGE_TMP = Path("/tmp/v95_stage")

# Physico-chemical amino acid tables identical to src/v3_revision/v3_2_native_contacts_and_refit.py
KD_HYDRO = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8,
    "G": -0.4, "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6,
    "H": -3.2, "E": -3.5, "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}
AA_VOL = {
    "G": 60.1, "A": 88.6, "S": 89.0, "C": 108.5, "D": 111.1, "P": 112.7,
    "N": 114.1, "T": 116.1, "E": 138.4, "V": 140.0, "Q": 143.8, "H": 153.2,
    "M": 162.9, "I": 166.7, "L": 166.7, "K": 168.6, "R": 173.4, "F": 189.9,
    "Y": 193.6, "W": 227.8,
}
AA_CHG = {"K": 1.0, "R": 1.0, "H": 0.1, "D": -1.0, "E": -1.0}
BLOSUM62_STR = """
   A  R  N  D  C  Q  E  G  H  I  L  K  M  F  P  S  T  W  Y  V
A  4 -1 -2 -2  0 -1 -1  0 -2 -1 -1 -1 -1 -2 -1  1  0 -3 -2  0
R -1  5  0 -2 -3  1  0 -2  0 -3 -2  2 -1 -3 -2 -1 -1 -3 -2 -3
N -2  0  6  1 -3  0  0  0  1 -3 -3  0 -2 -3 -2  1  0 -4 -2 -3
D -2 -2  1  6 -3  0  2 -1 -1 -3 -4 -1 -3 -3 -1  0 -1 -4 -3 -3
C  0 -3 -3 -3  9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1
Q -1  1  0  0 -3  5  2 -2  0 -3 -2  1  0 -3 -1  0 -1 -2 -1 -2
E -1  0  0  2 -4  2  5 -2  0 -3 -3  1 -2 -3 -1  0 -1 -3 -2 -2
G  0 -2  0 -1 -3 -2 -2  6 -2 -4 -4 -2 -3 -3 -2  0 -2 -2 -3 -3
H -2  0  1 -1 -3  0  0 -2  8 -3 -3 -1 -2 -1 -2 -1 -2 -2  2 -3
I -1 -3 -3 -3 -1 -3 -3 -4 -3  4  2 -3  1  0 -3 -2 -1 -3 -1  3
L -1 -2 -3 -4 -1 -2 -3 -4 -3  2  4 -2  2  0 -3 -2 -1 -2 -1  1
K -1  2  0 -1 -3  1  1 -2 -1 -3 -2  5 -1 -3 -1  0 -1 -3 -2 -2
M -1 -1 -2 -3 -1  0 -2 -3 -2  1  2 -1  5  0 -2 -1 -1 -1 -1  1
F -2 -3 -3 -3 -2 -3 -3 -3 -1  0  0 -3  0  6 -4 -2 -2  1  3 -1
P -1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4  7 -1 -1 -4 -3 -2
S  1 -1  1  0 -1  0  0  0 -1 -2 -2  0 -1 -2 -1  4  1 -3 -2 -2
T  0 -1  0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1  1  5 -2 -2  0
W -3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1  1 -4 -3 -2 11  2 -3
Y -2 -2 -2 -3 -2 -1 -2 -3  2 -1 -1 -2 -1  3 -3 -2 -2  2  7 -1
V  0 -3 -3 -3 -1 -2 -2 -3 -3  3  1 -2  1 -1 -2 -2  0 -3 -1  4
"""


def _parse_blosum62() -> dict[tuple[str, str], int]:
    lines = [ln.strip() for ln in BLOSUM62_STR.strip().splitlines()]
    hdr = lines[0].split()
    mat = {}
    for ln in lines[1:]:
        parts = ln.split()
        r = parts[0]
        for c, v in zip(hdr, parts[1:]):
            mat[(r, c)] = int(v)
    return mat


BLOSUM62 = _parse_blosum62()


def compute_exact_native_3d_scores(sub: pd.DataFrame) -> pd.DataFrame:
    """Exact float64 replica of v3_2_native_contacts_and_refit.py lines 680-765."""
    ref_s = sub["ref_aa"].fillna("").astype(str).to_numpy()
    alt_s = sub["alt_aa"].fillna("").astype(str).to_numpy()
    n = len(sub)
    d_hyd = np.zeros(n)
    d_vol = np.zeros(n)
    c_ref = np.zeros(n)
    c_alt = np.zeros(n)
    blos_pen = np.zeros(n)
    seen_orth = np.zeros(n)
    obs_orth = sub["observed_ortholog_aas"].fillna("").astype(str).to_numpy()

    for i in range(n):
        r, a = ref_s[i], alt_s[i]
        d_hyd[i] = KD_HYDRO.get(a, 0.0) - KD_HYDRO.get(r, 0.0)
        d_vol[i] = AA_VOL.get(a, 130.0) - AA_VOL.get(r, 130.0)
        c_ref[i] = AA_CHG.get(r, 0.0)
        c_alt[i] = AA_CHG.get(a, 0.0)
        b = BLOSUM62.get((r, a), 0)
        blos_pen[i] = np.clip((4.0 - b) / 8.0, 0.0, 1.0)
        seen_orth[i] = 1.0 if (a and a in obs_orth[i]) else 0.0

    d_chg_abs = np.abs(c_alt - c_ref)
    chg_rev = ((c_ref * c_alt) < -0.2).astype(np.float64)
    phys_chem_pen = np.clip(
        0.40 * (np.abs(d_vol) / 130.0)
        + 0.35 * (np.abs(d_hyd) / 7.5)
        + 0.25 * (d_chg_abs / 2.0),
        0.0,
        1.0,
    )

    burial = np.clip(sub["packing_cb_10A_max"].fillna(0).to_numpy(dtype=np.float64) / 22.0, 0.0, 1.0)
    in_hx = sub["in_alpha_helix_hbond"].fillna(False).astype(bool).to_numpy()
    to_pro = np.array([a == "P" for a in alt_s], dtype=bool)
    from_gly_b = np.array([r == "G" for r in ref_s], dtype=bool) & (burial >= 0.65)
    buried_chg = (burial >= 0.65) & (np.abs(c_ref) < 0.2) & (np.abs(c_alt) >= 0.9)

    s1_pack = np.clip(
        0.45 * burial * phys_chem_pen
        + 0.30 * (in_hx & to_pro)
        + 0.20 * buried_chg
        + 0.15 * from_gly_b,
        0.0,
        1.0,
    )
    cc_core = (sub["heptad_phase"] == "a_or_d_core").to_numpy(dtype=np.float64)
    cc_seam = (sub["heptad_phase"] == "e_or_g_seam").to_numpy(dtype=np.float64)
    st_shift = np.clip(sub["stalk_alpha_beta_shift_A"].fillna(0).to_numpy(dtype=np.float64) / 4.5, 0.0, 1.0)
    s2_heptad = np.clip(
        cc_core * (0.45 * np.clip(-d_hyd / 5.5, 0.0, 1.0) + 0.35 * to_pro + 0.20 * (np.abs(d_vol) / 120.0))
        + cc_seam * (0.45 * chg_rev + 0.25 * (d_chg_abs / 2.0))
        + 0.35 * st_shift * phys_chem_pen,
        0.0,
        1.0,
    )
    s3_cons = np.clip(
        sub["evolutionary_conservation_s3"].fillna(0.5).to_numpy(dtype=np.float64)
        * (1.0 - 0.65 * seen_orth)
        * (0.35 + 0.65 * blos_pen),
        0.0,
        1.0,
    )

    def exp_decay_native(arr_series, thresh, scale):
        vals = pd.to_numeric(arr_series, errors="coerce").to_numpy(dtype=np.float64)
        out = np.zeros_like(vals)
        ok = np.isfinite(vals)
        out[ok] = np.exp(-np.maximum(0.0, vals[ok] - thresh) / scale)
        return out

    phi_c = exp_decay_native(sub["d_homodimer_off_phi_native_A"], 3.5, 3.0)
    phi_op = np.clip(sub["delta_phi_opening_A"].fillna(0).to_numpy(dtype=np.float64) / 8.0, 0.0, 1.0)
    s4_phi = np.clip(phi_c * phi_op * (0.45 * (d_chg_abs / 2.0 + chg_rev) + 0.55 * phys_chem_pen), 0.0, 1.0)

    nuc_p = exp_decay_native(sub["d_nucleotide_mg_native_A"], 3.2, 2.8)
    ps_h = np.clip(sub["linker_powerstroke_disp_A"].fillna(0).to_numpy(dtype=np.float64) / 10.0, 0.0, 1.0)
    s5_cat = np.clip(
        (0.70 * nuc_p + 0.45 * ps_h * burial) * (0.60 * phys_chem_pen + 0.20 * (d_chg_abs / 2.0) + 0.20 * to_pro),
        0.0,
        1.0,
    )

    nmd_p = exp_decay_native(sub["d_nmd_transport_native_A"], 3.5, 3.2)
    s6_dda = np.clip(nmd_p * (0.50 * phys_chem_pen + 0.30 * (d_chg_abs / 2.0 + chg_rev) + 0.20 * to_pro), 0.0, 1.0)

    lis_p = exp_decay_native(sub["d_lis1_native_A"], 3.5, 3.2)
    s7_lis1 = np.clip(lis_p * (0.50 * phys_chem_pen + 0.30 * (d_chg_abs / 2.0 + chg_rev) + 0.20 * to_pro), 0.0, 1.0)

    mt_p = exp_decay_native(sub["d_tubulin_mtbd_native_A"], 3.5, 3.2)
    s8_mtbd = np.clip(mt_p * (0.50 * phys_chem_pen + 0.35 * (d_chg_abs / 2.0 + chg_rev) + 0.15 * to_pro), 0.0, 1.0)

    gnm_s = sub["gnm_strain_norm"].fillna(0).to_numpy(dtype=np.float64)
    max_intf = np.maximum.reduce([s4_phi, s5_cat, s6_dda, s7_lis1, s8_mtbd, s2_heptad])
    d_1a = np.clip(0.45 * max_intf + 0.35 * s1_pack + 0.20 * gnm_s * phys_chem_pen, 0.0, 1.0)
    d_1b = np.clip(s3_cons * (0.45 * s1_pack + 0.55 * max_intf) + 0.35 * d_1a, 0.0, 1.0)

    cent_d = 1.25 * s7_lis1 + 1.15 * s8_mtbd + 1.05 * s5_cat + 0.50 * st_shift * phys_chem_pen
    peri_d = 1.30 * s6_dda + 1.10 * s4_phi
    pole_3d = 1.0 / (1.0 + np.exp(-4.0 * (cent_d - peri_d)))

    sub = sub.copy()
    sub["s1_burial_packing_3d"] = s1_pack
    sub["s2_coiled_coil_heptad"] = s2_heptad
    sub["s3_conservation_gate"] = s3_cons
    sub["s4_phi_interface_3d"] = s4_phi
    sub["s5_catalytic_powerstroke_3d"] = s5_cat
    sub["s6_dda_transport_3d"] = s6_dda
    sub["s7_lis1_cortical_3d"] = s7_lis1
    sub["s8_mtbd_tubulin_3d"] = s8_mtbd
    sub["s_3d_interface_max"] = max_intf
    sub["score_track1a_pure3d_det"] = d_1a
    sub["score_track1b_3d_cons_det"] = d_1b
    sub["pole_3d_mcd_prob_pure"] = pole_3d
    return sub


def map_consequence_v33(cons_atl: str, is_snv: bool, hgvs_c: str, hgvs_p: str) -> str:
    if is_snv:
        m = {
            "missense_variant": "missense_snv",
            "synonymous_variant": "synonymous",
            "stop_gained": "stop_gained",
            "intron_variant": "intronic",
            "splice_polypyrimidine_tract_variant": "intronic",
            "splice_donor_region_variant": "intronic",
            "splice_donor_variant": "intronic",
            "splice_acceptor_variant": "intronic",
            "3_prime_UTR_variant": "utr_3",
            "5_prime_UTR_variant": "utr_5",
            "stop_lost": "stop_lost",
        }
        return m.get(str(cons_atl), "intronic")
    # Small indels
    if "fs" in str(hgvs_p):
        return "frameshift_premature_stop"
    if "delins" in str(hgvs_p):
        return "missense_mnv"
    if "+" in str(hgvs_c) or "-" in str(hgvs_c):
        return "intronic_indel"
    return "inframe_indel"


def assign_clinvar_tier(clinsig: str, stars: int, is_published: bool = False):
    cs = str(clinsig).strip()
    st = int(stars)
    if st >= 1 and cs in {"Pathogenic", "Likely pathogenic", "Pathogenic/Likely pathogenic"}:
        tier = "ClinVar_PLP_1StarPlus_Published" if is_published else "ClinVar_PLP_1StarPlus"
        return tier, 1.0, 1.0
    if st >= 1 and cs in {"Benign", "Likely benign", "Benign/Likely benign"}:
        return "ClinVar_BLB_1StarPlus", 0.0, 0.0
    if cs in {"Uncertain significance", "Conflicting classifications of pathogenicity", "VUS-high"}:
        return "ClinVar_VUS_or_Conflicting", np.nan, np.nan
    if st == 0 and cs in {"Benign", "Likely benign", "Benign/Likely benign"}:
        return "ClinVar_BLB_0Star", np.nan, np.nan
    if st == 0 and cs in {"Pathogenic", "Likely pathogenic", "Pathogenic/Likely pathogenic"}:
        return "ClinVar_PLP_0Star", np.nan, np.nan
    return "Unlabeled_Population_or_LOVD_Background", np.nan, np.nan


def recompute_spatial_components_and_folds(df: pd.DataFrame) -> pd.DataFrame:
    """Exact replica of src/v3_revision/v3_r1_normalize_and_cohort.py lines 468-550."""
    df = df.reset_index(drop=True)
    lab_idx = df.index[df["label_clinvar_1star"].notna() | df["label_extended_clinical"].notna()].to_numpy()
    parent = {int(i): int(i) for i in lab_idx}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    lab_pos = df.loc[lab_idx, "pos"].to_numpy(dtype=int)
    lab_aa = pd.to_numeric(df.loc[lab_idx, "aa_pos"], errors="coerce").to_numpy(dtype=float)
    lab_pa = ((df.loc[lab_idx, "is_coding_missense"] == 1) | (df.loc[lab_idx, "is_direct_ptv_or_fs"] == 1)).to_numpy()

    for ii in range(len(lab_idx)):
        for jj in range(ii + 1, len(lab_idx)):
            if abs(lab_pos[jj] - lab_pos[ii]) <= 25:
                union(int(lab_idx[ii]), int(lab_idx[jj]))
            elif lab_pa[ii] and lab_pa[jj] and not np.isnan(lab_aa[ii]) and not np.isnan(lab_aa[jj]):
                if abs(lab_aa[jj] - lab_aa[ii]) <= 5.0:
                    union(int(lab_idx[ii]), int(lab_idx[jj]))

    root_to_members: dict[int, list[int]] = defaultdict(list)
    for i in lab_idx:
        root_to_members[find(int(i))].append(int(i))

    comp_ids = [""] * len(df)
    fold_ids = np.full(len(df), -1, dtype=int)
    comp_stats = []
    for ci, (rt, mems) in enumerate(sorted(root_to_members.items(), key=lambda kv: min(kv[1])), start=1):
        cid = f"V3COMP_{ci:04d}"
        for m in mems:
            comp_ids[m] = cid
        sub_c = df.loc[mems]
        n_pos_p = int((sub_c["label_clinvar_1star"] == 1.0).sum())
        n_neg_p = int((sub_c["label_clinvar_1star"] == 0.0).sum())
        n_mis_p = int(((sub_c["label_clinvar_1star"] == 1.0) & (sub_c["is_coding_missense"] == 1)).sum())
        n_nm_ptv_p = int(((sub_c["label_clinvar_1star"] == 1.0) & (sub_c["is_coding_missense"] == 0) & (sub_c["is_direct_ptv_or_fs"] == 1)).sum())
        n_nm_sp_p = int(((sub_c["label_clinvar_1star"] == 1.0) & (sub_c["is_coding_missense"] == 0) & (sub_c["is_direct_ptv_or_fs"] == 0)).sum())
        comp_stats.append((cid, mems, n_mis_p, n_nm_ptv_p, n_nm_sp_p, n_pos_p, n_neg_p))

    # Preserve frozen v3 cv_fold_5 for all unchanged pre-existing components (zero cross-fold merges),
    # and assign ONLY newly created components deterministically via balanced greedy fold_loads.
    orig_fold_series = pd.to_numeric(df["cv_fold_5"], errors="coerce") if "cv_fold_5" in df.columns else pd.Series(np.nan, index=df.index)
    fold_loads = [[0, 0, 0, 0] for _ in range(5)]
    new_comp_stats = []
    for item in comp_stats:
        cid, mems, nm, nptv, nsp, np_, nn = item
        existing_folds = sorted({int(orig_fold_series.at[m]) for m in mems if pd.notna(orig_fold_series.at[m]) and int(orig_fold_series.at[m]) in (0, 1, 2, 3, 4)})
        if len(existing_folds) == 1:
            f_keep = existing_folds[0]
            for m in mems:
                fold_ids[m] = f_keep
            fold_loads[f_keep][0] += nm
            fold_loads[f_keep][1] += nptv
            fold_loads[f_keep][2] += nsp
            fold_loads[f_keep][3] += nn
        else:
            new_comp_stats.append(item)

    new_comp_stats.sort(key=lambda x: (x[2], x[3], x[4], x[6], x[0]), reverse=True)
    for cid, mems, nm, nptv, nsp, np_, nn in new_comp_stats:
        if nm > 0:
            best_f = min(range(5), key=lambda f: (fold_loads[f][0], fold_loads[f][1] + fold_loads[f][2], fold_loads[f][3], f))
        elif nptv > 0:
            best_f = min(range(5), key=lambda f: (fold_loads[f][1], fold_loads[f][2], fold_loads[f][3], f))
        elif nsp > 0:
            best_f = min(range(5), key=lambda f: (fold_loads[f][2], fold_loads[f][1], fold_loads[f][3], f))
        else:
            best_f = min(range(5), key=lambda f: (fold_loads[f][3], fold_loads[f][0] + fold_loads[f][1] + fold_loads[f][2], f))
        for m in mems:
            fold_ids[m] = best_f
        fold_loads[best_f][0] += nm
        fold_loads[best_f][1] += nptv
        fold_loads[best_f][2] += nsp
        fold_loads[best_f][3] += nn

    unlab_idx = df.index[df["label_clinvar_1star"].isna() & df["label_extended_clinical"].isna()].to_numpy()
    for ui in unlab_idx:
        comp_ids[int(ui)] = f"V3UNLAB_{int(df.at[int(ui), 'pos']) // 100}"
        fold_ids[int(ui)] = int(df.at[int(ui), "pos"]) % 5

    df["spatial_component_id"] = comp_ids
    df["cv_fold_5"] = fold_ids

    # Verify zero cross-fold neighbor pairs among primary ClinVar >=1*
    p1 = df[df["label_clinvar_1star"].notna()].reset_index(drop=True)
    p1_pos = p1["pos"].to_numpy(dtype=int)
    p1_aa = pd.to_numeric(p1["aa_pos"], errors="coerce").to_numpy(dtype=float)
    p1_pa = ((p1["is_coding_missense"] == 1) | (p1["is_direct_ptv_or_fs"] == 1)).to_numpy()
    p1_f = p1["cv_fold_5"].to_numpy(dtype=int)
    cross_pairs = 0
    for i in range(len(p1)):
        for j in range(i + 1, len(p1)):
            if p1_f[i] == p1_f[j]:
                continue
            if abs(p1_pos[j] - p1_pos[i]) <= 25:
                cross_pairs += 1
            elif p1_pa[i] and p1_pa[j] and not np.isnan(p1_aa[i]) and not np.isnan(p1_aa[j]) and abs(p1_aa[j] - p1_aa[i]) <= 5.0:
                cross_pairs += 1
    assert cross_pairs == 0, f"Cross-fold leak detected: {cross_pairs}"
    return df


def _fast_auc_ap(y_sorted: np.ndarray, s_sorted: np.ndarray, w: np.ndarray):
    """Exact tie-aware weighted AUROC and Average Precision on pre-sorted (descending s) arrays."""
    # Group equal scores
    n = len(s_sorted)
    wp = w * y_sorted
    wn = w * (1 - y_sorted)
    P = wp.sum()
    N = wn.sum()
    if P == 0 or N == 0:
        return np.nan, np.nan
    # Identify last index of each distinct score
    distinct = np.where(np.diff(s_sorted) != 0)[0]
    ends = np.append(distinct, n - 1)
    tps = np.cumsum(wp)[ends]
    fps = np.cumsum(wn)[ends]
    # AUROC via trapezoid on (fps/N, tps/P)
    tpr = np.concatenate(([0.0], tps / P))
    fpr = np.concatenate(([0.0], fps / N))
    auc = float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) * 0.5))
    # Average precision = sum(delta_recall * precision)
    tot = tps + fps
    prec = np.where(tot > 0, tps / tot, 0.0)
    rec = tps / P
    rec_prev = np.concatenate(([0.0], rec[:-1]))
    ap = float(np.sum((rec - rec_prev) * prec))
    return auc, ap


def boot_auc_ap(y: np.ndarray, s: np.ndarray, groups: np.ndarray | None = None, n_boot: int = 5000, seed: int = 20261229):
    rng = np.random.default_rng(seed)
    ok = np.isfinite(s)
    y, s = y[ok].astype(int), s[ok].astype(float)
    auc_pt = float(roc_auc_score(y, s))
    ap_pt = float(average_precision_score(y, s))
    order = np.argsort(-s, kind="mergesort")
    ys, ss = y[order], s[order]
    n = len(ys)
    # Verify exact parity with sklearn on unit weights
    a0, p0 = _fast_auc_ap(ys, ss, np.ones(n, dtype=float))
    assert abs(a0 - auc_pt) < 1e-10 and abs(p0 - ap_pt) < 1e-10, f"Fast AUC/AP mismatch: {(a0,p0)} vs {(auc_pt,ap_pt)}"
    aucs = np.empty(n_boot, dtype=float)
    aps = np.empty(n_boot, dtype=float)
    if groups is not None:
        g = groups[ok][order]
        _, g_inv = np.unique(g, return_inverse=True)
        ng = int(g_inv.max()) + 1
        picks = rng.integers(0, ng, size=(n_boot, ng))
        for b in range(n_boot):
            gw = np.bincount(picks[b], minlength=ng)
            w = gw[g_inv].astype(float)
            aucs[b], aps[b] = _fast_auc_ap(ys, ss, w)
    else:
        for b in range(n_boot):
            w = np.bincount(rng.integers(0, n, size=n), minlength=n).astype(float)
            aucs[b], aps[b] = _fast_auc_ap(ys, ss, w)
    aucs = aucs[np.isfinite(aucs)]
    aps = aps[np.isfinite(aps)]
    a_lo, a_hi = np.percentile(aucs, [2.5, 97.5])
    p_lo, p_hi = np.percentile(aps, [2.5, 97.5])
    return auc_pt, float(a_lo), float(a_hi), ap_pt, float(p_lo), float(p_hi)


def main():
    if DATA_OUT.exists():
        shutil.rmtree(DATA_OUT)
    shutil.copytree(DATA_IN, DATA_OUT)

    cnv = pd.read_parquet(STAGE_TMP / "clinvar_multigene_cnvs.parquet")
    atl = pd.read_parquet(STAGE_TMP / "atlas275k_v2.parquet")
    cons = pd.read_parquet(STAGE_TMP / "ortholog_conservation_4646.parquet")
    s2c = pd.read_csv(DATA_IN / "Table_S2C_Native_Experimental_Contacts_Provenance.csv")
    mst = pd.read_csv(DATA_IN / "Table_Full_Frozen_Master_Evaluation_v3.csv.gz", low_memory=False)
    s1_in = pd.read_csv(DATA_IN / "seed_inputs" / "Table_S1_78_Canonical_Exons_Symmetry_NMD_and_DualTrack_Summary.csv")
    prov11 = json.loads((DATA_IN / "clinvar_v5_prov_restored_11_v9_5.json").read_text())
    gnomad_lb4 = json.loads((DATA_IN / "gnomad_v2v3_restored_lb4_v9_5.json").read_text())

    # 1. Isolate the 250 genuine NM_001376.5 small variants
    small_mask = (
        cnv["title"].astype(str).str.contains("NM_001376", na=False)
        & ~cnv["variant_type"].astype(str).str.contains("copy number|Microsatellite", case=False, na=False)
    )
    small = cnv[small_mask].copy().reset_index(drop=True)
    assert len(small) == 250, f"Expected 250 small variants, got {len(small)}"
    assert len(cnv) - len(small) == 51, "Expected 51 genuine CNVs excluded"

    # Join atlas features for SNVs
    atl_key = atl.set_index(["pos", "ref", "alt"])
    s2c_key = s2c.set_index("aa_pos")
    cons_key = cons.set_index("aa_pos")
    ex_int3n = dict(zip(s1_in["exon_number"], s1_in["is_internal_frame_preserving_3n"].astype(int)))
    ex_nmd_esc = dict(zip(s1_in["exon_number"], s1_in["contains_55nt_nmd_escape_zone_gt_c13757"].astype(int)))

    # Map existing master rows by (pos, ref, alt)
    mst_key_to_idx = {}
    for idx, row in mst.iterrows():
        k = (int(row["pos"]), str(row["ref"]), str(row["alt"]))
        mst_key_to_idx[k] = idx

    # Parse HGVS from title for small indels
    def parse_title_hgvs(title: str):
        m_c = re.search(r"(NM_001376\.5:c\.[^\s()]+)", str(title))
        m_p = re.search(r"\((p\.[^)]+)\)", str(title))
        return (m_c.group(1) if m_c else ""), (m_p.group(1) if m_p else "")

    updated_existing = 0
    new_rows = []
    restored_eval_map = {}  # hgvs_p -> eval_id for benchmark/PTVs

    # Sort small deterministically by pos, ref, alt
    small = small.sort_values(["pos", "ref", "alt"]).reset_index(drop=True)
    new_counter = 0

    for _, r in small.iterrows():
        pos = int(r["pos"])
        ref = str(r["ref"]) if pd.notna(r["ref"]) else ""
        alt = str(r["alt"]) if pd.notna(r["alt"]) else ""
        k = (pos, ref, alt)
        vid_str = str(int(r["clinvar_uid"]))
        acc = str(r["accession"])
        cs = str(r["clinsig"])
        stars = int(r["review_stars"])
        traits = str(r["traits"]) if pd.notna(r["traits"]) else ""

        if k in mst_key_to_idx:
            idx = mst_key_to_idx[k]
            is_pub = bool(mst.at[idx, "in_verified_published_cohort"]) and str(mst.at[idx, "hgvs_p"]) == "p.Tyr970Cys"
            tier, lbl1, lblext = assign_clinvar_tier(cs, stars, is_published=is_pub)
            mst.at[idx, "clinvar_uid"] = float(vid_str)
            mst.at[idx, "clinvar_accession"] = acc
            mst.at[idx, "clinvar_clinsig"] = cs
            mst.at[idx, "clinvar_stars"] = stars
            if traits:
                mst.at[idx, "clinvar_traits"] = traits
            mst.at[idx, "clinical_tier_v2"] = tier
            mst.at[idx, "label_clinvar_1star"] = lbl1
            mst.at[idx, "label_extended_clinical"] = lblext
            if vid_str in prov11:
                le = prov11[vid_str].get("last_evaluated") or prov11[vid_str].get("earliest_scv_created", "")
                mst.at[idx, "clinvar_last_evaluated"] = le
                if le and len(le) >= 4:
                    mst.at[idx, "clinvar_eval_year"] = int(le[:4])
            hp_cur = str(mst.at[idx, "hgvs_p"])
            if hp_cur and hp_cur != "nan":
                restored_eval_map[hp_cur] = str(mst.at[idx, "eval_id"])
            updated_existing += 1
        else:
            new_counter += 1
            eid = f"DYNC1H1_V95_R{new_counter:03d}"
            is_snv = (r["variant_type"] == "single nucleotide variant")
            row_dict = {col: np.nan for col in mst.columns}
            row_dict["eval_id"] = eid
            row_dict["chrom"] = "chr14"
            row_dict["pos"] = pos
            row_dict["ref"] = ref
            row_dict["alt"] = alt
            row_dict["norm_key"] = f"14:{pos}:{ref}:{alt}"
            row_dict["n_raw_merged"] = 1
            row_dict["clinvar_uid"] = float(vid_str)
            row_dict["clinvar_accession"] = acc
            row_dict["clinvar_clinsig"] = cs
            row_dict["clinvar_stars"] = stars
            row_dict["clinvar_traits"] = traits
            tier, lbl1, lblext = assign_clinvar_tier(cs, stars, is_published=False)
            row_dict["clinical_tier_v2"] = tier
            row_dict["label_clinvar_1star"] = lbl1
            row_dict["label_extended_clinical"] = lblext
            row_dict["in_verified_published_cohort"] = False
            row_dict["in_s3_verified_germline_candidate"] = False
            if vid_str in prov11:
                le = prov11[vid_str].get("last_evaluated") or prov11[vid_str].get("earliest_scv_created", "")
                row_dict["clinvar_last_evaluated"] = le
                if le and len(le) >= 4:
                    row_dict["clinvar_eval_year"] = int(le[:4])

            if is_snv:
                ar = atl_key.loc[k]
                if isinstance(ar, pd.DataFrame):
                    ar = ar.iloc[0]
                ex_n = int(ar["nearest_exon"]) if pd.notna(ar["nearest_exon"]) else np.nan
                row_dict["mapped_exon"] = ex_n
                row_dict["in_exon"] = int(ar["in_exon"])
                row_dict["min_splice_dist_bp"] = float(ar["dist_to_nearest_splice_bp"]) if pd.notna(ar["dist_to_nearest_splice_bp"]) else np.nan
                row_dict["exon_internal_3n"] = ex_int3n.get(ex_n, 0)
                row_dict["exon_nmd_escape_zone"] = ex_nmd_esc.get(ex_n, 0)
                row_dict["hgvs_c"] = str(ar["hgvs_c"]) if pd.notna(ar["hgvs_c"]) else ""
                row_dict["hgvs_p"] = str(ar["hgvs_p"]) if pd.notna(ar["hgvs_p"]) else ""
                row_dict["aa_pos"] = float(ar["aa_pos"]) if pd.notna(ar["aa_pos"]) else np.nan
                row_dict["ref_aa"] = str(ar["ref_aa"]) if pd.notna(ar["ref_aa"]) else ""
                row_dict["alt_aa"] = str(ar["alt_aa"]) if pd.notna(ar["alt_aa"]) else ""
                row_dict["fine_domain"] = str(ar["fine_domain"]) if pd.notna(ar["fine_domain"]) else str(r["fine_domain"])
                row_dict["major_region"] = str(ar["major_region"]) if pd.notna(ar["major_region"]) else str(r["major_region"])
                row_dict["is_coding_missense"] = int(ar["is_coding_missense"])
                row_dict["is_direct_ptv_or_fs"] = int(ar["is_direct_ptv"])
                row_dict["is_synonymous"] = int(ar["is_synonymous"])
                c_v33 = map_consequence_v33(ar["consequence"], True, row_dict["hgvs_c"], row_dict["hgvs_p"])
                row_dict["consequence_v32"] = c_v33
                row_dict["consequence_v33"] = c_v33

                # gnomAD v4.1 fields
                g_ac = float(ar["gnomad_ac_joint"]) if pd.notna(ar["gnomad_ac_joint"]) else 0.0
                g_an = float(ar["gnomad_an_joint"]) if pd.notna(ar["gnomad_an_joint"]) else 0.0
                g_af = float(ar["gnomad_af_joint"]) if pd.notna(ar["gnomad_af_joint"]) else 0.0
                g_hom = float(ar["gnomad_nhomalt_joint"]) if pd.notna(ar["gnomad_nhomalt_joint"]) else 0.0
                row_dict["gnomad_ac"] = g_ac
                row_dict["gnomad_an"] = g_an
                row_dict["gnomad_af"] = g_af
                row_dict["gnomad_hom"] = g_hom
                row_dict["gnomad_pass_hom"] = g_hom
                row_dict["gnomad_has_pass_hom"] = bool(g_hom > 0)
                row_dict["gnomad_faf95"] = float(ar["gnomad_faf95"]) if pd.notna(ar["gnomad_faf95"]) else 0.0
                row_dict["gnomad_has_pass_ac"] = bool(ar["gnomad_has_pass_ac"]) if pd.notna(ar["gnomad_has_pass_ac"]) else bool(g_ac > 0)
                row_dict["gnomad_is_ac0_only"] = bool(ar["gnomad_is_ac0_only"]) if pd.notna(ar["gnomad_is_ac0_only"]) else bool(g_ac == 0)
                row_dict["gnomad_alt_allele_present"] = bool(g_ac > 0)
                row_dict["gnomad_allsites_exome_an"] = float(ar["gnomad_allsites_exomes_an"]) if pd.notna(ar["gnomad_allsites_exomes_an"]) else np.nan
                row_dict["gnomad_allsites_genome_an"] = float(ar["gnomad_allsites_genomes_an"]) if pd.notna(ar["gnomad_allsites_genomes_an"]) else np.nan
                row_dict["gnomad_allsites_anchor_an"] = float(ar["gnomad_allsites_an"]) if pd.notna(ar["gnomad_allsites_an"]) else np.nan

                # External dbNSFP + SpliceAI + AVI + LOCO
                for col_dst, col_src in [
                    ("ext_alphamissense", "ext_alphamissense"),
                    ("ext_revel", "ext_revel"),
                    ("ext_bayesdel_noaf", "ext_bayesdel_noaf"),
                    ("ext_bayesdel_addaf", "ext_bayesdel_addaf"),
                    ("ext_cadd_phred", "cadd_v17_phred"),
                    ("ext_esm1b_raw", "ext_esm1b_raw"),
                    ("ext_primateai", "ext_primateai"),
                    ("ext_mpc", "ext_mpc"),
                    ("spliceai_max_1d", "spliceai_max_1d"),
                    ("avi_phred", "avi_phred"),
                    ("s2_1_loco_oe_depletion", "s2_1_loco_oe_depletion"),
                    ("gnm_strain_norm", "gnm_strain_norm"),
                ]:
                    row_dict[col_dst] = float(ar[col_src]) if pd.notna(ar[col_src]) else np.nan
                row_dict["atlas_url"] = str(ar["atlas_url"]) if pd.notna(ar["atlas_url"]) else ""
                row_dict["spliceai_provenance"] = "atlas275k_v2_restored_v9_5"
                row_dict["spliceai_provenance_v33"] = "atlas275k_v2_restored_v9_5"
                row_dict["s2_2_splice_combined"] = row_dict["spliceai_max_1d"] if pd.notna(row_dict["spliceai_max_1d"]) else 0.0
                row_dict["s2_2_nmd_degraded_prob"] = 1.0 if row_dict["is_direct_ptv_or_fs"] == 1 and row_dict["exon_nmd_escape_zone"] == 0 else 0.0
                row_dict["s2_2_cterm_nmd_escape_prob"] = 1.0 if row_dict["is_direct_ptv_or_fs"] == 1 and row_dict["exon_nmd_escape_zone"] == 1 else 0.0
                row_dict["s2_2_inframe_3n_skip_prob"] = 0.0
                row_dict["s2_2_escaped_isoform_prob"] = 0.0

                # Merge all S2C structural columns if aa_pos is valid
                if pd.notna(row_dict["aa_pos"]) and int(row_dict["aa_pos"]) in s2c_key.index:
                    sr = s2c_key.loc[int(row_dict["aa_pos"])]
                    for sc in [
                        "packing_cb_10A_max", "packing_heavy_10A_max", "in_alpha_helix_hbond",
                        "heptad_phase", "heptad_annotation_provenance",
                        "stalk_alpha_beta_shift_A", "linker_powerstroke_disp_A",
                        "gnm_strain_norm", "d_homodimer_off_phi_native_A", "homodimer_off_source_type",
                        "d_homodimer_on_dda_native_A", "homodimer_on_source_type",
                        "d_homodimer_off_phi_A", "d_homodimer_on_dda_A",
                        "delta_phi_opening_A", "delta_phi_opening_source",
                        "has_native_lis1_cov", "d_lis1_native_A",
                        "has_native_catalytic_nucleotide_cov", "d_nucleotide_mg_native_A",
                        "d_noncatalytic_ion_native_A", "has_homologous_6rzb_tubulin_cov",
                        "d_tubulin_mtbd_native_A", "has_native_nmd_transport_cov",
                        "d_nmd_transport_native_A",
                    ]:
                        if sc in row_dict and sc in sr.index:
                            row_dict[sc] = sr[sc]
                    row_dict["has_native_nucleotide_cov"] = sr["has_native_catalytic_nucleotide_cov"]
                    row_dict["packing_10A_max"] = sr["packing_cb_10A_max"]
                    row_dict["d_lis1_A"] = sr["d_lis1_native_A"]
                    row_dict["d_tubulin_mtbd_A"] = sr["d_tubulin_mtbd_native_A"]
                    row_dict["d_nmd_transport_min_A"] = sr["d_nmd_transport_native_A"]
                    row_dict["d_nucleotide_mg_A"] = sr["d_nucleotide_mg_native_A"]

                if row_dict["hgvs_p"]:
                    restored_eval_map[row_dict["hgvs_p"]] = eid
            else:
                # 6 small indels (Exon 46-47)
                hc, hp = parse_title_hgvs(r["title"])
                ex_n = 46 if pos <= 102027580 else 47
                in_ex = 0 if ("+" in hc or "-" in hc) else 1
                is_fs = 1 if ("fs" in hp) else 0
                row_dict["mapped_exon"] = ex_n
                row_dict["in_exon"] = in_ex
                row_dict["exon_internal_3n"] = ex_int3n.get(ex_n, 0)
                row_dict["exon_nmd_escape_zone"] = ex_nmd_esc.get(ex_n, 0)
                row_dict["hgvs_c"] = hc
                row_dict["hgvs_p"] = hp
                row_dict["aa_pos"] = float(r["aa_pos"]) if pd.notna(r["aa_pos"]) else np.nan
                row_dict["ref_aa"] = str(r["ref_aa"]) if pd.notna(r["ref_aa"]) else ""
                row_dict["alt_aa"] = str(r["alt_aa"]) if pd.notna(r["alt_aa"]) else ""
                row_dict["fine_domain"] = str(r["fine_domain"]) if pd.notna(r["fine_domain"]) else "AAA4"
                row_dict["major_region"] = str(r["major_region"]) if pd.notna(r["major_region"]) else "Motor_AAA"
                row_dict["is_coding_missense"] = 0
                row_dict["is_direct_ptv_or_fs"] = is_fs
                row_dict["is_synonymous"] = 0
                c_v33 = map_consequence_v33("", False, hc, hp)
                row_dict["consequence_v32"] = c_v33
                row_dict["consequence_v33"] = c_v33
                row_dict["gnomad_ac"] = 0.0
                row_dict["gnomad_an"] = 0.0
                row_dict["gnomad_af"] = 0.0
                row_dict["gnomad_hom"] = 0.0
                row_dict["gnomad_pass_hom"] = 0.0
                row_dict["gnomad_has_pass_hom"] = False
                row_dict["gnomad_faf95"] = 0.0
                row_dict["gnomad_has_pass_ac"] = False
                row_dict["gnomad_is_ac0_only"] = True
                row_dict["gnomad_alt_allele_present"] = False
                row_dict["spliceai_max_1d"] = 0.0
                row_dict["s2_2_splice_combined"] = 0.0
                row_dict["s2_2_nmd_degraded_prob"] = 1.0 if is_fs else 0.0
                row_dict["s2_2_cterm_nmd_escape_prob"] = 0.0
                row_dict["s2_2_inframe_3n_skip_prob"] = 0.0
                row_dict["s2_2_escaped_isoform_prob"] = 0.0
                if hp:
                    restored_eval_map[hp] = eid

            new_rows.append(row_dict)

    assert updated_existing == 145, f"Expected 145 existing updates, got {updated_existing}"
    assert len(new_rows) == 105, f"Expected 105 new rows, got {len(new_rows)}"

    df_new = pd.DataFrame(new_rows, columns=mst.columns)

    # Compute bit-exact float64 Track 1A/1B native 3D scores for the 49 new coding missense SNVs
    mis_new_mask = df_new["is_coding_missense"] == 1
    assert int(mis_new_mask.sum()) == 49, f"Expected 49 new coding missense SNVs, got {int(mis_new_mask.sum())}"
    sub_mis = df_new.loc[mis_new_mask].copy()
    sub_mis["evolutionary_conservation_s3"] = sub_mis["aa_pos"].astype(int).map(cons_key["evolutionary_conservation_s3"])
    sub_mis["observed_ortholog_aas"] = sub_mis["aa_pos"].astype(int).map(cons_key["observed_ortholog_aas"])
    sub_mis = compute_exact_native_3d_scores(sub_mis)
    for col in [
        "s1_burial_packing_3d", "s2_coiled_coil_heptad", "s3_conservation_gate",
        "s4_phi_interface_3d", "s5_catalytic_powerstroke_3d", "s6_dda_transport_3d",
        "s7_lis1_cortical_3d", "s8_mtbd_tubulin_3d", "s_3d_interface_max",
        "score_track1a_pure3d_det", "score_track1b_3d_cons_det", "pole_3d_mcd_prob_pure",
    ]:
        df_new.loc[mis_new_mask, col] = sub_mis[col].to_numpy()
        # Verify exact match with atlas275k_v2 on score_track1a_pure3d_det
    check_m = df_new.loc[mis_new_mask, ["pos", "ref", "alt", "score_track1a_pure3d_det"]].merge(
        atl[["pos", "ref", "alt", "score_track1a_pure3d_det"]], on=["pos", "ref", "alt"], suffixes=("_calc", "_atl")
    )
    max_3d_diff = float((check_m["score_track1a_pure3d_det_calc"] - check_m["score_track1a_pure3d_det_atl"]).abs().max())
    assert max_3d_diff < 1e-6, f"3D score parity check failed: {max_3d_diff}"

    # Mirror historical v2 columns for completeness
    df_new.loc[mis_new_mask, "d_track1a_pure3d_det"] = df_new.loc[mis_new_mask, "score_track1a_pure3d_det"]
    df_new.loc[mis_new_mask, "d_track1b_3d_cons_det"] = df_new.loc[mis_new_mask, "score_track1b_3d_cons_det"]

    # Concatenate and sort by (pos, ref, alt) or append deterministically
    mst_repaired = pd.concat([mst, df_new], ignore_index=True)
    assert len(mst_repaired) == 11938, f"Expected 11,938 rows, got {len(mst_repaired)}"
    assert mst_repaired["norm_key"].nunique() == len(mst_repaired), "Duplicate norm_key after repair!"

    # Recompute exact spatial_component_id and cv_fold_5
    mst_repaired = recompute_spatial_components_and_folds(mst_repaired)

    # Verify repaired core counts
    bm = mst_repaired[(mst_repaired["is_coding_missense"] == 1) & (mst_repaired["label_clinvar_1star"].notna())].copy()
    assert len(bm) == 368, f"Expected 368 benchmark controls, got {len(bm)}"
    n_p = int((bm["label_clinvar_1star"] == 1.0).sum())
    n_b = int((bm["label_clinvar_1star"] == 0.0).sum())
    assert n_p == 145 and n_b == 223, f"Expected 145 P / 223 B, got {n_p} P / {n_b} B"

    vus_mis = mst_repaired[
        (mst_repaired["is_coding_missense"] == 1)
        & (mst_repaired["clinical_tier_v2"] == "ClinVar_VUS_or_Conflicting")
        & (mst_repaired["ext_alphamissense"].notna())
        & (mst_repaired["ext_revel"].notna())
    ]
    n_vus = len(vus_mis)
    n_vus_ac0 = int((vus_mis["gnomad_ac"].fillna(0) == 0).sum())
    n_bm_comp = int(bm["spatial_component_id"].nunique())
    n_lab_all = int((mst_repaired["label_clinvar_1star"].notna() | mst_repaired["label_extended_clinical"].notna()).sum())
    n_lab_comp = int(mst_repaired.loc[mst_repaired["label_clinvar_1star"].notna() | mst_repaired["label_extended_clinical"].notna(), "spatial_component_id"].nunique())
    bm_ac0 = bm[bm["gnomad_ac"].fillna(0) == 0]
    n_ac0_p = int((bm_ac0["label_clinvar_1star"] == 1.0).sum())
    n_ac0_b = int((bm_ac0["label_clinvar_1star"] == 0.0).sum())
    n_ac0_comp = int(bm_ac0["spatial_component_id"].nunique())
    bm_2s = bm[bm["clinvar_stars"] >= 2]
    n_2s_p = int((bm_2s["label_clinvar_1star"] == 1.0).sum())
    n_2s_b = int((bm_2s["label_clinvar_1star"] == 0.0).sum())
    n_2s_comp = int(bm_2s["spatial_component_id"].nunique())

    # Write repaired master evaluation table (deterministic gzip mtime=0 for bit-exact SHA256)
    master_out_path = DATA_OUT / "Table_Full_Frozen_Master_Evaluation_v3.csv.gz"
    csv_bytes = mst_repaired.to_csv(index=False).encode("utf-8")
    with gzip.GzipFile(filename="", mode="wb", fileobj=open(master_out_path, "wb"), mtime=0) as gz:
        gz.write(csv_bytes)
    master_sha256 = hashlib.sha256(master_out_path.read_bytes()).hexdigest()

    # 2. Update clinvar_360_circularity_provenance.csv -> 368 rows
    circ_df = pd.read_csv(DATA_IN / "clinvar_360_circularity_provenance.csv")
    v5p = json.loads((DATA_IN / "clinvar_v5_provenance_360.json").read_text())
    existing_eids = set(circ_df["eval_id"].astype(str))
    added_circ = []
    for _, br in bm.iterrows():
        eid = str(br["eval_id"])
        if eid in existing_eids:
            continue
        vid = str(int(float(br["clinvar_uid"])))
        pm = prov11[vid]
        lbl = int(br["label_clinvar_1star"])
        c_ins = bool(pm["cites_insilico"])
        c_fs = bool(pm["cites_functional_or_seg"])
        c_dn = bool(pm["cites_denovo"])
        inc_no_ins = not c_ins
        exc_no_ins = "Included (no ClinVar SCV computational citation recorded)" if inc_no_ins else "Excluded (ClinVar SCV text cites computational prediction)"
        inc_alt = (lbl == 0) or c_fs or c_dn
        exc_alt = (
            "Included (benign control or pathogenic control citing functional/segregation/de-novo evidence)"
            if inc_alt
            else "Excluded (pathogenic control without recorded functional/segregation/de-novo evidence in ClinVar SCV text)"
        )
        added_circ.append({
            "eval_id": eid,
            "hgvs_p": str(br["hgvs_p"]),
            "label_clinvar_1star": lbl,
            "clinvar_stars": int(br["clinvar_stars"]),
            "clinvar_variation_id": int(vid),
            "review_status": pm["review_status"],
            "n_scv": int(pm["n_scv"]),
            "earliest_scv_created": pm["earliest_scv_created"],
            "cites_insilico": c_ins,
            "cites_functional_or_seg": c_fs,
            "cites_denovo": c_dn,
            "included_no_recorded_insilico_n225": inc_no_ins,
            "exclusion_reason_n225": exc_no_ins,
            "included_alt_evidence_p_vs_all_b_n316": inc_alt,
            "exclusion_reason_n316": exc_alt,
        })
        v5p[vid] = {
            "variation_id": vid,
            "date_created": pm["date_created"],
            "date_last_updated": pm["date_last_updated"],
            "earliest_scv_created": pm["earliest_scv_created"],
            "earliest_scv_eval": pm["earliest_scv_eval"],
            "last_evaluated": pm["last_evaluated"],
            "review_status": pm["review_status"],
            "n_scv": int(pm["n_scv"]),
            "cites_insilico": c_ins,
            "cites_functional_or_seg": c_fs,
            "cites_denovo": c_dn,
        }
    assert len(added_circ) == 8, f"Expected 8 added circularity rows, got {len(added_circ)}"
    circ_out = pd.concat([circ_df, pd.DataFrame(added_circ)], ignore_index=True)
    assert len(circ_out) == 368
    circ_out.to_csv(DATA_OUT / "clinvar_360_circularity_provenance.csv", index=False)
    (DATA_OUT / "clinvar_v5_provenance_360.json").write_text(json.dumps(v5p, indent=2) + "\n")

    # 3. Update gnomad_v2_v3_benign_membership.csv -> 368 rows
    gv_df = pd.read_csv(DATA_IN / "gnomad_v2_v3_benign_membership.csv")
    gv_eids = set(gv_df["eval_id"].astype(str))
    added_gv = []
    for _, br in bm.iterrows():
        eid = str(br["eval_id"])
        if eid in gv_eids:
            continue
        hp = str(br["hgvs_p"])
        lbl = int(br["label_clinvar_1star"])
        vid38 = f"14-{int(br['pos'])}-{br['ref']}-{br['alt']}"
        if hp in gnomad_lb4:
            in_v2 = bool(gnomad_lb4[hp]["in_v2_1_1"])
            in_v3 = bool(gnomad_lb4[hp]["in_v3_1_2"])
        else:
            in_v2, in_v3 = False, False
        added_gv.append({
            "eval_id": eid,
            "variant_id": vid38,
            "hgvs_p": hp,
            "label_clinvar_1star": lbl,
            "in_gnomad_v2_1": in_v2,
            "in_gnomad_v3_1": in_v3,
        })
    assert len(added_gv) == 8
    gv_out = pd.concat([gv_df, pd.DataFrame(added_gv)], ignore_index=True)
    assert len(gv_out) == 368
    gv_out.to_csv(DATA_OUT / "gnomad_v2_v3_benign_membership.csv", index=False)

    # 4. Update seed_inputs/Table_S1 (recompute exact ClinVar exon counts across all 78 exons)
    s1_out = s1_in.copy()
    plp_ex = mst_repaired[mst_repaired["label_clinvar_1star"] == 1.0].groupby("mapped_exon").size()
    blb_ex = mst_repaired[mst_repaired["label_clinvar_1star"] == 0.0].groupby("mapped_exon").size()
    vus_ex = mst_repaired[mst_repaired["clinical_tier_v2"] == "ClinVar_VUS_or_Conflicting"].groupby("mapped_exon").size()
    s1_out["n_clinvar_plp_1star"] = s1_out["exon_number"].map(plp_ex).fillna(0).astype(int)
    s1_out["n_clinvar_blb_1star"] = s1_out["exon_number"].map(blb_ex).fillna(0).astype(int)
    s1_out["n_clinvar_vus"] = s1_out["exon_number"].map(vus_ex).fillna(0).astype(int)
    s1_out.to_csv(DATA_OUT / "seed_inputs" / "Table_S1_78_Canonical_Exons_Symmetry_NMD_and_DualTrack_Summary.csv", index=False)

    # 5. Update seed_inputs/Table_S10B (p.Glu3048Lys ClinVar Conflicting)
    s10b = pd.read_csv(DATA_IN / "seed_inputs" / "Table_S10B_PerVariant_Phenotype_Curation_Provenance.csv")
    m_glu = s10b["hgvs_p"] == "p.Glu3048Lys"
    assert int(m_glu.sum()) == 1
    s10b.loc[m_glu, "clinvar_clinsig"] = "Conflicting classifications of pathogenicity"
    s10b.to_csv(DATA_OUT / "seed_inputs" / "Table_S10B_PerVariant_Phenotype_Curation_Provenance.csv", index=False)

    # 6. Update seed_inputs/Table_S11 (Hoang 2017: p.Tyr970Cys now In_Benchmark_ClinVar1Star!)
    s11 = pd.read_csv(DATA_IN / "seed_inputs" / "Table_S11_Hoang2017_SingleMolecule_Validation.csv")
    bm_aas = set(bm["aa_pos"].dropna().astype(int))
    bm_hgvsp = set(bm["hgvs_p"].dropna().astype(str))
    for i, hr in s11.iterrows():
        hp = str(hr["hgvs_p"])
        aa = int(hr["aa_pos"])
        min_d = min(abs(aa - ba) for ba in bm_aas)
        s11.at[i, "min_dist_to_benchmark_aa"] = float(min_d)
        if str(hr["assay_category"]) != "Single_Molecule_Motility_Assayed":
            continue
        if hp in bm_hgvsp:
            s11.at[i, "prediction_source"] = "Primary_OOF"
            s11.at[i, "clinvar_training_status"] = "In_Primary_ClinVar1Star_Training"
            s11.at[i, "benchmark_membership"] = "In_Benchmark_ClinVar1Star (n=6)"
        elif min_d <= 5:
            s11.at[i, "benchmark_membership"] = "Out_of_Benchmark_ProxNbr_SameComp (n=3)"
        else:
            s11.at[i, "benchmark_membership"] = "Out_of_Benchmark_Disjoint_Comp (n=3)"
    s11.to_csv(DATA_OUT / "seed_inputs" / "Table_S11_Hoang2017_SingleMolecule_Validation.csv", index=False)

    # 7. Update seed_inputs/Table_S18A (15 -> 18 ClinVar >=1* P/LP truncating variants)
    s18a = pd.read_csv(DATA_IN / "seed_inputs" / "Table_S18A_v6_15_ClinVar_PLP_Truncating_Provenance.csv")
    ptv_new_spec = [
        ("p.Arg3007Ter", "4851788", "NM_001376.5:c.9019C>T", "VCV004851788.1", "Likely pathogenic", 1, 1, 0),
        ("p.Arg3060fs", "4923200", "c.9178del", "VCV004923200.1", "Likely pathogenic", 1, 0, 0),
        ("p.Gln3156Ter", "2743787", "NM_001376.5:c.9466C>T", "VCV002743787.3", "Pathogenic", 1, 0, 0),
    ]
    ptv_rows = []
    for hp, vid, hc, vcv, cs, st, gac, esc in ptv_new_spec:
        pm = prov11[vid]
        ptv_rows.append({
            "eval_id": restored_eval_map[hp],
            "hgvs_c": hc,
            "hgvs_p": hp,
            "clinvar_accession": vcv,
            "clinvar_clinsig": cs,
            "clinvar_stars": st,
            "gnomad_ac": gac,
            "nmd_escape_zone": esc,
            "clinvar_origins": "; ".join(pm["origins"]) if pm["origins"] else "germline",
            "submitted_acmg_codes": "; ".join(pm["acmg_codes"]) if pm["acmg_codes"] else "None_in_comment",
            "clinvar_traits": "; ".join(pm["traits"]) if pm["traits"] else "not provided",
        })
    s18a_out = pd.concat([s18a, pd.DataFrame(ptv_rows)], ignore_index=True)
    # Sort by aa_pos extracted from hgvs_p
    s18a_out["_cdna"] = s18a_out["hgvs_c"].astype(str).str.extract(r"c\.(\d+)").astype(int)
    s18a_out = s18a_out.sort_values("_cdna").drop(columns=["_cdna"]).reset_index(drop=True)
    assert len(s18a_out) == 18
    s18a_out.to_csv(DATA_OUT / "seed_inputs" / "Table_S18A_v6_15_ClinVar_PLP_Truncating_Provenance.csv", index=False)

    # 8. Recompute Table_S14A benchmark rows directly on atlas275k_v2 + repaired master BEFORE deleting atlas!
    s14a = pd.read_csv(DATA_IN / "seed_inputs" / "Table_S14A_FullLocus_275613_SNV_Atlas_Summary_and_Benchmark.csv")
    snv_lab = mst_repaired[
        (mst_repaired["label_clinvar_1star"].notna())
        & (mst_repaired["ref"].str.len() == 1)
        & (mst_repaired["alt"].str.len() == 1)
    ].merge(
        atl[["pos", "ref", "alt", "spliceai_max_1d", "avi_phred", "fi_MERGED_SPLICING", "cadd_v17_phred", "ext_alphamissense", "ext_revel", "score_m3_compact_zeroag"]],
        on=["pos", "ref", "alt"],
        suffixes=("_m", "_a"),
    )
    snv_mis = snv_lab[snv_lab["is_coding_missense"] == 1]
    snv_int = snv_lab[snv_lab["consequence_v33"] == "intronic"]
    snv_nm = snv_lab[snv_lab["is_coding_missense"] == 0]
    assert len(snv_mis) == 368 and len(snv_int) == 948 and len(snv_nm) == 2500, (
        f"Unexpected S14A SNV counts: mis={len(snv_mis)}, int={len(snv_int)}, nm={len(snv_nm)}"
    )
    # Recompute exact AUROC/AP + bootstrap CIs
    s14_updates = {}
    for label_cat, sub_df, n_boot, use_grp, specs in [
        (
            "Coding missense SNVs (n = 368; 10,000 cluster bootstraps)",
            snv_mis,
            10000,
            True,
            [
                ("AlphaMissense", "ext_alphamissense_a"),
                ("REVEL", "ext_revel_a"),
                ("Compact model", "score_m3_compact_zeroag"),
                ("AlphaGenome AVI-PHRED", "avi_phred_a"),
                ("CADD v1.7", "cadd_v17_phred"),
            ],
        ),
        (
            "Intronic SNVs (n = 948; excl. 2 P & 109 B indels; 5,000 bootstraps)",
            snv_int,
            5000,
            False,
            [
                ("Five-model SpliceAI-10k", "spliceai_max_1d_a"),
                ("AlphaGenome AVI-PHRED", "avi_phred_a"),
                ("AlphaGenome splicing", "fi_MERGED_SPLICING"),
                ("CADD v1.7", "cadd_v17_phred"),
            ],
        ),
        (
            "All non-missense SNVs (n = 2,500; 7 intronic + 7 nonsense P; 5,000 bootstraps)",
            snv_nm,
            5000,
            False,
            [
                ("Five-model SpliceAI-10k", "spliceai_max_1d_a"),
                ("AlphaGenome AVI-PHRED", "avi_phred_a"),
                ("AlphaGenome splicing", "fi_MERGED_SPLICING"),
                ("CADD v1.7", "cadd_v17_phred"),
            ],
        ),
    ]:
        y_v = sub_df["label_clinvar_1star"].to_numpy(dtype=int)
        g_v = sub_df["spatial_component_id"].astype(str).to_numpy() if use_grp else None
        np_c, nb_c = int((y_v == 1).sum()), int((y_v == 0).sum())
        for met_name, col in specs:
            auc_pt, a_lo, a_hi, ap_pt, p_lo, p_hi = boot_auc_ap(y_v, sub_df[col].to_numpy(dtype=float), g_v, n_boot=n_boot)
            s14_updates[(label_cat.split(" (")[0], met_name)] = (
                label_cat, len(sub_df), f"{np_c} P / {nb_c:,} B",
                f"AUROC {auc_pt:.3f} ({a_lo:.3f}-{a_hi:.3f}); AP {ap_pt:.3f} ({p_lo:.3f}-{p_hi:.3f})",
                {"auc": auc_pt, "auc_lo": a_lo, "auc_hi": a_hi, "ap": ap_pt, "ap_lo": p_lo, "ap_hi": p_hi, "n_p": np_c, "n_b": nb_c},
            )
    # Apply to s14a DataFrame
    for idx, row in s14a.iterrows():
        if str(row["section"]) == "ClinVar_1Star_SNV_Benchmark":
            pref = str(row["category"]).split(" (")[0]
            met = str(row["metric_or_label"])
            if (pref, met) in s14_updates:
                cat_new, n_new, sec_new, notes_new, _ = s14_updates[(pref, met)]
                s14a.at[idx, "category"] = cat_new
                s14a.at[idx, "n_snvs"] = n_new
                s14a.at[idx, "pct_or_secondary"] = sec_new
                # find the last column (notes / metric text)
                s14a.iat[idx, -1] = notes_new
    s14a.to_csv(DATA_OUT / "seed_inputs" / "Table_S14A_FullLocus_275613_SNV_Atlas_Summary_and_Benchmark.csv", index=False)

    # Also save intronic SpliceAI benchmark raw slice (948 rows) for run_v8_gim_analyses_v9_5.py!
    snv_int_out = snv_int[["eval_id", "pos", "ref", "alt", "hgvs_c", "clinvar_accession", "clinvar_clinsig", "clinvar_stars", "label_clinvar_1star", "spliceai_max_1d_a", "avi_phred_a", "fi_MERGED_SPLICING", "cadd_v17_phred"]].rename(
        columns={"spliceai_max_1d_a": "spliceai_max_1d", "avi_phred_a": "avi_phred"}
    )
    snv_int_out.to_csv(DATA_OUT / "v9_5_intronic_benchmark_948.csv", index=False)

    # Save exact 11-variant AG2 input panel for Step 2!
    ag2_targets = [
        "p.Gln967Arg", "p.Ile969Thr", "p.Tyr970Cys", "p.Gly3019Ser",
        "p.Arg2977Gln", "p.Val3064Ile", "p.Ser3111Thr", "p.Arg3140Trp",
        "p.Ile969Ser", "p.Val3017Met", "p.Ser3111Gly",
    ]
    ag2_df = mst_repaired[mst_repaired["hgvs_p"].isin(ag2_targets)].merge(
        atl[["pos", "ref", "alt", "variant_id", "fi_MERGED_SPLICING", "fi_MAX_ABS_RNA_SEQ", "top_modality"]],
        on=["pos", "ref", "alt"],
        how="left",
    )
    assert len(ag2_df) == 11, f"Expected 11 AG2 target variants, got {len(ag2_df)}"
    ag2_df[["eval_id", "variant_id", "pos", "ref", "alt", "mapped_exon", "hgvs_c", "hgvs_p", "aa_pos", "fine_domain", "major_region", "clinvar_accession", "clinvar_clinsig", "clinvar_stars", "label_clinvar_1star", "clinical_tier_v2", "gnomad_ac", "ext_alphamissense", "ext_revel", "spliceai_max_1d", "fi_MERGED_SPLICING", "fi_MAX_ABS_RNA_SEQ"]].to_csv(
        DATA_OUT / "v9_5_ag2_targets_11.csv", index=False
    )

    # Immediately delete the 51 MB atlas275k_v2.parquet from /tmp!
    atlas_p = STAGE_TMP / "atlas275k_v2.parquet"
    if atlas_p.exists():
        atlas_p.unlink()

    manifest = {
        "version": "v9.5.0",
        "repair_summary": {
            "total_multigene_cnv_parquet_rows": int(len(cnv)),
            "genuine_nm001376_small_variants_restored": 250,
            "genuine_multigene_cnvs_still_excluded": 51,
            "existing_master_rows_updated": updated_existing,
            "new_master_rows_appended": len(new_rows),
            "master_rows_v9_4_21": 11833,
            "master_rows_v9_5_0": int(len(mst_repaired)),
            "master_sha256_v9_5_0": master_sha256,
            "max_3d_score_parity_diff_vs_atlas": max_3d_diff,
        },
        "repaired_cohorts": {
            "coding_missense_total": int((mst_repaired["is_coding_missense"] == 1).sum()),
            "coding_missense_dbnsfp_scored": int(((mst_repaired["is_coding_missense"] == 1) & mst_repaired["ext_alphamissense"].notna()).sum()),
            "benchmark_1star_total": 368,
            "benchmark_1star_plp": n_p,
            "benchmark_1star_blb": n_b,
            "benchmark_1star_spatial_components": n_bm_comp,
            "benchmark_ac0_total": len(bm_ac0),
            "benchmark_ac0_plp": n_ac0_p,
            "benchmark_ac0_blb": n_ac0_b,
            "benchmark_ac0_components": n_ac0_comp,
            "benchmark_2star_total": len(bm_2s),
            "benchmark_2star_plp": n_2s_p,
            "benchmark_2star_blb": n_2s_b,
            "benchmark_2star_components": n_2s_comp,
            "vus_conflicting_missense_total": n_vus,
            "vus_conflicting_missense_ac0": n_vus_ac0,
            "vus_conflicting_includes_vushigh_pPro974Arg": True,
            "blb_0star_missense_total": int(((mst_repaired["is_coding_missense"] == 1) & (mst_repaired["clinical_tier_v2"] == "ClinVar_BLB_0Star")).sum()),
            "labeled_all_total": n_lab_all,
            "labeled_all_components": n_lab_comp,
            "clinvar_1star_ptvs": 18,
            "intronic_1star_snv_benchmark": 948,
            "nonmissense_1star_snv_benchmark": 2500,
        },
        "exon_counts_repaired": s1_out[s1_out["exon_number"].isin([11, 46, 47, 48])][
            ["exon_number", "n_clinvar_plp_1star", "n_clinvar_blb_1star", "n_clinvar_vus"]
        ].to_dict(orient="records"),
        "s14a_recomputed_benchmarks": {f"{k[0]} | {k[1]}": v[4] for k, v in s14_updates.items()},
        "restored_benchmark_8": bm[bm["hgvs_p"].isin(ag2_targets[:8])][
            ["eval_id", "hgvs_p", "mapped_exon", "clinvar_accession", "clinvar_clinsig", "clinvar_stars", "gnomad_ac", "ext_alphamissense", "ext_revel", "score_track1a_pure3d_det", "spatial_component_id", "cv_fold_5"]
        ].to_dict(orient="records"),
        "circularity_counts": {
            "n_no_recorded_insilico": int(circ_out["included_no_recorded_insilico_n225"].sum()),
            "n_alt_evidence_p_vs_all_b": int(circ_out["included_alt_evidence_p_vs_all_b_n316"].sum()),
        },
        "gnomad_v2v3_benign_counts": {
            "total_b": int((gv_out["label_clinvar_1star"] == 0).sum()),
            "in_v2_or_v3": int(((gv_out["label_clinvar_1star"] == 0) & (gv_out["in_gnomad_v2_1"] | gv_out["in_gnomad_v3_1"])).sum()),
            "v2_v3_absent": int(((gv_out["label_clinvar_1star"] == 0) & (~gv_out["in_gnomad_v2_1"]) & (~gv_out["in_gnomad_v3_1"])).sum()),
        },
        "hoang_12_strata": s11[s11["assay_category"] == "Single_Molecule_Motility_Assayed"]["benchmark_membership"].value_counts().to_dict(),
    }
    (DATA_OUT / "v9_5_repair_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
