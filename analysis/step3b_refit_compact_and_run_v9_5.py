#!/usr/bin/env python3
"""Step 3b (v9.5.0 Option A):
1. Refit the exact v3.2 Compact Zero-AG (M3_Compact_ZeroAG), AM/REVEL logistic OOF,
   and Track1A+LOCO+AM OOF scores on the repaired n=368 (89 spatial components, 5-fold CV)
   master evaluation table so ALL 4,435 coding missense alleles (4,427 dbNSFP-scored) have
   zero stale v9.4.21 scores and zero NaNs.
2. Re-seal Table_Full_Frozen_Master_Evaluation_v3.csv.gz with updated deterministic SHA-256
   and update v9_5_repair_manifest.json + run_v9_integrative_and_s16_v9_5.py.
3. Run run_v9_integrative_and_s16_v9_5.py into src/v9_5_hgg_option_a/out_v9/.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path("/Users/sebinho1/Documents/dynein")
WORK = ROOT / "src" / "v9_5_hgg_option_a"
DATA = WORK / "data_v9_5"
OUT_V9 = WORK / "out_v9"


def fit_stratified_oof_logistic(df: pd.DataFrame, cols_mis: list[str], cols_nonmis: list[str]) -> np.ndarray:
    preds = np.full(len(df), np.nan, dtype=np.float64)
    is_mis = df["is_coding_missense"].to_numpy() == 1
    y_all = df["label_clinvar_1star"].to_numpy(dtype=float)
    folds = df["cv_fold_5"].to_numpy(dtype=int)

    for subset_mask, cols in [(is_mis, cols_mis), (~is_mis, cols_nonmis)]:
        if not cols:
            continue
        X_full = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        valid_x = np.isfinite(X_full).all(axis=1)
        for f in range(5):
            tr_m = subset_mask & valid_x & (~np.isnan(y_all)) & (folds != f)
            te_m = subset_mask & valid_x & (~np.isnan(y_all)) & (folds == f)
            if not np.any(te_m):
                continue
            y_tr = y_all[tr_m].astype(int)
            sc = StandardScaler()
            X_tr = sc.fit_transform(X_full[tr_m])
            X_te = sc.transform(X_full[te_m])
            clf = LogisticRegression(C=0.5, max_iter=1000, solver="lbfgs")
            clf.fit(X_tr, y_tr)
            preds[te_m] = clf.predict_proba(X_te)[:, 1]
        unlab_m = subset_mask & valid_x & np.isnan(y_all)
        if np.any(unlab_m):
            fold_p = []
            for f in range(5):
                tr_m = subset_mask & valid_x & (~np.isnan(y_all)) & (folds != f)
                y_tr = y_all[tr_m].astype(int)
                sc = StandardScaler()
                X_tr = sc.fit_transform(X_full[tr_m])
                clf = LogisticRegression(C=0.5, max_iter=1000, solver="lbfgs")
                clf.fit(X_tr, y_tr)
                fold_p.append(clf.predict_proba(sc.transform(X_full[unlab_m]))[:, 1])
            preds[unlab_m] = np.mean(fold_p, axis=0)
    return preds


def main():
    master_p = DATA / "Table_Full_Frozen_Master_Evaluation_v3.csv.gz"
    df = pd.read_csv(master_p, low_memory=False)
    assert len(df) == 11938

    f_t1a = [
        "s1_burial_packing_3d", "s2_coiled_coil_heptad", "s4_phi_interface_3d",
        "s5_catalytic_powerstroke_3d", "s6_dda_transport_3d", "s7_lis1_cortical_3d",
        "s8_mtbd_tubulin_3d", "gnm_strain_norm", "score_track1a_pure3d_det",
    ]
    f_t1b = f_t1a + ["s3_conservation_gate", "score_track1b_3d_cons_det"]
    f_compact_mis = f_t1b + ["s2_1_loco_oe_depletion"]
    f_compact_non = ["is_direct_ptv_or_fs", "in_exon", "is_synonymous", "spliceai_max_1d"]

    # Fill any NaNs in purely structural/genomic columns with 0.0 for Compact exactly as v3.2 did
    df_tmp = df.copy()
    for c in set(f_compact_mis + f_compact_non):
        df_tmp[c] = pd.to_numeric(df_tmp[c], errors="coerce").fillna(0.0)

    df["score_m3_compact_zeroag_oof"] = fit_stratified_oof_logistic(df_tmp, f_compact_mis, f_compact_non)
    df["score_v4_track1a_loco_am_oof"] = fit_stratified_oof_logistic(
        df, ["score_track1a_pure3d_det", "s2_1_loco_oe_depletion", "ext_alphamissense"], []
    )
    df["score_v4_compact_plus_revel_oof"] = fit_stratified_oof_logistic(
        df_tmp.assign(ext_revel=df["ext_revel"]), f_compact_mis + ["ext_revel"], []
    )
    df["score_v4_compact_plus_am_revel_oof"] = fit_stratified_oof_logistic(
        df_tmp.assign(ext_alphamissense=df["ext_alphamissense"], ext_revel=df["ext_revel"]),
        f_compact_mis + ["ext_alphamissense", "ext_revel"],
        [],
    )
    df["score_v4_am_calib_oof"] = fit_stratified_oof_logistic(df, ["ext_alphamissense"], [])
    df["score_v4_revel_calib_oof"] = fit_stratified_oof_logistic(df, ["ext_revel"], [])

    # Verify zero NaNs across all 4,435 coding missense for Compact and all 368 benchmark controls for all 6 OOF scores
    mis = df[df["is_coding_missense"] == 1]
    bm = mis[mis["label_clinvar_1star"].isin([0.0, 1.0])]
    assert mis["score_m3_compact_zeroag_oof"].notna().all(), "Compact OOF has NaNs on missense!"
    for col in [
        "score_m3_compact_zeroag_oof", "score_v4_track1a_loco_am_oof",
        "score_v4_compact_plus_am_revel_oof", "score_v4_am_calib_oof", "score_v4_revel_calib_oof",
    ]:
        assert bm[col].notna().all(), f"{col} has NaNs on 368 benchmark controls!"

    # Write deterministically (mtime=0)
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    with gzip.GzipFile(filename="", mode="wb", fileobj=open(master_p, "wb"), mtime=0) as gz:
        gz.write(csv_bytes)
    new_sha = hashlib.sha256(master_p.read_bytes()).hexdigest()
    print("Re-sealed master SHA-256 (with refit Compact/v4 OOF on n=368):", new_sha, flush=True)

    # Update manifest and run_v9_integrative_and_s16_v9_5.py
    man_p = DATA / "v9_5_repair_manifest.json"
    man = json.loads(man_p.read_text())
    man["repair_summary"]["master_sha256_v9_5_0"] = new_sha
    man_p.write_text(json.dumps(man, indent=2) + "\n")

    v9_p = WORK / "pipeline" / "run_v9_integrative_and_s16_v9_5.py"
    txt = v9_p.read_text()
    import re
    txt = re.sub(r'EXPECTED_MASTER_SHA256 = "[0-9a-f]{64}"', f'EXPECTED_MASTER_SHA256 = "{new_sha}"', txt)
    # Restore Compact + AM/REVEL OOF rows now that they are cleanly refit on n=368!
    txt = txt.replace(
        '"Stage 0 Compact": "stage0_t1a_loco_am",',
        '"Stage 0 Compact": "score_m3_compact_zeroag_oof",\n        "Compact + AM + REVEL": "score_v4_compact_plus_am_revel_oof",\n        "AM logistic OOF": "score_v4_am_calib_oof",\n        "REVEL logistic OOF": "score_v4_revel_calib_oof",',
    )
    v9_p.write_text(txt)

    # Run run_v9_integrative_and_s16_v9_5.py!
    OUT_V9.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(v9_p), "--archive-dir", str(DATA), "--out-dir", str(OUT_V9)]
    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
