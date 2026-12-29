#!/usr/bin/env python3
"""Independent offline verification script for the DYNC1H1 HGG Advances v9.5.0 Zenodo review archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify integrity and summary metrics of the v9.5.0 review archive.")
    ap.add_argument("--archive-zip", type=Path, required=True, help="Path to DYNC1H1_HGG_Advances_v9_5_0_Complete_Review_Archive_2026.zip")
    args = ap.parse_args()

    zp = args.archive_zip
    assert zp.exists(), f"Archive not found: {zp}"

    with zipfile.ZipFile(zp, "r") as zf:
        bad = zf.testzip()
        assert bad is None, f"Corrupt ZIP entry: {bad}"
        names = set(zf.namelist())

        # Check required core artifacts
        required = [
            "01_Manuscript_and_Tables/HGG_Advances_Main_Tables_1_and_2_CC_BY_4_0.xlsx",
            "01_Manuscript_and_Tables/HGG_Advances_Supplemental_Tables_S1_to_S20_CC_BY_4_0.xlsx",
            "01_Manuscript_and_Tables/HGG_Advances_Supplemental_Data_Upstream_and_AlphaGenome2_ReviewOnly.xlsx",
            "02_Frozen_Data_v9_5_0/Table_Full_Frozen_Master_Evaluation_v3.csv.gz",
            "03_Verified_Outputs_v9_5_0/out_v9/v9_integrative_summary.json",
            "03_Verified_Outputs_v9_5_0/out_v9/v9_1_1_option_a_checks.json",
            "03_Verified_Outputs_v9_5_0/out_v9_2/v9_2_alphagenome2_summary.json",
        ]
        for req in required:
            assert req in names, f"Missing required archive entry: {req}"

        # Verify sealed master SHA-256 and determinism
        v9_sum = json.loads(zf.read("03_Verified_Outputs_v9_5_0/out_v9/v9_integrative_summary.json"))
        v911 = json.loads(zf.read("03_Verified_Outputs_v9_5_0/out_v9/v9_1_1_option_a_checks.json"))
        v92 = json.loads(zf.read("03_Verified_Outputs_v9_5_0/out_v9_2/v9_2_alphagenome2_summary.json"))

        master_sha = hashlib.sha256(zf.read("02_Frozen_Data_v9_5_0/Table_Full_Frozen_Master_Evaluation_v3.csv.gz")).hexdigest()
        assert master_sha == v9_sum["master_sha256"], "Master table SHA-256 mismatch"
        assert v9_sum["n_benchmark"] == 368
        assert v9_sum["n_spatial_groups"] == 89
        assert v9_sum["n_all_missense"] == 4435
        assert v9_sum["n_scored_missense"] == 4427
        assert v9_sum["cold_run_determinism_max_abs_diff"] == 0.0
        assert v92["baseline_max_abs_err"] == 0.0
        assert v92["inventory"]["n_distinct_missense_evaluated"] == 497

        # Verify zero plot/audit/build scripts leaked
        for nm in names:
            bn = Path(nm).name.lower()
            assert not any(bn.startswith(p) for p in ("plot_", "audit_", "build_", "generate_", "lint_", "package_")), f"Unexpected script: {nm}"

    print(json.dumps({
        "status": "VERIFIED_V9_5_0_HGG_ADVANCES_OK",
        "archive": str(zp),
        "zip_entries": len(names),
        "master_sha256": master_sha,
        "benchmark_controls": v9_sum["n_benchmark"],
        "sequence_proximity_groups": v9_sum["n_spatial_groups"],
        "ensemble_auroc_52group_3d": round(v911["spatial_3d_union_cv_10A"]["models"]["Ensemble"]["auroc"], 4),
        "ensemble_auroc_20group_joint": round(v911["joint_1d30_3d10_union_cv"]["models"]["Ensemble"]["auroc"], 4),
        "ag2_missense_evaluated": v92["inventory"]["n_distinct_missense_evaluated"],
        "determinism_max_abs_diff": v9_sum["cold_run_determinism_max_abs_diff"],
    }, indent=2))


if __name__ == "__main__":
    main()
