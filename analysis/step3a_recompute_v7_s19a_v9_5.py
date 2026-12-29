#!/usr/bin/env python3
"""Step 3a (v9.5.0 Option A): Recompute Table_S19A (Pejaver W=50, acmgscaler Exact,
acmgscaler 89-Cluster CompBoot5%, acmgscaler Logit-CompBoot5%) on the repaired n=368
(145 P / 223 B, 89 spatial components) cohort using the verbatim v7 calibration engine.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from typing import Any
import numpy as np
import pandas as pd

ROOT = Path("/Users/sebinho1/Documents/dynein")
sys.path.insert(0, str(ROOT / "src" / "v7_calibration_audit"))
import run_v7_three_method_calibration_audit as v7  # noqa: E402

_v5_code = (ROOT / "src" / "v3_revision" / "run_v5_0_recalibration_and_audit.py").read_text(encoding="utf-8")
_ns: dict[str, Any] = {}
_fs = _v5_code.find("def pejaver_local_calibration_v5")
_fe = _v5_code.find("\ndef ", _fs + 10)
exec(
    "import numpy as np\nfrom typing import Any\nfrom scipy.stats import beta as scipy_beta\n"
    "PEJAVER_LR_SUP=2.406\nPEJAVER_LR_MOD=5.790\nPEJAVER_LR_STR=33.53\n" + _v5_code[_fs:_fe],
    _ns,
)
pejaver_w50 = _ns["pejaver_local_calibration_v5"]

WORK = ROOT / "src" / "v9_5_hgg_option_a"
DATA = WORK / "data_v9_5"


def main():
    df = pd.read_csv(DATA / "Table_Full_Frozen_Master_Evaluation_v3.csv.gz", low_memory=False)
    prov = json.loads((DATA / "clinvar_v5_provenance_360.json").read_text())
    bm = df[(df["is_coding_missense"] == 1) & (df["label_clinvar_1star"].isin([0.0, 1.0]))].copy().reset_index(drop=True)
    assert len(bm) == 368 and int((bm["label_clinvar_1star"] == 1.0).sum()) == 145 and int((bm["label_clinvar_1star"] == 0.0).sum()) == 223
    assert bm["spatial_component_id"].nunique() == 89

    mask_no2ac0 = ~bm["hgvs_p"].astype(str).str.contains("Leu2762Gln|Asp3546Gly")
    insilico_ids = set()
    for k, v in prov.items():
        if isinstance(v, dict) and v.get("cites_insilico"):
            insilico_ids.add(str(k))
    mask_no_insilico = ~(
        bm["eval_id"].astype(str).isin(insilico_ids)
        | bm["clinvar_accession"].astype(str).isin(insilico_ids)
        | bm["clinvar_uid"].astype(str).str.replace(".0", "", regex=False).isin(insilico_ids)
    )
    mask_2star = bm["clinvar_stars"].astype(float) >= 2.0
    mask_gnomad_ac0 = bm["gnomad_ac"].fillna(0).astype(float) == 0.0

    print(
        f"v9.5.0 Regimes: full={len(bm)}, no2AC0={int(mask_no2ac0.sum())}, "
        f"noInSilico={int(mask_no_insilico.sum())}, >=2star={int(mask_2star.sum())}, "
        f"gnomAD_AC0={int(mask_gnomad_ac0.sum())} "
        f"(P={int((bm['label_clinvar_1star'][mask_gnomad_ac0]==1).sum())}, B={int((bm['label_clinvar_1star'][mask_gnomad_ac0]==0).sum())})",
        flush=True,
    )

    # Note: Keep regime naming backward-compatible with freeze_v8_gim_tables / run_v8_gim_analyses keys
    # while storing exact repaired n_p / n_b counts!
    regimes = [
        ("Full_n368", np.ones(len(bm), dtype=bool), 50),
        ("Excl_2_AC0_LB_n366", mask_no2ac0.values, 50),
        (f"No_InSilico_SCV_n{int(mask_no_insilico.sum())}", mask_no_insilico.values, 40),
        ("ClinVar_2Star_n91", mask_2star.values, 30),
        ("gnomAD_Absent_n161", mask_gnomad_ac0.values, 40),
    ]
    predictors = [
        ("AlphaMissense", "ext_alphamissense", True, True),
        ("REVEL", "ext_revel", True, True),
        ("BayesDel_noAF", "ext_bayesdel_noaf", True, False),
        ("MPC", "ext_mpc", True, False),
        ("ESM1b_raw", "ext_esm1b_raw", False, False),
    ]

    summary_rows = []
    for pname, col, hi_p, is_unit_interval in predictors:
        print(f"=== Calibrating {pname} on n=368 (89 components) ===", flush=True)
        for rname, rmask, w_pej in regimes:
            sub = bm[rmask]
            vals = sub[col].astype(float).values
            ys = sub["label_clinvar_1star"].astype(int).values
            cs = sub["spatial_component_id"].astype(str).values
            ok = np.isfinite(vals)
            vals, ys, cs = vals[ok], ys[ok], cs[ok]

            s_ori = vals if hi_p else -vals
            res_p = pejaver_w50(s_ori, ys, cs, window_size=w_pej, n_boot=5000, seed=42, higher_is_pathogenic=hi_p)
            summary_rows.append({
                "predictor": pname, "regime": rname, "method": f"Pejaver_W{w_pej}_CompBoot5pct_0p0441",
                "n_p": int(ys.sum()), "n_b": int((1 - ys).sum()),
                "pp3_sup": res_p.get("pp3_sup"), "pp3_mod": res_p.get("pp3_mod"), "pp3_str": res_p.get("pp3_str"),
                "bp4_sup": res_p.get("bp4_sup"), "bp4_mod": res_p.get("bp4_mod"),
            })

            res_a = v7.run_acmgscaler(vals, ys, cs, prior=0.0441, n_boot=1000, seed=42, mode="exact_r")
            t = res_a["thresholds"]
            summary_rows.append({
                "predictor": pname, "regime": rname, "method": "acmgscaler_Exact_0p0441",
                "n_p": res_a["n_p"], "n_b": res_a["n_b"],
                "pp3_sup": t["Pathogenic-Supporting"]["conservative_bound"],
                "pp3_mod": t["Pathogenic-Moderate"]["conservative_bound"],
                "pp3_str": t["Pathogenic-Strong"]["conservative_bound"],
                "bp4_sup": t["Benign-Supporting"]["conservative_bound"],
                "bp4_mod": t["Benign-Moderate"]["conservative_bound"],
                "bw_p": res_a["bw_p"], "bw_b": res_a["bw_b"],
                "pp3_mod_point": t["Pathogenic-Moderate"]["point_median"],
                "bp4_sup_point": t["Benign-Supporting"]["point_median"],
            })

            res_ac = v7.run_acmgscaler(vals, ys, cs, prior=0.0441, n_boot=1000, seed=42, mode="comp_boot_5pct")
            tc = res_ac["thresholds"]
            summary_rows.append({
                "predictor": pname, "regime": rname, "method": "acmgscaler_CompBoot5pct_0p0441",
                "n_p": res_ac["n_p"], "n_b": res_ac["n_b"],
                "pp3_sup": tc["Pathogenic-Supporting"]["conservative_bound"],
                "pp3_mod": tc["Pathogenic-Moderate"]["conservative_bound"],
                "pp3_str": tc["Pathogenic-Strong"]["conservative_bound"],
                "bp4_sup": tc["Benign-Supporting"]["conservative_bound"],
                "bp4_mod": tc["Benign-Moderate"]["conservative_bound"],
                "pp3_mod_point": tc["Pathogenic-Moderate"]["point_median"],
                "bp4_sup_point": tc["Benign-Supporting"]["point_median"],
            })

            if is_unit_interval and rname in ("Full_n368", "Excl_2_AC0_LB_n366"):
                res_al = v7.run_acmgscaler(vals, ys, cs, prior=0.0441, n_boot=1000, seed=42, mode="logit_comp_boot_5pct")
                tl = res_al["thresholds"]
                summary_rows.append({
                    "predictor": pname, "regime": rname, "method": "acmgscaler_Logit_CompBoot5pct_0p0441",
                    "n_p": res_al["n_p"], "n_b": res_al["n_b"],
                    "pp3_sup": tl["Pathogenic-Supporting"]["conservative_bound"],
                    "pp3_mod": tl["Pathogenic-Moderate"]["conservative_bound"],
                    "pp3_str": tl["Pathogenic-Strong"]["conservative_bound"],
                    "bp4_sup": tl["Benign-Supporting"]["conservative_bound"],
                    "bp4_mod": tl["Benign-Moderate"]["conservative_bound"],
                    "pp3_mod_point": tl["Pathogenic-Moderate"]["point_median"],
                    "bp4_sup_point": tl["Benign-Supporting"]["point_median"],
                })

            if rname == "Full_n368":
                res_a10 = v7.run_acmgscaler(vals, ys, cs, prior=0.10, n_boot=1000, seed=42, mode="exact_r")
                t10 = res_a10["thresholds"]
                summary_rows.append({
                    "predictor": pname, "regime": rname, "method": "acmgscaler_Exact_prior0p10",
                    "n_p": res_a10["n_p"], "n_b": res_a10["n_b"],
                    "pp3_sup": t10["Pathogenic-Supporting"]["conservative_bound"],
                    "pp3_mod": t10["Pathogenic-Moderate"]["conservative_bound"],
                    "pp3_str": t10["Pathogenic-Strong"]["conservative_bound"],
                    "bp4_sup": t10["Benign-Supporting"]["conservative_bound"],
                    "bp4_mod": t10["Benign-Moderate"]["conservative_bound"],
                })

    out_df = pd.DataFrame(summary_rows)
    out_p = DATA / "seed_inputs" / "Table_S19A_v7_ThreeMethod_Calibration_Comparison.csv"
    out_df.to_csv(out_p, index=False)
    print("\n=== v9.5.0 FULL_n368 CALIBRATION SUMMARY (AlphaMissense & REVEL) ===")
    print(out_df[(out_df["regime"] == "Full_n368") & (out_df["predictor"].isin(["AlphaMissense", "REVEL"]))][
        ["predictor", "method", "pp3_sup", "pp3_mod", "pp3_str", "bp4_sup", "bp4_mod"]
    ].to_string(index=False))
    print("\nSaved:", out_p, "rows=", len(out_df))


if __name__ == "__main__":
    main()
