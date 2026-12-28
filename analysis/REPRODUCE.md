# Offline Reproduction Guide: DYNC1H1 Human Genomics (v9.4.21)

This guide distinguishes three execution levels from an unpacked copy of
`DYNC1H1_HumanGenomics_v9_4_21_Complete_Review_Archive_2026.zip`:
1. **Standalone offline verification & model recomputation** from bundled primary data (steps 2–6).
2. **Offline figure re-rendering** from archived result tables for Figures 2, 4–6, S1–S2, and Graphical Abstract,
   plus lossless multi-format export of the bundled 600-DPI master assets for Figures 1, 3, and S3 (step 7).
3. **Live AlphaGenome 2 API inference and raw AG2 ZIP re-aggregation** (step 8; requires an authenticated
   AlphaGenome 2 API key or the separately archived raw AG2 ZIP outputs; all derived 486-allele, 13-pilot,
   17-track, 193-GTEx, and Table S17–S19 outputs are already bundled in `03_Integrative_Model_Outputs_v9/`).

## 1. Environment setup

Reference environment: Python 3.14.7, NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1, scikit-learn 1.10.0.

```bash
cd DYNC1H1_HumanGenomics_v9_4_21_Complete_Review_Archive_2026/04_Reproducible_Code_CC_BY_NC_4_0
python3 -m pip install -r requirements.txt
```

## 2. Standalone archive verification (no matplotlib required)

```bash
python3 verify_v9_humgenomics_release.py --archive-zip ../../DYNC1H1_HumanGenomics_v9_4_21_Complete_Review_Archive_2026.zip
```

## 3. Recompute integrative modeling & core Table S16 rows from bundled primary inputs

```bash
python3 run_v9_integrative_and_s16.py
```

## 4. Recompute monomer/homodimer/partner-complex 3D ablations, MH-OR bootstraps, ensemble ablations, nested 99%-specificity CV, 15/30-AA, symmetric 50-group 3D-CV, 19-group joint CV, and MCD stratification

```bash
python3 run_v9_1_1_option_a_analyses.py
```

## 5. Recompute AC = 0 BP4 leave-one-component-out and 1,000,000-resample cluster-bootstrap sensitivities

```bash
python3 compute_v9_0_1_sensitivities.py
```

## 6. Recompute calibration, population-overlap, functional, LoF, and splicing metrics & tables (offline snapshots)

Note: `freeze_v8_gim_tables.py` generates the pre-v9 base tables prior to v9 post-processing
(such as adding the Koopman oracle row in `Table_S4` and cross-reference alignment) applied in `02_Tables_and_Summary_Data/`.

```bash
python3 run_v8_gim_analyses.py --offline-snapshots --no-workspace-results-write
python3 freeze_v8_gim_tables.py
```

## 7. Re-render Figures 2, 4–6, S1–S2 & Graphical Abstract from archived outputs and export Figures 1, 3, and S3 master assets

```bash
python3 render_v9_nejm_figures.py --fig-dir reproduced_figures
```

## 8. Level 3 (External Raw AG2 Archives Only): Re-aggregate paired AlphaGenome 2 model extensions, GTEx eQTL bootstraps, donor-loss audit & Tables S17–S19

Not required for offline archive reproduction (all derived AG2 CSV/JSON summaries are pre-bundled in `03_Integrative_Model_Outputs_v9/`).
When the separately archived raw AlphaGenome 2 ZIP bundles are placed in the parent workspace, run:

```bash
python3 run_v9_2_alphagenome2_integration.py
```
