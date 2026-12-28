# Reproducible Analysis & Verification Scripts (`v9.4.21`)

This directory contains exclusively the `7` author-written Python scripts required for mathematical, statistical, biophysical, and archive-integrity verification of *Two-state quaternary modeling reveals binding-partner pathogenicity alongside integrative prioritization and ACMG/AMP calibration in DYNC1H1* (Sebahattin Cirak, MD; `CC-BY-NC-4.0`). Manuscript-packaging and figure-plotting scripts are intentionally excluded from this public repository.

## Included Scripts (`7`)

* `verify_v9_humgenomics_release.py`: Standalone offline archive verifier (bijective SHA-256 manifest, CSV-to-Excel parity, OOXML/metadata checks, negative tamper detection).
* `run_v9_integrative_and_s16.py`: Nested sequence-proximity grouped cross-validation (`5 outer x 4 inner folds` across 86 sequence-proximity groups) for the baseline integrative model, monotone gradient boosting, domain-interaction spline, four-model integrative ensemble, temporal 2022-to-2023 split, structural ablations (`Table S16`), and phenotype models (`50 x 5` repeated grouped CV).
* `run_v9_1_1_option_a_analyses.py`: Symmetric `50`-group 3D-contact-union CV (`0.9869`), symmetric `19`-group joint `30-AA + 3D` CV (`0.9875`), exact 9,292-AA homodimer vs. 4,646-AA monomer Kirchhoff GNM, clean extrinsic partner decomposition (`0.8557`), baseline regularization audits, strict nested high-specificity operating points (`Table 2`), and unified 41-group MCD models (`Table S16B`).
* `compute_v9_0_1_sensitivities.py`: Boundary-valid Koopman (1984) and Haldane-Katz `AC = 0` local LR bounds (`Table S4`), leave-one-component-out checks, and multi-calibrator sensitivity audits.
* `run_v8_gim_analyses.py` & `freeze_v8_gim_tables.py`: Multi-method ACMG/AMP calibration (PredictMD, `acmgscaler` Exact/Cluster/Logit-Cluster, matched Platt, Logit-SkewNormal, Pejaver W=50), 1,000,000-resample `AC = 0` local LR bounds, BP4 Policy 1 to 3 point-balance transitions, canonical MANE Select LoF audit, and full-locus splicing checks.
* `run_v9_2_alphagenome2_integration.py`: Paired AlphaGenome 2 1-Mb sequence evaluation across 486 unique missense alleles and 89 intragenic GTEx eQTL SNVs (`17` GTEx + ENCODE RNA-seq tracks), paired cross-validated ensemble extension (`Table S17`), verified cis-splicing catalog (`Table S18`), and experimental PDB/RNA track provenance (`Table S19`).

## Reference Runtime & Quick Check

Primary modeling outputs were generated under Python `3.14.7` (`scikit-learn 1.10.0`, `numpy 2.5.5`, `pandas 3.1.2`, `scipy 1.18.1`, `threadpoolctl` single-threaded). See [REPRODUCE.md](REPRODUCE.md) for full step-by-step commands.

```bash
python3 -m pip install -r analysis/requirements.txt
python3 analysis/verify_v9_humgenomics_release.py --archive-zip /path/to/DYNC1H1_HumanGenomics_v9_4_21_Complete_Review_Archive_2026.zip
```
