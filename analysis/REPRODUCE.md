# Offline Reproduction Guide: DYNC1H1 *HGG Advances* (`v9.5.0`)

1. Unpack `DYNC1H1_HGG_Advances_v9_5_0_Complete_Review_Archive_2026.zip` (Zenodo DOI `10.5281/zenodo.25698090`, restricted access during peer review).
2. Install pinned Python dependencies:
   ```bash
   python3 -m pip install -r analysis/requirements.txt
   ```
3. Run the end-to-end offline archive verification:
   ```bash
   python3 analysis/verify_v9_hgg_advances_release.py \
     --archive-zip /path/to/DYNC1H1_HGG_Advances_v9_5_0_Complete_Review_Archive_2026.zip
   ```
4. Recompute the nested integrative models, controlled structural ablations, calibration audits, and paired AlphaGenome 2 extensions against the unpacked `02_Frozen_Data_v9_5_0/` directory (expected determinism max absolute difference `0.0`).
