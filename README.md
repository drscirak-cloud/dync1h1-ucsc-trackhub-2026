# DYNC1H1 Variant Calibration, Structure & Constraint Atlas (GRCh38, v9.4.21)

Static clinician/geneticist web explorer, GRCh38 UCSC Genome Browser Track Hub, and reproducible analysis code accompanying:

> **Two-state quaternary modeling reveals binding-partner pathogenicity alongside integrative prioritization and ACMG/AMP calibration in *DYNC1H1***
> Sebahattin Cirak, MD (ORCID `0009-0001-1011-2618`, `sebahattin.cirak@uni-ulm.de`)
> Ulm University Medical Center & German Center for Child and Adolescent Health (DZKJ), Partner Site Ulm, Germany

## Quick Verification for Reviewers

All primary statistical results, integrative models (`50`-group 3D-CV `0.9869`, `19`-group Joint CV `0.9875`), and offline SHA-256 checksums can be verified directly against `DYNC1H1_HumanGenomics_v9_4_21_Complete_Review_Archive_2026.zip` (deposited on Zenodo under reserved DOI `10.5281/zenodo.25698090`, `https://doi.org/10.5281/zenodo.25698090`, restricted access during peer review):

```bash
python3 -m pip install -r analysis/requirements.txt
# 1. Verify archive integrity, manifests, Excel/CSV parity, and zero leaks
python3 analysis/verify_v9_humgenomics_release.py --archive-zip /path/to/DYNC1H1_HumanGenomics_v9_4_21_Complete_Review_Archive_2026.zip
# 2. Recompute 5x4 nested integrative models & Table S16 ablations (max_abs_diff = 0.0)
python3 analysis/run_v9_integrative_and_s16.py --archive-dir /path/to/unpacked_archive --out-dir ./repro_out
# 3. Recompute symmetric 50-group 3D-CV, 19-group Joint CV, Kirchhoff GNM, and clean partner ablations
python3 analysis/run_v9_1_1_option_a_analyses.py --archive-dir /path/to/unpacked_archive --out-json ./repro_option_a.json
```

## Live Web Explorer & UCSC Genome Browser Track Hub

Once GitHub Pages is enabled on the `main` branch (root `/`):

* **Interactive Clinician & Geneticist Atlas:** `https://drscirak-cloud.github.io/dync1h1-ucsc-trackhub-2026/`
* **Clinician Guide & Glossary:** `https://drscirak-cloud.github.io/dync1h1-ucsc-trackhub-2026/clinical-guide.html`
* **Scientific Theory & Methods:** `https://drscirak-cloud.github.io/dync1h1-ucsc-trackhub-2026/science-guide.html`
* **UCSC Track Hub Manifest (`hub.txt`):** `https://drscirak-cloud.github.io/dync1h1-ucsc-trackhub-2026/hub.txt`
* **One-Click UCSC Genome Browser Session (`hg38`, `chr14:101,964,573-102,056,443`):**
  `https://genome.ucsc.edu/cgi-bin/hgTracks?db=hg38&hubUrl=https://drscirak-cloud.github.io/dync1h1-ucsc-trackhub-2026/hub.txt&position=chr14:101964573-102056443`

## Canonical Reference Anchor

* **Gene & Assembly:** Human *DYNC1H1* (`ENSG00000197102`, `GRCh38 chr14:101,964,573-102,056,443`, `+` strand)
* **Transcript & Protein:** MANE Select `NM_001376.5` / `ENST00000360184.10` (`78` exons, `13,941`-nt CDS, final exon 77/78 junction `c.13812`, 55-nt NMD escape starting at `c.13758` [`> c.13757`]), `NP_001367.2` / UniProt `Q14204` (`4,646` amino acids)

## Included GRCh38 UCSC Tracks (`GRCh38/`)

| Track | Format | Description |
| :--- | :--- | :--- |
| `DYNC1H1 78 Exons` | `bigBed 9` | All 78 canonical exons of `NM_001376.5`: 34 internal frame-preserving `3n` exons (Teal), 43 phase-shifting exons (Slate), and terminal Exon 78 NMD-escape zone (Red) |
| `DYNC1H1 Missense` | `bigBed 9` | All 4,386 cataloged coding missense alleles with four-model integrative ensemble (`Ens`), baseline integrative (`Base`), AlphaMissense (`AM`), and REVEL (`REV`) scores |
| `DYNC1H1 All 11833` | `bigBed 9` | All 11,833 harmonized public GRCh38 alleles across the *DYNC1H1* locus (ClinVar, gnomAD v4.1, LOVD v3, published cohorts) |
| `Native 3D Score` | `bigWig` | Per-codon mean native dynein 3D homodimer structural score across all 4,646 codons (`13,938` coding bp, mean of 19 amino acids per codon) |
| `GNM Hinge Strain` | `bigWig` | 9,292-AA homodimer Kirchhoff Gaussian Network Model slow-mode allosteric hinge strain (`4,646` codons) |
| `31-Codon LOCO` | `bigWig` | Leave-one-codon-out (`LOCO`) 31-codon CpG-calibrated regional missense depletion (`1 - O/E`, `4,646` codons) |

## Repository Layout

* `index.html`, `clinical-guide.html`, `science-guide.html`, `webapp/`: Serverless clinician, geneticist, and scientist web atlas (`4,386` missense alleles, 8-calibrator ACMG/AMP table, `BP4 Policy 1/2/3` point calculator, interactive `3Dmol.js` `OFF-Phi` vs. `ON-DDA` homodimer viewer)
* `hub.txt`, `genomes.txt`, `description.html`, `GRCh38/`: Binary UCSC Genome Browser Track Hub (`.bb`, `.bw`, `.bed`, `trackDb.txt`, documentation)
* `analysis/`: Reproducible Python scripts strictly scoped to statistical calibration, 1,000,000-resample `AC = 0` local LR validation, four-model integrative modeling, symmetric 3D/joint cross-validation, AlphaGenome 2 integration, and offline archive verification (`7` core scripts; see `analysis/README.md`)
* `CITATION.cff`, `LICENSE`: Citation metadata and multi-component license terms

## Clinical & Scientific Collaboration on Uncertain Variants (VUS)

Clinicians, clinical geneticists, diagnostic laboratories, and researchers evaluating uncertain, novel, or phenotypically discordant *DYNC1H1* variants (segregation, standardized brain MRI phenotyping, two-state 3D mapping, or RNA/minigene validation) are warmly invited to collaborate. Contact **Univ.-Prof. Dr. med. Sebahattin Cirak** (Head, Division of Neuropediatrics, Metabolics and Social Pediatrics, Ulm University Medical Center & DZKJ Partner Site Ulm; `sebahattin.cirak@uni-ulm.de`, Tel. `+49 731 500-57025`, ORCID `0009-0001-1011-2618`) using strictly de-identified variant and phenotype summaries only (never send identifiable patient data via unencrypted email).

## Local Preview

```bash
python3 -m http.server 8765 --directory .
```

Then open `http://127.0.0.1:8765/`.

## Funding, Disclaimer & License

This work was supported by the German Federal Ministry of Education and Research (BMBF) within the German Center for Child and Adolescent Health (DZKJ).

**Research Use Only:** This resource is not a certified diagnostic device and does not replace formal clinical ACMG/AMP variant curation, segregation analysis, brain MRI review, or genetic counseling.

See [LICENSE](LICENSE) for full terms: author-written code carries `CC-BY-NC-4.0`; pure author-derived summary tables, codon-level tracks, and documentation carry `CC-BY-4.0`; variant-level tracks and explorer JSON embedding third-party scores or AlphaGenome 2 outputs remain subject to their upstream source and non-commercial research terms.
