#!/usr/bin/env python3
"""Offline, matplotlib-free verification harness for the DYNC1H1 Human Genomics
(BMC / Springer Nature) submission package (v9.4.21_HumanGenomics).

Supports two modes:
  1. Standalone external-reviewer mode (--archive-zip <path>):
     Verifies the complete review archive with zero dependency on any local
     workspace or prior sealed release directory.
  2. Full workspace mode (default, no arguments):
     Runs all standalone checks across all three v9.4.21 ZIP bundles plus exact
     locked cell/byte parity checks against sealed v8.7.3 baselines.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import struct
import zipfile
from pathlib import Path

import openpyxl
from pypdf import PdfReader

RELEASE_VERSION = "v9.4.21_HumanGenomics"
RELEASE_TAG = "v9_4_21"
AUTHOR_EMAIL = "sebahattin.cirak@uni-ulm.de"
AUTHOR_ORCID = "0009-0001-1011-2618"

FORBIDDEN_LEAKS = [
    ("macos_home", re.compile(r"/Users/[A-Za-z0-9._-]+/")),
    ("linux_home", re.compile(r"/home/[A-Za-z0-9._-]+/")),
    ("gmail", re.compile(r"[A-Za-z0-9._%+-]+@(?:gmail|googlemail)\.com", re.I)),
    ("hospital", re.compile(r"uniklinik-[a-z0-9.-]+\.de", re.I)),
    ("google_api_key", re.compile(r"AIza[0-9A-Za-z_-]{30,}")),
    ("ag_api_env", re.compile(r"ALPHAGENOME_API_KEY\s*=\s*['\"]?[A-Za-z0-9_-]{12,}")),
]

BANNED_AI_TAILWIND_HEXES = [
    "#2563eb", "#dc2626", "#0d9488", "#7c3aed", "#d97706", "#15803d",
    "#f97316", "#3b82f6", "#14b8a6", "#f59e0b", "#ef4444", "#8b5cf6",
    "#fef3c7", "#f1f5f9", "#f8fafc", "#eff6ff", "#fef2f2", "#f0fdfa",
    "#1d4ed8", "#bfdbfe", "#fecaca", "#f87171", "#60a5fa",
]

FIG_STEMS = [
    "Figure1_DYNC1H1_Homodimer_Architecture_and_Interactions",
    "Figure2_DYNC1H1_Quaternary_Impact_and_Integrative_Model",
    "Figure3_DYNC1H1_Structure_Phenotype",
    "Figure4_DYNC1H1_Calibration_Divergence_and_BP4_Safety",
    "Figure5_DYNC1H1_ACMG_Transitions_Domain_Functional_Priors",
    "Figure6_DYNC1H1_AlphaGenome2_RNA_Splicing_Evaluation",
    "Additional_file_4_FigureS1_Clinical_Phenotype_Marzo_LoF_Splicing",
    "Additional_file_5_FigureS2_AlphaGenome2_Pilot_and_Sensitivities",
    "Additional_file_7_FigureS3_Architecture_Scores_Spectrum",
    "Graphical_Abstract_DYNC1H1_Integrative_Overview",
]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def verify_zip_bijective(zp: Path) -> dict:
    with zipfile.ZipFile(zp, "r") as zf:
        assert zf.testzip() is None, f"Corrupt ZIP: {zp.name}"
        raw_names = [n for n in zf.namelist() if not n.endswith("/")]
        assert len(raw_names) == len(set(raw_names)), f"Duplicate ZIP paths in {zp.name}"
        man_candidates = [n for n in raw_names if n.endswith("SHA256_MANIFEST.json")]
        assert len(man_candidates) == 1, f"Expected 1 manifest in {zp.name}"
        man_name = man_candidates[0]
        manifest = json.loads(zf.read(man_name).decode("utf-8"))
        mfiles = manifest["files"]
        actual = set(raw_names) - {man_name}
        expected = set(mfiles.keys())
        assert actual == expected, f"Manifest mismatch in {zp.name}: missing={expected-actual}, extra={actual-expected}"
        scanned = 0
        for arc, meta in mfiles.items():
            raw = zf.read(arc)
            assert len(raw) == meta["bytes"], f"Byte mismatch for {arc}"
            assert sha256_bytes(raw) == meta["sha256"], f"SHA-256 mismatch for {arc}"
            ext = Path(arc.lower()).suffix
            if ext not in {".png", ".jpg", ".tif", ".gz"}:
                scanned += 1
                blobs = []
                if ext in {".py", ".md", ".json", ".csv", ".tsv", ".cff", ".txt", ".svg", ".pdb"}:
                    blobs.append(raw.decode("utf-8", errors="ignore"))
                elif ext in {".docx", ".xlsx", ".pptx"}:
                    with zipfile.ZipFile(io.BytesIO(raw)) as inner:
                        for si in inner.infolist():
                            if si.filename.endswith((".xml", ".rels")):
                                blobs.append(inner.read(si.filename).decode("utf-8", errors="ignore"))
                elif ext == ".pdf":
                    blobs.append("\n".join((pg.extract_text() or "") for pg in PdfReader(io.BytesIO(raw)).pages))
                txt = "\n".join(blobs)
                for lbl, rx in FORBIDDEN_LEAKS:
                    m = rx.search(txt)
                    assert not m, f"Leak ({lbl}) in {zp.name}:{arc}: {m.group(0)}"
    return {"zip": zp.name, "manifest_files": len(mfiles), "scanned": scanned, "duplicates": 0, "testzip": "OK"}


def _check_png_bytes(raw: bytes, label: str) -> tuple[int, int, int]:
    assert raw[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG: {label}"
    w, h = struct.unpack(">II", raw[16:24])
    dpi = 0
    pos = 8
    while pos + 8 <= len(raw):
        clen, ctype = struct.unpack(">I4s", raw[pos:pos + 8])
        if ctype == b"pHYs" and clen == 9:
            ppux, ppuy, unit = struct.unpack(">IIB", raw[pos + 8:pos + 17])
            if unit == 1:
                dpi = int(round(ppux * 0.0254))
            break
        pos += 12 + clen
    return int(w), int(h), dpi


def _check_tiff_bytes(raw: bytes, label: str) -> tuple[int, int, int, int]:
    endian = "<" if raw[:2] == b"II" else (">" if raw[:2] == b"MM" else None)
    assert endian is not None, f"Invalid TIFF header: {label}"
    magic, ifd_off = struct.unpack(endian + "HI", raw[2:8])
    assert magic == 42, f"Invalid TIFF magic: {label}"
    n_ent = struct.unpack(endian + "H", raw[ifd_off:ifd_off + 2])[0]
    tags = {}
    for idx in range(n_ent):
        off = ifd_off + 2 + idx * 12
        tag, typ, cnt, val_off = struct.unpack(endian + "HHII", raw[off:off + 12])
        if typ == 3 and cnt == 1:
            val = struct.unpack(endian + "H", raw[off + 8:off + 10])[0]
        elif typ == 4 and cnt == 1:
            val = val_off
        elif typ == 5 and cnt == 1:
            num, den = struct.unpack(endian + "II", raw[val_off:val_off + 8])
            val = int(round(num / max(1, den)))
        else:
            val = val_off
        tags[tag] = val
    w, h, comp, photo, spp, xres = (
        int(tags.get(256, 0)), int(tags.get(257, 0)), int(tags.get(259, 0)),
        int(tags.get(262, -1)), int(tags.get(277, 0)), int(tags.get(282, 0)),
    )
    assert comp == 5, f"TIFF must be LZW (5), got {comp} in {label}"
    assert photo == 2 and spp == 3, f"TIFF must be RGB (2/3), got {photo}/{spp} in {label}"
    assert xres == 600, f"TIFF must be 600 DPI, got {xres} in {label}"
    return w, h, comp, xres


def check_pdf_bytes(raw: bytes, label: str, expected_landscape: int = 0) -> dict:
    rdr = PdfReader(io.BytesIO(raw))
    orphans = []
    land_pages = 0
    for idx, pg in enumerate(rdr.pages, 1):
        w = float(pg.mediabox.width)
        h = float(pg.mediabox.height)
        if w > h:
            land_pages += 1
        txt = (pg.extract_text() or "").strip()
        n_words = len(txt.split())
        has_img = len(list(pg.images)) > 0
        if not has_img and n_words < 35:
            orphans.append((idx, n_words))
    assert not orphans, f"Orphan text pages detected in {label}: {orphans}"
    if expected_landscape > 0:
        assert land_pages == expected_landscape, f"Expected {expected_landscape} landscape pages in {label}, got {land_pages}"
    return {"pages": len(rdr.pages), "landscape_pages": land_pages, "orphans": 0}


def verify_manuscript_docx_xml(raw: bytes) -> dict:
    with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
        doc_xml = zf.read("word/document.xml").decode("utf-8", errors="ignore")
        core_xml = zf.read("docProps/core.xml").decode("utf-8", errors="ignore")
        footer_xmls = [zf.read(n).decode("utf-8", errors="ignore") for n in zf.namelist() if re.fullmatch(r"word/footer\d+\.xml", n)]
    assert f"<cp:version>{RELEASE_VERSION.split('_')[0].lstrip('v')}</cp:version>" in core_xml, "Manuscript DOCX docProps/core.xml missing expected cp:version"
    assert footer_xmls, "Manuscript DOCX missing footer XML"
    assert any("PAGE" in fx for fx in footer_xmls), "Manuscript DOCX missing Word PAGE field in footer"
    assert 'w:orient="landscape"' in doc_xml, "Manuscript DOCX missing landscape section for Main Tables"
    assert 'w:type="fixed"' in doc_xml, "Manuscript DOCX missing fixed table layout"
    n_tbl = len(re.findall(r"<w:tbl\b", doc_xml))
    n_fixed = len(re.findall(r'<w:tblLayout[^>]+w:type="fixed"', doc_xml))
    n_sect = len(re.findall(r"<w:sectPr\b", doc_xml))
    assert n_tbl == 3 and n_fixed == 3, f"Expected 3 fixed-layout main tables in DOCX, got {n_tbl}/{n_fixed}"
    assert n_sect == 3, f"Expected 3 sections (Portrait -> Landscape Tables -> Portrait Legends), got {n_sect}"
    return {"sections": n_sect, "landscape_tables_section": True, "fixed_tables": n_fixed, "page_number_footers": len(footer_xmls)}


def verify_docs_and_abstract(ms_md: str, supp_md: str, cov_md: str, tp_md: str) -> dict:
    for lbl, txt in [("Manuscript", ms_md), ("Supplement", supp_md), ("CoverLetter", cov_md), ("TitlePage", tp_md)]:
        assert "—" not in txt, f"Em-dash in {lbl}"
        assert AUTHOR_EMAIL in txt and AUTHOR_ORCID in txt
        body = txt.split("## References")[0].split("## Supplemental References")[0]
        assert "genetics in medicine" not in body.lower() and "elsevier" not in body.lower()

    # Check 3-part BMC Human Genomics Abstract (Background / Results / Conclusions, no Methods subheading)
    m_abs = re.search(r"## Abstract\s*\n(.*?)\n\*\*Keywords:\*\*", ms_md, flags=re.S)
    assert m_abs, "Missing Abstract section"
    abs_txt = m_abs.group(1)
    assert "**Background:**" in abs_txt and "**Results:**" in abs_txt and "**Conclusions:**" in abs_txt
    assert "**Methods:**" not in abs_txt, "Human Genomics Research Abstract must have 3 parts (Background/Results/Conclusions)"
    abs_words = len(re.sub(r"\*\*|\*|`|_|\^[^^]+\^", "", abs_txt).strip().split())
    assert abs_words <= 350, f"Abstract exceeds 350 words: {abs_words}"

    for req_sec in [
        "## Abstract", "## Background", "## Methods", "### Use of large language models",
        "## Results", "## Discussion", "## Conclusions", "## Additional files",
        "## Declarations", "### Ethics approval and consent to participate", "### Consent for publication",
        "### Availability of data and materials", "### Competing interests", "### Funding",
        "### Author's contributions", "### Acknowledgements", "## References", "## Tables",
        "## Figure Titles and Legends",
    ]:
        assert req_sec in ms_md, f"Missing required BMC section: {req_sec}"

    assert "### Software assistance and verification" not in ms_md, "Duplicate AI section in Methods must be removed"
    assert ms_md.count("large language model assistants (Gemini and ChatGPT)") == 1
    assert tp_md.count("large language model assistants (Gemini and ChatGPT)") == 1
    assert cov_md.count("large language model assistants (Gemini and ChatGPT)") == 1
    assert "The sole author read and approved the final manuscript." in ms_md
    assert "The sole author read and approved the final manuscript." in tp_md
    assert "large language model assistants (Gemini and ChatGPT)" in ms_md
    assert "no primary experimental or clinical images were created or altered" in ms_md.lower()
    assert "The funder had no role in study design" in ms_md and "The funder had no role in study design" in tp_md
    assert "p.Met466Val" in ms_md and "p.Met466Val" in supp_md
    assert "independent cohort" not in ms_md.lower()
    assert "minimal additional gain" not in ms_md.lower() and "minimal further gain" not in ms_md.lower()
    assert "minimal additional gain" not in cov_md.lower()
    assert "improved probability calibration" not in ms_md.lower()
    assert "under the same exclusion" not in supp_md.lower()
    assert "0.185 to 0.196" in supp_md and "0.185 to 0.196" in ms_md
    assert "Case 4" not in supp_md, "Case 4 identifier should be removed from Supplement"
    assert "strict strict" not in ms_md.lower(), "Duplicated 'strict strict' found in Manuscript!"
    assert ms_md.count("baseline integrative model, and integrative ensemble") <= 1, "Duplicated model names in Table 2 footnote!"
    ms_body = ms_md.split("## Background", 1)[1].split("## References")[0]
    assert "Figure 5D" in ms_body, "Figure 5D must be cited in Manuscript body"
    assert "Figure 6D" in ms_body, "Figure 6D must be cited in Manuscript body"
    assert "(NM)" not in ms_body, "Unused (NM) acronym should not appear in Manuscript body"
    assert "area under the receiver operating characteristic curve (auroc)" in ms_body.lower()
    # Zero internal pipeline labels, raw ASCII operators, or defensive caveats
    for lbl, txt in [("Manuscript", ms_md), ("Supplement", supp_md), ("CoverLetter", cov_md), ("TitlePage", tp_md)]:
        body_no_refs = txt.split("## References")[0].split("## Supplemental References")[0]
        for bad_rx in [
            r"\bStage\s+1[ABC]\b", r"\bStage\s+0\b", r"\bStage\s+52\b", r"\bTrack\s+1A\b", r"cold-run", r"bit-exact|bit-level",
            r"frozen seed", r"<=|>=", r"\+/-", r"\bO_PVSt\b", r"\bPM2_Supporting\b",
        ]:
            m = re.search(bad_rx, body_no_refs)
            assert not m, f"Forbidden pipeline/operator token {m.group(0)!r} in {lbl}"
        for def_rx in [
            r"\bcannot assign\b", r"\bdoes not establish\b", r"\bdoes not prove\b", r"\bcannot distinguish\b",
            r"\bunresolved in this analysis\b", r"\bwithout asserting\b", r"\bremains to be determined\b",
            r"\bmust be interpreted with caution\b",
        ]:
            m = re.search(def_rx, body_no_refs, flags=re.I)
            assert not m, f"Forbidden defensive caveat {m.group(0)!r} in {lbl}"
    assert "58.6%" not in ms_md, "Rounding typo 58.6% must not appear in Manuscript (use 58.5%)"
    assert "0.0256" not in supp_md, "Stale p.Met466Val score 0.0256 must not appear in Supplement (use 0.0261)"
    assert "0.9751" not in supp_md, "Stale n=225 score 0.9751 must not appear in Supplement (use 0.9753)"
    assert "0.8307" in ms_md and "0.8307" in supp_md, "Updated p.His306Arg primary pure-3D OOF 0.8307 must appear"
    assert "0.9915" in ms_md and "0.9915" in supp_md, "Updated p.His306Arg clean-partner OOF 0.9915 must appear"
    assert "p.Lys1514Arg" in ms_md and "p.Lys1514Arg" in supp_md, "Donor-loss outlier p.Lys1514Arg must appear"
    assert "p.Asn3584Ser" in ms_md and "p.Asn3584Ser" in supp_md, "Donor-loss outlier p.Asn3584Ser must appear"
    assert "p.Arg3659Gly" in ms_md and "p.Arg3659Gly" in supp_md, "Prefilter exclusion p.Arg3659Gly must appear"
    assert "4.40" in supp_md, "n_B=21 Haldane-Katz oracle 4.40 must appear in Note S2"
    assert "8.76" in supp_md, "n_B=21 Koopman score oracle 8.76 must appear in Note S2"
    assert "Koopman" in ms_md and "Koopman" in supp_md, "Koopman (1984) score CI must appear"
    assert "0.9869" in ms_md and "0.9869" in supp_md, "Strict symmetric 50-group 3D-contact-union CV AUROC 0.9869 must appear"
    assert "0.9875" in ms_md and "0.9875" in supp_md, "Symmetric 19-group Joint 30-AA + 3D-CV AUROC 0.9875 must appear"
    assert "0.528" in ms_md and "0.541" not in ms_md, "Exact W=50 AC=0 Koopman bound 0.528 must appear (not 0.541)"
    assert "Division of Neuropediatrics, Metabolics and Social Pediatrics" in ms_md
    assert "Pediatric Neurology" not in ms_md and "Pediatric Neurology" not in supp_md and "Pediatric Neurology" not in cov_md and "Pediatric Neurology" not in tp_md
    assert ("+49 731 500 57025" in cov_md or "+49 731 500-57025" in cov_md) and "+49 731 500-57025" in tp_md and "57010" not in cov_md
    assert "ACTB" in ms_md and "ACTB" in supp_md, "6F1T cytoplasmic beta-actin (ACTB) provenance must appear"
    assert "actin-related protein" not in ms_md.lower(), "6F1T His306 partner is ACTB beta-actin, not Arp1"
    assert "v3.5.0" not in supp_md and "v3.2" not in supp_md, "Internal version tags must not appear in Supplement"
    assert "43. Koopman PAR" in ms_md, "Main reference [43] Koopman (1984) must appear"
    assert "S16. Singh" in supp_md and "S17. Reimer" in supp_md, "Supplemental references [S16] and [S17] must appear"
    assert "Professor Vasilis Vasiliou" in cov_md, "Cover Letter must address Professor Vasilis Vasiliou"
    assert "in PDB 9BLY, crude OR" not in cov_md, "Cover Letter must not over-attribute OFF-state OR solely to PDB 9BLY"
    # v9.4.2 hard-freeze factual/technical regression assertions (10 fixes + 3 clarifications)
    assert "four bound to *Sus scrofa* dynactin" not in ms_md, "Methods must specify 3 BICDR1 + 1 HOOK3 (6F38), not 4 BICDR1"
    assert "HOOK3 (6F38)" in ms_md and "HOOK3" in supp_md, "HOOK3 (6F38) must be explicitly named in Methods and Note S7"
    assert "+0.064 to +0.063" not in ms_md and "+0.053 to +0.064" in ms_md, "Template-exclusion delta range must be +0.053 to +0.064"
    assert "45 compared of 49 alleles" in ms_md and "OR 17.47" in ms_md and "OR 15.00" in ms_md
    assert "112 heterozygous quality-passing carriers" not in supp_md and "112 passed quality filters" in supp_md and "166 allele copies" in supp_md
    assert "95 of 1,080 after excluding SpliceAI ≥ 0.20" in ms_md, "Conclusions must disambiguate 96/1,113 vs 95/1,080 BP4 counts"
    assert "nine missense controls without major splice shifts" not in supp_md and "eight other missense controls without major splice shifts" in supp_md
    assert "zero third-party per-variant scores" not in ms_md, "License statement must describe bulk third-party table segregation accurately"
    assert "wild-type His306–Arg147 contact" in ms_md, "Results must explicitly name wild-type His306-Arg147 contact"
    assert "20 alleles with predicted aberrant splicing" in ms_md, "Abstract/Results must refer to 20 alleles with predicted aberrant splicing"
    assert "independent of chain orientation" in supp_md, "Note S7 must document Delta Phi chain orientation and 0.8598 sensitivity"
    # v9.4.8 external-review factual & yellow/green polish assertions (0 circular Note self-refs; 0 duplicate Table S5)
    assert "### Single-Predictor Benchmarking and Nested Thresholding Protocol" in supp_md, "Note S1 must include unique M12 bootstrap/thresholding protocol"
    assert "| Tail Group | Variant | Domain |" not in supp_md, "Green cut T1 duplicate embedded Table S5 must be removed from Note S2"
    assert "tuned three-feature baseline at AUROC 0.9837" in ms_md, "Results must report exact tuned baseline AUROC 0.9837 (not 0.9845)"
    assert "pathogenic p.Asn199Ser" not in supp_md and "pathogenic tail variant p.Asn199Ser" not in ms_md, "p.Asn199Ser must be labeled as ClinVar 1-star VUS"
    assert "uniformly showed zero improvement" not in supp_md, "Note S8 must distinguish 0/50 vs 6/50 and 15/50 MCD repeats"
    assert "single-parameter Platt" not in supp_md, "Note S7 must describe univariate Platt fit (slope and intercept)"
    assert "11 MCD-positive; Note S4" not in supp_md, "Note S7 must cite Table S16, Panel B (not Note S4) for 96-MCD coordinates"
    assert "approximately 1 to 2 independent signals" not in supp_md and "~1 to 2 independent signals" not in ms_md, "Unverified haplotype count must be removed"
    assert "Every expanded band above 0.169 remained unconfirmed" not in supp_md, "Note S2 must match Table S4 estimator-specific BP4 outcomes"
    for dup_h in (
        "### Detailed pure three-dimensional ablation protocol",
        "### Detailed spatial-union validation, calibration, and ablation protocol",
        "### Detailed MCD sensitivity and pathogenicity-stratification protocol",
        "### Detailed AlphaGenome 2 cohort, model-extension, and cis-splicing protocols",
        "### Extended Results:",
    ):
        assert dup_h not in supp_md, f"Redundant Lockstep block still in Supplement: {dup_h}"
    assert "profile LRT 0.046" in supp_md and "profile LRT 0.057" in supp_md, "Note S2 must report full <=0.099 profile LRT 0.046 and LOO 0.057"
    assert "95 of 1,080" in ms_md.split("## Results", 1)[1].split("## Discussion", 1)[0], "Results must report 95 of 1,080 before Conclusions"
    assert "1.4% in gastrocnemius medialis and 1.9% in skeletal muscle tissue" in supp_md, "Note S8 must report p.Ala356Val ENCODE muscle range 1.4% to 1.9%"
    # v9.4.21 locked-mode <5,000-word IMRaD hard gate + 4-panelist review closure assertions
    imrad_raw = ms_md.split("## Background", 1)[1].split("## Additional files", 1)[0]
    imrad_clean = re.sub(r"(?m)^---\s*$", "", imrad_raw)
    imrad_incl_h = len(("Background\n" + re.sub(r"## |### |\[\d+(?:[-, ]+\d+)*\]|\^[^^]+\^|\*\*|\*|`|_", "", imrad_clean)).split())
    assert imrad_incl_h < 5000, f"IMRaD main text incl. headings must be < 5,000 words, got {imrad_incl_h}"
    assert "across these three splits" in ms_md, "Abstract must specify 'across these three splits' (not 'across all splits')"
    assert "see Table S15A)" not in ms_md and "point diff.; Table S15A)" in ms_md, "Table 1 Row 4 must not reference phantom CI in Table S15A"
    res_sec = ms_md.split("## Results", 1)[1].split("## Discussion", 1)[0]
    assert "under leave-one-component deletion" in res_sec, "Results R6 must qualify <=0.0990 Haldane-Katz 0.185-0.196 as leave-one-component deletion"
    assert "serves as" not in ms_md.lower() and "serves primarily as" not in ms_md.lower() and "serves as" not in supp_md.lower(), "Eliminate LLM 'serves [primarily] as' phrasing"
    assert "cortical malformations with developmental and epileptic encephalopathy" in ms_md and "cortical malformations with developmental and epileptic encephalopathy" in supp_md
    assert "severe epileptic cortical malformations" not in ms_md.lower() and "severe epileptic cortical malformations" not in supp_md.lower()
    # v9.4.19 locked-mode Figure 3 (Structure-Phenotype) & Supplemental Figure S3 (Additional file 7) assertions
    assert "Figure 3A to C, Figure S1A, and Table S12" in ms_body, "Results must cite new Figure 3A-C for MCD enrichment"
    assert "(Figure 3D)" in ms_body, "Results must cite new Figure 3D for structural MCD AUROC"
    assert "Figure S3A, B in Additional file 7" in ms_body and "Figure S3C" in ms_body and "Figure S3D" in ms_body, "Results must cite relocated Figure S3A-D (Additional file 7)"
    assert "Additional_file_7_FigureS3_Architecture_Scores_Spectrum.tif" in ms_md, "Manuscript Additional files must list Additional file 7"
    assert "## Supplemental Figure S3." in supp_md, "Supplement must contain Supplemental Figure S3 legend"
    assert "IPR026983" in ms_md and "IPR026983" in supp_md, "InterPro IPR026983 annotation must appear in Figure 3 and S3 legends"
    assert "We averaged areas" not in ms_md, "Figure 3 legend must use sole-author impersonal voice (not 'We averaged')"
    # v9.4.19 final submission-freeze locked-mode factual & redundancy assertions
    assert "outlier log loss" not in ms_md and "outlier log loss" not in cov_md, "Use 'mean log loss', not 'outlier log loss'"
    assert "After tuning, the simpler baseline (0.9837)" in ms_md, "Abstract must report tuned baseline AUROC 0.9837"
    assert "20.55 Å from heavy chain B in PDB 9BLY" in ms_md, "Results must specify PDB 9BLY for His306 20.55 A distance"
    assert "versus 0.978 (Note S7)." in ms_md, "Temporal holdout must cite Note S7 (not Table 1)"
    assert "96 MCD variants" not in ms_md and "96 published MCD variants" not in supp_md and "96 published-table MCD" not in supp_md, "Use '96 alleles in the phenotype cohort' (53 MCD / 43 non-MCD)"
    assert "Supplemental Figures S1 to S3 in Additional files 4, 5, and 7 carry pure **CC-BY-4.0** licensing." in supp_md, "Supplement license notice must list Supplemental Figures S1 to S3 in Additional files 4, 5, and 7"
    assert "a 18.56 pp shift" not in supp_md and "an 18.56 pp shift" in supp_md, "Note S8 must use 'an 18.56 pp shift'"
    assert "above ≤ 0.169" not in ms_md and "above ≤ 0.169" not in cov_md and "beyond ≤ 0.169" not in ms_md, "Remove malformed 'above/beyond <= 0.169' operator"
    assert "confirmed pathogenic or likely pathogenic alleles" in ms_md and "confirmed pathogenic or likely pathogenic cortical malformation alleles" in cov_md.lower()
    assert "confirmed pathogenic alleles" not in ms_md.lower() and "confirmed pathogenic cortical" not in cov_md.lower()
    assert "expected to undergo NMD under ClinGen" not in supp_md, "Note S8 must separate NMD prediction from ClinGen HI score 0"
    # v9.4.19 editorial polish, Table 1 tuned-baseline harmonization, and sequence-proximity terminology assertions
    assert "Baseline integrative model (default C = 0.5)" in ms_md and "Baseline integrative model (inner-CV tuned C)" in ms_md
    assert "spatial groups" not in ms_md.lower() and "spatial components" not in ms_md.lower(), "Use 'sequence-proximity groups' (not 'spatial groups/components') in Manuscript"
    assert "spatial groups" not in supp_md.lower() and "spatial components" not in supp_md.lower(), "Use 'sequence-proximity groups' (not 'spatial groups/components') in Supplement"
    assert "1.17 minority events per variable across denominator 15" not in ms_md, "Protocol scar should reside in Note S7, not Results"
    assert "Re-running the reference implementation reproduced every prediction" not in ms_md, "Software refit audit should reside in Note S7, not Results"
    # v9.4.19 Weg-1 factual, transparency, and lab-anonymization assertions
    assert "0.9829 across 15- and 30-residue" not in ms_md and "0.9829 across the 86 primary groups" in ms_md
    assert "including eight quality-passing (PASS) unlabeled homozygotes" in ms_md
    assert "28.6-fold higher" not in ms_md and "28.6-fold higher" not in supp_md
    assert "primary cohort ascertainment" in ms_md
    assert "0 pathogenic and 10 benign absent controls" in ms_md
    assert "Leipzig" not in supp_md and "Karolinska" not in supp_md and "Labcorp" not in supp_md and "CeGaT" not in supp_md
    # v9.4.19 micro-polish assertions (Note S4 range separator, Conclusions period, D8 sparse spline events)
    assert "sparse events per parameter" in ms_md, "D8 must include sparse spline events per parameter limitation"
    conc_sec = ms_md.split("## Conclusions", 1)[1].split("## Additional files", 1)[0]
    assert ";" not in conc_sec and "joint holdouts. However, after tuning" in conc_sec, "Conclusions must replace semicolon with period"
    assert not re.search(r"[\d%]\u2212[\d]", supp_md), "Supplement must not use mathematical minus U+2212 as numeric range separator"
    assert "19.4% to 99.4%" in supp_md and "39.8% to 100.0%" in supp_md and "47.8% to 100.0%" in supp_md
    # v9.4.19 Discussion D07 full-text continuity + Zenodo reserved DOI + Additional file 6 dual-hosting assertions
    assert "DYNC1H1-NMD to DYNC1H1-NDD clinical continuum" in ms_md and "Human Phenotype Ontology (HPO)" in ms_md
    assert "10.5281/zenodo.25698090" in ms_md and "10.5281/zenodo.25698090" in supp_md and "10.5281/zenodo.25698090" in cov_md and "10.5281/zenodo.25698090" in tp_md
    assert "for peer review only" in ms_md and "for peer review only" in cov_md
    assert "will be deposited in Zenodo" not in ms_md and "will be deposited in Zenodo" not in tp_md
    # v9.4.19 full-text audit precision (9E10, GeneReviews [8], Hoang 2017 tail bridge, homodimer vs HI=0, Moller semi-quantitative HPO)
    assert "LIS1-bound 9E0Z/9E10" not in ms_md and "LIS1-bound 9E0Z/9E10" not in supp_md
    assert "companion Lis1-condition phi motor 9E10" in ms_md and "companion Lis1-condition phi motor 9E10" in supp_md
    assert "despite preliminary loss-of-function proposals [8]" in ms_md
    assert "resolving a tail interface still unmapped in 2017" in ms_md
    assert "complex-level functional impairment in an obligate homodimer [8, 36]" in ms_md
    assert "semi-quantitative CNS HPO burden" in ms_md and "semi-quantitative CNS HPO burden" in supp_md
    assert "p.Arg2179*" in ms_md and "p.Arg2179*" in supp_md
    # Verify 0 circular (Note Sx) self-citations inside each Note Sx body
    note_chunks = re.split(r"(?=^## Supplemental Note S\d+\.)", supp_md, flags=re.M)
    for chunk in note_chunks:
        m_nh = re.match(r"^## Supplemental Note (S\d+)\.", chunk)
        if m_nh:
            sn = m_nh.group(1)
            body_after_h = chunk.split("\n", 1)[1]
            self_hits = re.findall(rf"\bNote {sn}\b", body_after_h)
            assert not self_hits, f"Circular self-citation inside Note {sn}: {self_hits}"
    return {"abstract_words": abs_words, "abstract_parts": 3}


def verify_cover_letter_letterhead(cov_docx_bytes: bytes, cov_pdf_bytes: bytes) -> dict:
    with zipfile.ZipFile(io.BytesIO(cov_docx_bytes), "r") as zf:
        media = [n for n in zf.namelist() if n.startswith("word/media/")]
        xml_all = "\n".join(zf.read(n).decode("utf-8", errors="ignore") for n in zf.namelist() if n.endswith((".xml", ".rels")))
    assert len(media) >= 1, f"Cover Letter DOCX must embed official Ulm University logo image, got {media}"
    assert "BORCS7" not in xml_all and "Acta Neuropathologica" not in xml_all, "Template leftover in Cover Letter DOCX"
    assert "Miriam Erlacher" not in xml_all and "UNIVERSITÄTSKLINIKUM ULM" not in xml_all, "Academic Cover Letter must use Ulm University W3 letterhead (not UKU hospital banner)"
    assert ("500 57025" in xml_all or "500-57025" in xml_all) and "500-57010" not in xml_all, "Cover Letter DOCX must carry +49 731 500 57025 (not -57010)"
    assert "W3 Professorship of Neuropaediatrics" in xml_all and "Laboratory for Functional Genomics" in xml_all and "Eythstraße 24" in xml_all and "Frauensteige 10" in xml_all
    assert "Pediatric Neurology" not in xml_all
    assert "Page 2 of 2" not in xml_all, "Ghost continuation header 'Page 2 of 2' found in 1-page Cover Letter DOCX"
    assert AUTHOR_EMAIL in xml_all and not any(rx.search(xml_all) for _, rx in FORBIDDEN_LEAKS)
    rdr = PdfReader(io.BytesIO(cov_pdf_bytes))
    assert len(rdr.pages) == 1, f"Cover Letter PDF must be 1 page, got {len(rdr.pages)}"
    pdf_txt = rdr.pages[0].extract_text() or ""
    assert ("500 57025" in pdf_txt or "500-57025" in pdf_txt) and "500-57010" not in pdf_txt, "Cover Letter PDF must carry +49 731 500 57025"
    assert "W3 Professorship of Neuropaediatrics" in pdf_txt and "Pediatric Neurology" not in pdf_txt
    assert "Miriam Erlacher" not in pdf_txt
    n_pdf_imgs = len(list(rdr.pages[0].images))
    assert n_pdf_imgs >= 1, f"Cover Letter PDF must embed Ulm University logo image, got {n_pdf_imgs}"
    return {"docx_media_images": len(media), "pdf_embedded_images": n_pdf_imgs, "pages": 1, "letterhead": "UniUlm_W3_Lab_EN"}


def verify_excel_and_s2_notes(main_xl_bytes: bytes, supp_xl_bytes: bytes, s2_csv_bytes: bytes, ag2_xl_bytes: bytes | None = None) -> dict:
    for lbl, xb in [("MainTables", main_xl_bytes), ("SuppTables", supp_xl_bytes)]:
        with zipfile.ZipFile(io.BytesIO(xb)) as zf:
            core = zf.read("docProps/core.xml").decode("utf-8", errors="ignore")
            assert "genetics in medicine" not in core.lower() and "elsevier" not in core.lower(), f"Stale core prop in {lbl}"

    wb_main = openpyxl.load_workbook(io.BytesIO(main_xl_bytes), data_only=False)
    assert wb_main.sheetnames == ["Table1_Integrative_Model", "Table2_Missense_Benchmark", "Table3_MultiMethod_Calibration"]
    ws_t1 = wb_main["Table1_Integrative_Model"]
    assert ws_t1.max_row == 14
    assert ws_t1.cell(5, 2).value == "Baseline integrative model (inner-CV tuned C)"
    assert abs(float(ws_t1.cell(5, 7).value) - 0.9837) < 1e-6
    assert abs(float(ws_t1.cell(5, 9).value) - 0.1644) < 1e-6
    assert abs(float(ws_t1.cell(6, 7).value) - 0.9881796690307328) < 1e-12
    assert ws_t1.cell(6, 11).value == "Reference"
    assert wb_main["Table2_Missense_Benchmark"].max_row == 12
    assert wb_main["Table2_Missense_Benchmark"].max_column == 24
    assert wb_main["Table2_Missense_Benchmark"].cell(2, 1).value == "Integrative ensemble (5-fold OOF; research)"
    assert wb_main["Table2_Missense_Benchmark"].cell(3, 1).value == "Baseline integrative model (5-fold OOF; research)"

    wb_supp = openpyxl.load_workbook(io.BytesIO(supp_xl_bytes), data_only=False)
    assert len(wb_supp.sheetnames) == 16, f"Expected 16 pure CC-BY-4.0 sheets in Additional_file_2, got {len(wb_supp.sheetnames)}: {wb_supp.sheetnames}"
    for forb_s in ("Table_S5_ClinVar_XML_Audit", "Table_S5_ClinVar_XML_Provenance", "Table_S10_Hoang2017_Split", "Table_S11_Marzo2019_n14", "Table_S18_AG2_Cis_Splicing"):
        assert forb_s not in wb_supp.sheetnames, f"Upstream third-party sheet {forb_s} must live in Additional_file_6, not Additional_file_2!"
    assert wb_supp.sheetnames[-5:] == [
        "Table_S15A_Model_Performance", "Table_S15B_Paired_Differences", "Table_S16_Structural_Features",
        "Table_S17_AG2_Models_GTEx", "Table_S19_PDB_and_RNA_Tracks",
    ]
    assert wb_supp["Table_S4_Local_Interval_LR"].max_row == 51
    s4_hdrs = [str(wb_supp["Table_S4_Local_Interval_LR"].cell(1, c_i).value or "") for c_i in range(1, wb_supp["Table_S4_Local_Interval_LR"].max_column + 1)]
    assert "Koopman (1984) 90% Score CI" in s4_hdrs or "koopman_90_ci" in s4_hdrs, f"Table_S4 missing Koopman CI column: {s4_hdrs}"
    assert "Sparse-Data and Analytical Note" in s4_hdrs and not any("Audit Note" in h for h in s4_hdrs), f"Table_S4 header still contains Audit Note: {s4_hdrs}"
    ws_s4_v = wb_supp["Table_S4_Local_Interval_LR"]
    assert ws_s4_v.cell(ws_s4_v.max_row, 11).value == "2.83-679.04", f"Table_S4 oracle 95% Katz CI must be 2.83-679.04, got {ws_s4_v.cell(ws_s4_v.max_row, 11).value!r}"
    assert wb_supp["Table_S15A_Model_Performance"].max_row == 55
    assert wb_supp["Table_S15A_Model_Performance"].max_column == 12
    assert wb_supp["Table_S15B_Paired_Differences"].max_row == 40
    assert wb_supp["Table_S16_Structural_Features"].max_row == 54
    assert wb_supp["Table_S17_AG2_Models_GTEx"].max_row == 24
    assert abs(float(wb_supp["Table_S17_AG2_Models_GTEx"]["G5"].value) - 0.04104978) < 1e-5
    assert wb_supp["Table_S19_PDB_and_RNA_Tracks"].max_row == 37

    # Verify Table_S2 W=40/W=30 note consistency in BOTH Excel and CSV (0 W=50/86-component mismatches)
    ws_s2 = wb_supp["Table_S2_MultiMethod_Calib"]
    s2_hdr = [ws_s2.cell(1, c).value for c in range(1, ws_s2.max_column + 1)]
    c_met = (s2_hdr.index("Calibration Method") if "Calibration Method" in s2_hdr else s2_hdr.index("method")) + 1
    c_not = (s2_hdr.index("Calibration Notes") if "Calibration Notes" in s2_hdr else s2_hdr.index("calibration_notes")) + 1
    xl_bad = 0
    for r in range(2, ws_s2.max_row + 1):
        met = str(ws_s2.cell(r, c_met).value or "")
        note = str(ws_s2.cell(r, c_not).value or "")
        if ("Pejaver_W40_" in met or "Pejaver_W30_" in met) and ("W=50" in note or "86-component" in note):
            xl_bad += 1
    assert xl_bad == 0, f"Table_S2 Excel still has {xl_bad} W=50/86-component note mismatches"

    csv_rows = list(csv.reader(io.StringIO(s2_csv_bytes.decode("utf-8"))))
    assert len(csv_rows) == ws_s2.max_row
    im, inote = csv_rows[0].index("method"), csv_rows[0].index("calibration_notes")
    csv_bad = 0
    for r_idx, row in enumerate(csv_rows[1:], 2):
        if ("Pejaver_W40_" in row[im] or "Pejaver_W30_" in row[im]) and ("W=50" in row[inote] or "86-component" in row[inote]):
            csv_bad += 1
        assert row[inote] == str(ws_s2.cell(r_idx, c_not).value or ""), f"Table_S2 note CSV/Excel drift at row {r_idx}"
    assert csv_bad == 0, f"Table_S2 CSV still has {csv_bad} W=50/86-component note mismatches"
    # Verify table cross-reference and formatting consistency in S6, S8, S9, S11
    assert "Figure S3B" in str(wb_supp["Table_S8_Domain_Error_LOCO"]["G17"].value)
    assert "Figure 1B" not in str(wb_supp["Table_S8_Domain_Error_LOCO"]["G17"].value)
    assert "Figure 2B" not in str(wb_supp["Table_S8_Domain_Error_LOCO"]["G17"].value)
    assert "Figure 3B" not in str(wb_supp["Table_S8_Domain_Error_LOCO"]["G17"].value)
    assert "Table 2 specificity" in str(wb_supp["Table_S9_Boot_Learn_Circ"]["C34"].value)
    assert "Table 2 specificity" in str(wb_supp["Table_S9_Boot_Learn_Circ"]["C35"].value)
    assert "does not prove" not in str(wb_supp["Table_S9_Boot_Learn_Circ"]["C68"].value).lower()
    assert "rather than" not in str(wb_supp["Table_S8_Domain_Error_LOCO"]["G7"].value).lower()
    # Verify zero 'frozen' terminology and zero patient-ID/age privacy tokens across all 17 worksheets of Additional_file_2
    privacy_rxs = [
        ("patient_id_P", re.compile(r"\b(?:Moller)?P(?:5|6|7|8|28|29|31|39|46|47)\b")),
        ("patient_id_Pt", re.compile(r"\b(?:Pt|Patient\s*)\d+\b")),
        ("case_id", re.compile(r"\bCase\s*\d+\b|\bcase\s+116\b|\bPMG12201\b|\bGe116\b|\bIHG20108\b|\bFamily\s*(?:2|P5)\b")),
        ("age_token", re.compile(r"\bAge\d+\b|\b\d+-year-old\b|\bat age \d+\b|\b\d+\s*y\s*\d*\s*m\b|\b\d+\s*(?:y\?|y(?=[,)'\s])|w(?=['\s]))")),
        ("pedigree_member", re.compile(r"\bIV-2\b|\bV-2\b")),
    ]
    ws_s12_v = wb_supp["Table_S12_Phenotype_Codon"]
    s12_hdr_v = [str(ws_s12_v.cell(1, c_i).value or "") for c_i in range(1, ws_s12_v.max_column + 1)]
    assert "Major Region" in s12_hdr_v or "major_region" in s12_hdr_v, "Table_S12_Phenotype_Codon missing Major Region column"
    s12_ev_col = (s12_hdr_v.index("Phenotype Evidence Summary") if "Phenotype Evidence Summary" in s12_hdr_v else s12_hdr_v.index("phenotype_evidence_summary")) + 1
    s12_mr_col = (s12_hdr_v.index("Major Region") if "Major Region" in s12_hdr_v else s12_hdr_v.index("major_region")) + 1
    for r_i in range(2, ws_s12_v.max_row + 1):
        assert str(ws_s12_v.cell(r_i, s12_mr_col).value or "").strip() in {
            "Motor AAA", "Stalk/MTBD", "Tail", "Dimerization", "Linker", "C-Terminal",
            "Motor_AAA", "Stalk_MTBD", "C_Terminal",
        }, f"Invalid major_region at Table_S12 row {r_i}: {ws_s12_v.cell(r_i, s12_mr_col).value!r}"
    for sname in wb_supp.sheetnames:
        ws_chk = wb_supp[sname]
        s_hdr_chk = [str(ws_chk.cell(1, c_i).value or "") for c_i in range(1, ws_chk.max_column + 1)]
        assert not any("_" in h for h in s_hdr_chk), f"Raw snake_case Excel header in Additional_file_2::{sname}: {[h for h in s_hdr_chk if '_' in h]}"
        for r_i in range(1, ws_chk.max_row + 1):
            for c_i in range(1, ws_chk.max_column + 1):
                val = ws_chk.cell(r_i, c_i).value
                if isinstance(val, str):
                    assert "frozen" not in val.lower(), f"Residual 'frozen' in {sname}!R{r_i}C{c_i}: {val}"
                    for plbl, prx in privacy_rxs:
                        pm = prx.search(val)
                        assert not pm, f"Privacy hit ({plbl}={pm.group(0)!r}) in {sname}!R{r_i}C{c_i}: {val[:120]}"
                    if sname == "Table_S12_Phenotype_Codon" and r_i > 1 and c_i == s12_ev_col:
                        assert not re.search(r"(?<!\w)'[^']+'(?!\w)|='[^']*'", val), f"Single-quoted paraphrase in Table_S12!R{r_i}C{c_i}: {val[:120]}"
    for sname in ("Table2_Missense_Benchmark", "Table3_MultiMethod_Calibration"):
        hdrs = [str(wb_main[sname].cell(1, c_i).value or "") for c_i in range(1, wb_main[sname].max_column + 1)]
        assert not any("_" in h for h in hdrs), f"Raw snake_case Excel header in {sname}: {hdrs}"
    ag2_sheets_n = 0
    if ag2_xl_bytes is not None:
        wb_ag2 = openpyxl.load_workbook(io.BytesIO(ag2_xl_bytes), data_only=False)
        assert wb_ag2.sheetnames == [
            "Table_S5_ClinVar_XML_Provenance",
            "Table_S10_Hoang2017_Split",
            "Table_S11_Marzo2019_n14",
            "Table_S18_AG2_Cis_Splicing",
            "AG2_486_Missense_Summary",
            "AG2_Key_Tissue_Profiles",
            "AG2_Pilot13_Summary",
            "AG2_GTEx_eQTL_193_Pairs",
        ], f"Unexpected sheets in Additional_file_6: {wb_ag2.sheetnames}"
        assert wb_ag2["Table_S18_AG2_Cis_Splicing"].max_row == 23
        assert wb_ag2["AG2_486_Missense_Summary"].max_row == 487
        assert wb_ag2["AG2_Pilot13_Summary"].max_row == 14
        assert wb_ag2["AG2_GTEx_eQTL_193_Pairs"].max_row == 194
        for sname in wb_ag2.sheetnames:
            ws_u = wb_ag2[sname]
            u_hdr_chk = [str(ws_u.cell(1, c_i).value or "") for c_i in range(1, ws_u.max_column + 1)]
            assert not any("_" in h for h in u_hdr_chk), f"Raw snake_case Excel header in Additional_file_6::{sname}: {[h for h in u_hdr_chk if '_' in h]}"
            for r_i in range(1, ws_u.max_row + 1):
                for c_i in range(1, ws_u.max_column + 1):
                    val = ws_u.cell(r_i, c_i).value
                    if isinstance(val, str):
                        assert "frozen" not in val.lower(), f"Residual 'frozen' in Add6 {sname}!R{r_i}C{c_i}: {val}"
                        for plbl, prx in privacy_rxs:
                            pm = prx.search(val)
                            assert not pm, f"Privacy hit ({plbl}={pm.group(0)!r}) in Add6 {sname}!R{r_i}C{c_i}: {val[:120]}"
        ag2_sheets_n = len(wb_ag2.sheetnames)
    return {"main_sheets": 3, "supp_sheets_cc_by_4_0": 16, "add6_upstream_ag2_sheets": ag2_sheets_n, "table_s2_note_mismatches": 0, "hygiene_crossref_fixes": 7, "supp_frozen_hits": 0, "privacy_hits": 0}


def verify_sheet_cell_parity(ws1, ws2, label: str, allowed_text_diffs: int = 0) -> int:
    assert ws1.max_row == ws2.max_row and ws1.max_column == ws2.max_column, (
        f"Dimension mismatch in {label}: ({ws1.max_row},{ws1.max_column}) vs ({ws2.max_row},{ws2.max_column})"
    )
    cells = 0
    text_diffs = 0
    for r in range(1, ws1.max_row + 1):
        for c in range(1, ws1.max_column + 1):
            v1, v2 = ws1.cell(r, c).value, ws2.cell(r, c).value
            if v1 != v2:
                if allowed_text_diffs > 0 and isinstance(v1, str) and isinstance(v2, str) and r > 1:
                    text_diffs += 1
                else:
                    raise AssertionError(f"Cell drift in {label} R{r}C{c}: {v1!r} vs {v2!r}")
            cells += 1
    assert text_diffs == allowed_text_diffs, f"Expected {allowed_text_diffs} text diffs in {label}, got {text_diffs}"
    return cells


def verify_standalone_archive(archive_zip: Path) -> dict:
    zinfo = verify_zip_bijective(archive_zip)
    with zipfile.ZipFile(archive_zip, "r") as zf:
        names = zf.namelist()
        pfx = names[0].split("/", 1)[0]
        sub_p = f"{pfx}/01_HumanGenomics_Submission"
        port_p = f"{sub_p}/portal_upload_files"
        tab_p = f"{pfx}/02_Tables_and_Summary_Data"
        res_p = f"{pfx}/03_Integrative_Model_Outputs_v9"

        # Zero stale GiM_ filenames inside 02_Tables_and_Summary_Data + confirm REPRODUCE.md & requirements.txt bundled
        stale_gim = [n for n in names if n.startswith(tab_p) and "_GiM_" in n]
        assert not stale_gim, f"Stale GiM filenames inside archive: {stale_gim}"
        assert f"{pfx}/04_Reproducible_Code_CC_BY_NC_4_0/requirements.txt" in names, "Missing requirements.txt in review archive"
        assert f"{pfx}/04_Reproducible_Code_CC_BY_NC_4_0/REPRODUCE.md" in names, "Missing REPRODUCE.md in review archive"
        assert f"{pfx}/03_Frozen_Data_and_Extracts/pdb/DYNC1H1_Homodimer_OFF_Phi_9292AA_CA.pdb" in names, "Missing OFF-Phi 9292-AA homodimer PDB in review archive"
        assert f"{pfx}/03_Frozen_Data_and_Extracts/pdb/DYNC1H1_Homodimer_ON_Active_DDA_9292AA_CA.pdb" in names, "Missing ON-DDA 9292-AA homodimer PDB in review archive"
        assert f"{pfx}/03_Frozen_Data_and_Extracts/assets/Figure1_Homodimer_600dpi.png" in names, "Missing Figure 1 600-DPI master PNG in review archive"
        assert f"{pfx}/03_Frozen_Data_and_Extracts/assets/Figure3_DYNC1H1_Structure_Phenotype.tif" in names, "Missing Figure 3 600-DPI master TIFF in review archive"
        assert f"{pfx}/03_Frozen_Data_and_Extracts/assets/Figure3_DYNC1H1_Structure_Phenotype_600dpi.png" in names, "Missing Figure 3 600-DPI master PNG in review archive"
        assert f"{pfx}/03_Frozen_Data_and_Extracts/assets/FigureS3_DYNC1H1_Scores_InterPro.tif" in names, "Missing Figure S3 600-DPI master TIFF in review archive"
        assert f"{pfx}/03_Frozen_Data_and_Extracts/assets/FigureS3_DYNC1H1_Scores_InterPro_600dpi.png" in names, "Missing Figure S3 600-DPI master PNG in review archive"

        # Figures (36 files) + 920x300 Graphical Abstract PNG + 8-slide PPTX (with neutral metadata check)
        fig_audit = {}
        for stem in FIG_STEMS:
            pw, ph, pdpi = _check_png_bytes(zf.read(f"{port_p}/{stem}.png"), f"{stem}.png")
            assert pw >= 2500 and pdpi in (450, 600), f"Unexpected PNG dims/DPI for {stem}: {pw}x{ph} @{pdpi}"
            tw, th, _, tdpi = _check_tiff_bytes(zf.read(f"{port_p}/{stem}.tif"), f"{stem}.tif")
            assert tw >= 3500 and tdpi == 600
            fig_pdf_rdr = PdfReader(io.BytesIO(zf.read(f"{port_p}/{stem}.pdf")))
            assert len(fig_pdf_rdr.pages) == 1
            fig_creator = str((fig_pdf_rdr.metadata or {}).get("/Creator", ""))
            assert "nejm" not in fig_creator.lower(), f"Stale NEJM PDF creator in {stem}.pdf: {fig_creator}"
            svg_txt = zf.read(f"{port_p}/{stem}.svg").decode("utf-8", errors="ignore").lower()
            for bh in BANNED_AI_TAILWIND_HEXES:
                assert bh not in svg_txt, f"Banned AI color {bh} in {stem}.svg"
            fig_audit[stem] = {"png_dpi": pdpi, "png_px": f"{pw}x{ph}", "tif_600": f"{tw}x{th}", "banned_ai_hexes": 0, "pdf_creator": fig_creator}

        ga920_w, ga920_h, _ = _check_png_bytes(
            zf.read(f"{port_p}/Graphical_Abstract_DYNC1H1_920x300_HumanGenomics.png"),
            "Graphical_Abstract_DYNC1H1_920x300_HumanGenomics.png",
        )
        assert (ga920_w, ga920_h) == (920, 300), f"Graphical Abstract portal PNG must be 920x300, got {ga920_w}x{ga920_h}"
        ga_svg_txt = zf.read(f"{port_p}/Graphical_Abstract_DYNC1H1_Integrative_Overview.svg").decode("utf-8", errors="ignore")
        assert "AlphaGenome 2 Triage (486 Missense)" in ga_svg_txt, "Graphical Abstract SVG missing AlphaGenome 2 triage panel"
        assert "Research Atlas" in ga_svg_txt and "Open Atlas" not in ga_svg_txt, "Graphical Abstract SVG must use 'Research Atlas' (not 'Open Atlas')"
        assert "0.831" in ga_svg_txt and "0.856" in ga_svg_txt and "0.824" in ga_svg_txt and "0.9875" in ga_svg_txt, "Graphical Abstract SVG must show v9.4.21 His306 0.831, clean partner 0.856/0.824, and 19-grp joint CV 0.9875"
        assert "86-grp 3D CV" not in ga_svg_txt and "86-grp seq.-prox. CV" in ga_svg_txt, "Graphical Abstract SVG must label 86-grp seq.-prox. CV (not 86-grp 3D CV)"
        assert "ACTB" in ga_svg_txt, "Graphical Abstract SVG must cite ACTB for p.His306Arg"
        assert "Stage 1C" not in ga_svg_txt and "Stage 0" not in ga_svg_txt and "Stage 52" not in ga_svg_txt, "Graphical Abstract SVG still has internal Stage labels"
        f2_svg_txt = zf.read(f"{port_p}/Figure2_DYNC1H1_Quaternary_Impact_and_Integrative_Model.svg").decode("utf-8", errors="ignore")
        assert "Stage 1C" not in f2_svg_txt and "Stage 0" not in f2_svg_txt and "Track 1A" not in f2_svg_txt, "Figure 2 SVG still has internal Stage/Track labels"
        assert "0.831" in f2_svg_txt and "0.812" not in f2_svg_txt, "Figure 2 SVG must show His306 0.831 (not legacy 0.812)"
        assert "0.856" in f2_svg_txt and "0.824" in f2_svg_txt and "0.992" in f2_svg_txt and "ACTB" in f2_svg_txt, "Figure 2 SVG must show clean partner 86/50-grp (0.856/0.824) and His306 clean 0.992 ACTB"
        assert "4,378 AA" not in f2_svg_txt and "alleles" in f2_svg_txt, "Figure 2B SVG must label 4,378 alleles (not 4,378 AA)"
        f6_svg_txt = zf.read(f"{port_p}/Figure6_DYNC1H1_AlphaGenome2_RNA_Splicing_Evaluation.svg").decode("utf-8", errors="ignore")
        assert "Stage 52" not in f6_svg_txt and "Stage-matched" not in f6_svg_txt, "Figure 6 SVG has internal Stage wording"
        assert "p.Lys1514Arg" in f6_svg_txt and "p.Asn3584Ser" in f6_svg_txt, "Figure 6 SVG must label donor-loss outliers p.Lys1514Arg and p.Asn3584Ser"
        assert "1–2" not in f6_svg_txt and "unknown" in f6_svg_txt, "Figure 6D SVG must show N_eff unknown (not unverified N_eff 1-2)"
        s17_txt = zf.read(f"{tab_p}/Table_S17_AlphaGenome2_Model_Extension_and_GTEx.csv").decode("utf-8", errors="ignore")
        assert "N_eff ~1-2" not in s17_txt and "number of independent signals unknown" in s17_txt, "Table S17 Row 21 must not claim N_eff ~1-2"
        s19_txt = zf.read(f"{tab_p}/Table_S19_Experimental_PDB_Templates_and_RNA_Tracks.csv").decode("utf-8", errors="ignore")
        assert "2,458 LIS1-bound 9E0Z/9E10" not in s19_txt and "2,458 Lis1-condition 9E0Z/9E10" in s19_txt, "Table S19 Row 20 must say Lis1-condition 9E0Z/9E10"
        zen_txt = zf.read(f"{pfx}/05_Metadata/.zenodo_humgenomics_v9.json").decode("utf-8", errors="ignore")
        assert "S12-S17, and S19" in zen_txt and "S12-S19" not in zen_txt, ".zenodo_humgenomics_v9.json must exclude S18 from CC-BY-4.0 list"
        repro_txt = zf.read(f"{pfx}/04_Reproducible_Code_CC_BY_NC_4_0/REPRODUCE.md").decode("utf-8", errors="ignore")
        assert "run_v9_2_alphagenome2_integration.py" in repro_txt, "REPRODUCE.md must document run_v9_2_alphagenome2_integration.py"
        t3_csv_txt = zf.read(f"{port_p}/Table3_DYNC1H1_MultiMethod_Calibration_and_Safety.csv").decode("utf-8", errors="ignore")
        assert "ref. floor)" not in t3_csv_txt and "ref. ceiling)" in t3_csv_txt, "Table 3 CSV must use 'ref. ceiling)' (not 'ref. floor)')"
        t3_tab_txt = zf.read(f"{tab_p}/Table3_DYNC1H1_MultiMethod_Calibration_and_Safety.csv").decode("utf-8", errors="ignore")
        assert t3_tab_txt == t3_csv_txt, "02_Tables_and_Summary_Data/Table3 CSV must match portal Table3 CSV byte-for-byte"
        guide_txt = zf.read(f"{sub_p}/HUMAN_GENOMICS_V9_SUBMISSION_GUIDE_2026.md").decode("utf-8", errors="ignore")
        assert "—" not in guide_txt, "Submission guide must have 0 em-dashes"

        with zipfile.ZipFile(io.BytesIO(zf.read(f"{port_p}/HumanGenomics_DYNC1H1_Main_and_Supp_Figures_600DPI.pptx"))) as zppt:
            slides = [n for n in zppt.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)]
            assert len(slides) == 9, f"Expected 9 slides in PPTX, got {len(slides)}"
            ppt_core = zppt.read("docProps/core.xml").decode("utf-8", errors="ignore")
            assert "nejm" not in ppt_core.lower(), f"Stale NEJM metadata in PPTX core.xml: {ppt_core}"

        # Markdown, DOCX XML, PDFs, Excel + Table S2, determinism
        doc_audit = verify_docs_and_abstract(
            zf.read(f"{sub_p}/HumanGenomics_Manuscript_DYNC1H1_2026.md").decode("utf-8"),
            zf.read(f"{sub_p}/Additional_file_1_DYNC1H1_Supplement.md").decode("utf-8"),
            zf.read(f"{sub_p}/HumanGenomics_Cover_Letter_DYNC1H1_2026.md").decode("utf-8"),
            zf.read(f"{sub_p}/HumanGenomics_Title_Page_DYNC1H1_2026.md").decode("utf-8"),
        )
        docx_audit = verify_manuscript_docx_xml(zf.read(f"{port_p}/HumanGenomics_Manuscript_DYNC1H1_2026.docx"))
        letterhead_audit = verify_cover_letter_letterhead(
            zf.read(f"{port_p}/HumanGenomics_Cover_Letter_DYNC1H1_2026.docx"),
            zf.read(f"{port_p}/HumanGenomics_Cover_Letter_DYNC1H1_2026.pdf"),
        )
        pdf_checks = {
            "cover_letter": check_pdf_bytes(zf.read(f"{port_p}/HumanGenomics_Cover_Letter_DYNC1H1_2026.pdf"), "CoverLetter"),
            "title_page": check_pdf_bytes(zf.read(f"{port_p}/HumanGenomics_Title_Page_DYNC1H1_2026.pdf"), "TitlePage"),
            "manuscript": check_pdf_bytes(zf.read(f"{port_p}/HumanGenomics_Manuscript_DYNC1H1_2026.pdf"), "Manuscript", expected_landscape=3),
            "supplement": check_pdf_bytes(zf.read(f"{port_p}/Additional_file_1_DYNC1H1_Supplement.pdf"), "Supplement"),
            "proof": check_pdf_bytes(zf.read(f"{sub_p}/HumanGenomics_Complete_PeerReview_Proof_DYNC1H1_2026.pdf"), "Proof", expected_landscape=3),
        }
        assert pdf_checks["cover_letter"]["pages"] == 1 and pdf_checks["title_page"]["pages"] == 1

        xl_audit = verify_excel_and_s2_notes(
            zf.read(f"{port_p}/Additional_file_3_Main_Tables_1_to_3_CC_BY_4_0.xlsx"),
            zf.read(f"{port_p}/Additional_file_2_Supplemental_Tables_CC_BY_4_0.xlsx"),
            zf.read(f"{tab_p}/Table_S2_MultiMethod_Calibration_Matrix.csv"),
            zf.read(f"{port_p}/Additional_file_6_Upstream_ThirdParty_and_AlphaGenome2_Tables.xlsx"),
        )
        summary = json.loads(zf.read(f"{res_p}/v9_integrative_summary.json").decode("utf-8"))
        assert summary["cold_run_determinism_max_abs_diff"] == 0.0
        assert summary["unified_structural_feature"] == "score_track1a_pure3d_det"
        ag2_sum = json.loads(zf.read(f"{res_p}/v9_2_alphagenome2_summary.json").decode("utf-8"))
        assert ag2_sum["stage52_baseline_max_abs_err"] == 0.0
        assert ag2_sum["inventory"]["n_distinct_missense_evaluated"] == 486

    return {
        "mode": "standalone_archive",
        "archive": zinfo,
        "docs": doc_audit,
        "docx_xml": docx_audit,
        "cover_letter_letterhead": letterhead_audit,
        "graphical_abstract_920x300": f"{ga920_w}x{ga920_h}",
        "figures_600dpi": fig_audit,
        "excel": xl_audit,
        "pdf_checks": pdf_checks,
        "determinism_max_diff": summary["cold_run_determinism_max_abs_diff"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify Human Genomics v9.4.21 release (workspace or standalone archive mode).")
    ap.add_argument("--archive-zip", type=Path, default=None, help="Path to standalone Complete_Review_Archive_2026.zip (no workspace required).")
    args = ap.parse_args()

    if args.archive_zip is not None:
        res = verify_standalone_archive(args.archive_zip.resolve())
        print(json.dumps({"status": "PASS_HUMAN_GENOMICS_V9_4_21_STANDALONE_ARCHIVE_VERIFICATION", **res}, indent=2))
        return

    workspace = Path(__file__).resolve().parents[2]
    v9_dir = (workspace / "pre-final") if (workspace / "pre-final").exists() else (workspace / f"submission_humgenomics_{RELEASE_TAG}")
    v9_portal = v9_dir / "portal_upload_files"
    sealed_hg_portal = ((workspace / "Archive" / "humgenomics_old" / "submission_humgenomics_v8_7_3") if (workspace / "Archive" / "humgenomics_old" / "submission_humgenomics_v8_7_3").exists() else (workspace / "submission_humgenomics_v8_7_3")) / "portal_upload_files"
    sealed_gim_archive = ((workspace / "Archive" / "gim_old" / "submission_gim_v8_7_3") if (workspace / "Archive" / "gim_old" / "submission_gim_v8_7_3").exists() else (workspace / "submission_gim_v8_7_3")) / "DYNC1H1_GiM_v8_7_3_Complete_Review_Archive_2026.zip"

    z_sub = v9_dir / f"DYNC1H1_HumanGenomics_{RELEASE_TAG}_Submission_Package_2026.zip"
    z_rdr = v9_dir / f"DYNC1H1_HumanGenomics_{RELEASE_TAG}_Reviewer_Reading_Pack_2026.zip"
    z_rev = v9_dir / f"DYNC1H1_HumanGenomics_{RELEASE_TAG}_Complete_Review_Archive_2026.zip"

    # 1. Run full standalone verification on Complete Review Archive + bijective checks on other two ZIPs
    sa = verify_standalone_archive(z_rev)
    zip_results = [verify_zip_bijective(z_sub), verify_zip_bijective(z_rdr), sa["archive"]]

    # 2. Optional cross-release table parity check against prior local archive (when present)
    if sealed_hg_portal.exists() and sealed_gim_archive.exists():
        wb_main_v8 = openpyxl.load_workbook(sealed_hg_portal / "Additional_file_3_Main_Tables_1_and_2_CC_BY_4_0.xlsx", data_only=False)
        wb_main_v9 = openpyxl.load_workbook(v9_portal / "Additional_file_3_Main_Tables_1_to_3_CC_BY_4_0.xlsx", data_only=False)
        cells_main_locked = (
            verify_sheet_cell_parity(wb_main_v8["Table1_Missense_Benchmark"], wb_main_v9["Table2_Missense_Benchmark"], "Main Table 2")
            + verify_sheet_cell_parity(wb_main_v8["Table2_MultiMethod_Calibration"], wb_main_v9["Table3_MultiMethod_Calibration"], "Main Table 3")
        )

        wb_supp_v8 = openpyxl.load_workbook(sealed_hg_portal / "Additional_file_2_Supplemental_Tables_S1_to_S14.xlsx", data_only=False)
        wb_supp_v9 = openpyxl.load_workbook(v9_portal / "Additional_file_2_Supplemental_Tables_CC_BY_4_0.xlsx", data_only=False)
        assert wb_supp_v9.sheetnames[:14] == wb_supp_v8.sheetnames
        allowed_supp_text_diffs = {
            "Table_S2_MultiMethod_Calib": 15,
            "Table_S6_ACMG_Transitions": 1,
            "Table_S8_Domain_Error_LOCO": 2,
            "Table_S9_Boot_Learn_Circ": 3,
            "Table_S11_Marzo2019_n14": 1,
        }
        cells_supp_locked = sum(
            verify_sheet_cell_parity(wb_supp_v8[sn], wb_supp_v9[sn], sn, allowed_text_diffs=allowed_supp_text_diffs.get(sn, 0))
            for sn in wb_supp_v8.sheetnames
        )

        # 3. Verify 11/11 untouched CSVs byte-identical + 5 cleaned CSVs identical on all non-hygiene cells
        rename_map = {
            "Table1_GiM_Missense_Benchmark_and_HighSpec_PPV.csv": "Table2_DYNC1H1_Missense_Benchmark_and_HighSpec_PPV.csv",
            "Table2_GiM_MultiMethod_Calibration_and_Safety.csv": "Table3_DYNC1H1_MultiMethod_Calibration_and_Safety.csv",
        }
        expected_csv_text_diffs = {
            "Table_S2_MultiMethod_Calibration_Matrix.csv": 15,
            "Table_S6_ACMG_AMP_VUS_Class_Transition_Modeling.csv": 1,
            "Table_S8_Domain_Error_Architecture_and_LOCO_RMC.csv": 2,
            "Table_S9_Bootstrap_LearningCurve_and_Circularity.csv": 3,
            "Table_S11_Marzo2019_Yeast_DYN1_Cleaned_n14.csv": 1,
        }
        csv_byte_identical = 0
        with zipfile.ZipFile(sealed_gim_archive) as z_gim, zipfile.ZipFile(z_rev) as z_v9:
            for info in z_gim.infolist():
                if "02_Tables_and_Summary_Data/" in info.filename and info.filename.endswith(".csv"):
                    bname = info.filename.split("02_Tables_and_Summary_Data/", 1)[1]
                    v9_bname = rename_map.get(bname, bname)
                    v9_name = f"DYNC1H1_HumanGenomics_{RELEASE_TAG}_Complete_Review_Archive_2026/02_Tables_and_Summary_Data/{v9_bname}"
                    if bname in expected_csv_text_diffs:
                        r1 = list(csv.reader(io.StringIO(z_gim.read(info.filename).decode("utf-8"))))
                        r2 = list(csv.reader(io.StringIO(z_v9.read(v9_name).decode("utf-8"))))
                        assert len(r1) == len(r2) and r1[0] == r2[0]
                        diffs = sum(1 for a, b in zip(r1[1:], r2[1:]) for va, vb in zip(a, b) if va != vb)
                        assert diffs == expected_csv_text_diffs[bname], f"Expected {expected_csv_text_diffs[bname]} CSV diffs in {bname}, got {diffs}"
                    else:
                        assert sha256_bytes(z_gim.read(info.filename)) == sha256_bytes(z_v9.read(v9_name)), f"CSV drift: {bname}"
                        csv_byte_identical += 1
        assert csv_byte_identical == 11
        locked_parity_info = {
            "mode": "vs_sealed_v8_7_3",
            "main_tables_2_3": cells_main_locked,
            "supp_tables_s1_s14": cells_supp_locked,
            "table_s2_note_fixes_only": 15,
            "supp_hygiene_crossref_text_fixes_only": 7,
            "locked_csvs_byte_identical": csv_byte_identical,
        }
    else:
        locked_parity_info = {"mode": "self_contained_pre_final_archive_verified", "note": "v8.7.3 local archive offloaded to Google Drive Archive"}

    print(json.dumps({
        "status": "PASS_HUMAN_GENOMICS_V9_4_21_OFFLINE_VERIFICATION",
        "zips": zip_results,
        "docs": sa["docs"],
        "docx_xml": sa["docx_xml"],
        "cover_letter_letterhead": sa["cover_letter_letterhead"],
        "graphical_abstract_920x300": sa["graphical_abstract_920x300"],
        "figures_600dpi": sa["figures_600dpi"],
        "locked_excel_cells_verified": locked_parity_info,
        "pdf_checks": sa["pdf_checks"],
        "determinism_max_diff": sa["determinism_max_diff"],
    }, indent=2))


if __name__ == "__main__":
    main()
