(() => {
  "use strict";

  const HUB_URL = "https://drscirak-cloud.github.io/dync1h1-ucsc-trackhub-2026/hub.txt";
  const UCSC_BASE = `https://genome.ucsc.edu/cgi-bin/hgTracks?db=hg38&hubUrl=${encodeURIComponent(HUB_URL)}`;

  let variants = [];
  let summary = null;
  let filtered = [];
  let visibleLimit = 120;
  let sortCol = "s1c";
  let sortDir = "desc";
  let selectedVariant = null;
  let activePolicy = "policy2";
  let viewMode = "clinician";
  let activateTabFn = null;

  // 3Dmol state
  let molViewer = null;
  let viewerInitialized = false;
  let currentPdbState = "off";
  let currentSiteResnum = 306;
  let currentSiteCKey = "c.917A>G";
  let pdbCache = {};

  const esc = (s) =>
    String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");

  const fmt = (v, d = 4) => (v === null || v === undefined || Number.isNaN(Number(v)) ? "NA" : Number(v).toFixed(d));

  function ucscLink(pos, pad = 35) {
    const p = Number(pos) || 101967000;
    const s = Math.max(1, p - pad);
    const e = p + pad;
    return `${UCSC_BASE}&position=${encodeURIComponent(`chr14:${s}-${e}`)}`;
  }

  const GLOSSARY_TIPS = {
    atlas: {
      title: "4,386 Cataloged DYNC1H1 Missense Alleles",
      body: "All coding missense alleles harmonized across ClinVar, LOVD v3, gnomAD v4.1, and literature (2011 to 2026) on GRCh38 MANE Select NM_001376.5 (4,646 aa). 4,378 have complete predictor and integrative ensemble scores; 8 multinucleotide substitutions lack dbNSFP scores.",
      href: "clinical-guide.html#term-mane",
      linkText: "Clinician Guide: MANE Select & Cohort"
    },
    calibrators: {
      title: "Gene-Level ACMG/AMP Calibrator Divergence",
      body: "Across 2,085 unresolved ClinVar missense alleles, seven gene-level calibrators span 301 AlphaMissense PP3 Moderate calls (14.4%) vs. 204 (9.8%) for REVEL. Between acmgscaler Exact and PredictMD, 300 AlphaMissense alleles change evidence tier vs. 56 for REVEL.",
      href: "clinical-guide.html#term-calibrators",
      linkText: "Why calibrators diverge"
    },
    bp4cap: {
      title: "AC = 0 Benign Expansion Limit & BP4 Policy 2",
      body: "In population-absent (AC = 0) controls (136 P, 21 B), AlphaMissense benign expansions above genome-wide 0.169 exceed the 0.416 Supporting limit for PredictMD (0.464) and W = 50 (0.559). Capping scores above 0.099 at -1 cuts negative PM2+BP4 sums from 370 (PredictMD) and 384 (Exact) to 96.",
      href: "clinical-guide.html#term-policies",
      linkText: "Explain Policies 1, 2, and 3"
    },
    stage1c: {
      title: "Four-Model Integrative Ensemble (v9.4.21: Research Score Only)",
      body: "Research score (uncalibrated for ACMG/AMP PP3/BP4): deterministic four-model ensemble combining the native dynein structural score, 31-codon LOCO missense depletion, AlphaMissense, REVEL, BayesDel-noAF, ESM1b, and MPC. Reaches AUROC 0.9882 across 360 controls (symmetric 50-group 3D-CV 0.9869; 19-group Joint 30-AA + 3D-CV 0.9875; log loss 0.1422 vs. 0.1644 tuned baseline; default C = 0.5 baseline leads AC = 0 at 0.9800 and 2023 split at 0.989).",
      href: "science-guide.html#section-integrative",
      linkText: "Scientific Theory: Integrative Ensemble"
    },
    track1a: {
      title: "Native Dynein Structural Score (0 to 1)",
      body: "Combines atomic packing density (0.35), maximum functional interface perturbation across autoinhibited phi-particle, DDA transport, LIS1, nucleotide catalytic ring, and MTBD contacts (0.45), plus normalized Gaussian network model strain scaled by substitution chemistry (0.20).",
      href: "science-guide.html#section-integrative",
      linkText: "Explain dynein structural score"
    },
    loco: {
      title: "31-Codon Leave-One-Codon-Out (LOCO) Missense Depletion",
      body: "Smooth CpG-adjusted observed-to-expected gnomAD v4.1 missense depletion in a 31-codon window excluding the focal codon. Tracks 32 piecewise gnomAD v4.1.1 RMC intervals (Spearman rho = 0.776 on controls, 0.745 across 4,386 alleles).",
      href: "clinical-guide.html#term-loco",
      linkText: "Explain LOCO regional constraint"
    },
    mcd: {
      title: "Reported Cortical Malformation (MCD) Domain Gradient",
      body: "In 96 published clinical variants (84 in Motor/Stalk vs. Tail/Dimerization), reported MCD concentrates in Motor/Stalk (28/32 vs. 17/52, OR 14.41; confirmed ≥1-star P/LP OR 23.07). Variant-level structural gains reflect unconfirmed literature entries, whereas confirmed P/LP alleles remain flat. Note: 0/46 neuromuscular records documented a normal individual brain MRI.",
      href: "clinical-guide.html#term-mcd",
      linkText: "Explain MCD vs. NM & MRI caveat"
    },
    hi0: {
      title: "ClinGen Haploinsufficiency Score 0 (LoF Evaluation)",
      body: "Dominant DYNC1H1 disease acts predominantly via missense dominant-negative or altered-function mechanisms. 112 gnomAD v4.1 PASS HC-LOFTEE variants overlap 15 ClinVar PTVs in 3n exon phase (P = 0.171 / disjoint 0.252) and domain distribution (P = 0.278), requiring case-level PVS1 review.",
      href: "clinical-guide.html#term-hi0",
      linkText: "Explain ClinGen HI = 0"
    }
  };

  /* ========================================================================
   * 1. Theme, View Mode & Floating Tooltips
   * ====================================================================== */
  function initTheme() {
    const btn = document.getElementById("theme-toggle");
    const root = document.documentElement;
    const states = ["auto", "light", "dark"];
    let idx = Math.max(0, states.indexOf(localStorage.getItem("dync1h1-theme") || "auto"));

    function apply() {
      const mode = states[idx];
      if (mode === "auto") {
        root.removeAttribute("data-theme");
        btn.textContent = "Theme: Auto";
      } else {
        root.setAttribute("data-theme", mode);
        btn.textContent = `Theme: ${mode[0].toUpperCase()}${mode.slice(1)}`;
      }
      localStorage.setItem("dync1h1-theme", mode);
    }

    btn.addEventListener("click", () => {
      idx = (idx + 1) % states.length;
      apply();
    });
    apply();
  }

  function initViewMode() {
    const btnClin = document.getElementById("mode-clinician");
    const btnSci = document.getElementById("mode-scientist");
    viewMode = localStorage.getItem("dync1h1-view-mode") || "clinician";

    function apply(mode) {
      viewMode = mode;
      document.body.dataset.viewMode = mode;
      btnClin.setAttribute("aria-pressed", String(mode === "clinician"));
      btnSci.setAttribute("aria-pressed", String(mode === "scientist"));
      localStorage.setItem("dync1h1-view-mode", mode);
      if (selectedVariant) renderDetailCard(selectedVariant);
    }

    btnClin.addEventListener("click", () => apply("clinician"));
    btnSci.addEventListener("click", () => apply("scientist"));
    apply(viewMode);
  }

  function initTooltips() {
    const pop = document.getElementById("floating-tooltip");
    const titleEl = document.getElementById("tooltip-title");
    const bodyEl = document.getElementById("tooltip-body");
    const linkEl = document.getElementById("tooltip-link");
    const closeEl = document.getElementById("tooltip-close");
    let activeBtn = null;

    function hide() {
      pop.hidden = true;
      if (activeBtn) {
        activeBtn.setAttribute("aria-expanded", "false");
        activeBtn = null;
      }
    }

    function show(btn) {
      const key = btn.dataset.tip;
      const tip = GLOSSARY_TIPS[key];
      if (!tip) return;
      if (activeBtn === btn && !pop.hidden) {
        hide();
        return;
      }
      if (activeBtn) activeBtn.setAttribute("aria-expanded", "false");
      activeBtn = btn;
      btn.setAttribute("aria-expanded", "true");
      titleEl.textContent = tip.title;
      bodyEl.textContent = tip.body;
      linkEl.href = tip.href;
      linkEl.textContent = `${tip.linkText} ->`;
      pop.hidden = false;

      const rect = btn.getBoundingClientRect();
      const pw = pop.offsetWidth || 340;
      const ph = pop.offsetHeight || 150;
      let left = Math.min(window.innerWidth - pw - 12, Math.max(12, rect.left - pw / 2 + rect.width / 2));
      let top = rect.bottom + 8;
      if (top + ph > window.innerHeight - 12) top = Math.max(12, rect.top - ph - 8);
      pop.style.left = `${left}px`;
      pop.style.top = `${top}px`;
    }

    document.addEventListener("click", (ev) => {
      const btn = ev.target.closest(".info-tip-btn");
      if (btn) {
        ev.stopPropagation();
        show(btn);
        return;
      }
      if (!pop.hidden && !pop.contains(ev.target)) hide();
    });
    closeEl.addEventListener("click", hide);
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && !pop.hidden) hide();
    });
  }

  /* ========================================================================
   * 2. Accessible Tabs
   * ====================================================================== */
  function initTabs() {
    const tablist = document.querySelector(".tablist");
    const tabs = [...tablist.querySelectorAll(".tab-btn")];
    const panels = tabs.map((t) => document.querySelector(`[role="tabpanel"][aria-labelledby="${t.id}"]`));

    function activate(tabId, focusTab = false) {
      tabs.forEach((t, idx) => {
        const on = t.id === tabId;
        t.setAttribute("aria-selected", String(on));
        t.tabIndex = on ? 0 : -1;
        panels[idx].hidden = !on;
      });
      if (focusTab) document.getElementById(tabId)?.focus();
      if (tabId === "tab-structure") {
        ensureMolViewer().then(() => highlightResidue3D(currentSiteResnum, currentSiteCKey));
      }
    }

    tabs.forEach((t, idx) => {
      t.addEventListener("click", () => activate(t.id, false));
      t.addEventListener("keydown", (ev) => {
        if (ev.key === "ArrowRight") activate(tabs[(idx + 1) % tabs.length].id, true);
        if (ev.key === "ArrowLeft") activate(tabs[(idx - 1 + tabs.length) % tabs.length].id, true);
      });
    });

    activateTabFn = activate;
  }

  /* ========================================================================
   * 3. Calibrator Evidence Engine & Interactive Policy 1 / 2 / 3 Calculator
   * ====================================================================== */
  function classifyScore(val, cal) {
    if (val === null || val === undefined) return { code: "NA", cls: "tag-muted", pts: 0 };
    if (cal.pp3_str !== null && cal.pp3_str !== undefined && val >= cal.pp3_str) {
      return { code: "PP3 Strong (+4)", cls: "tag-red", pts: 4 };
    }
    if (cal.pp3_plus3 !== null && cal.pp3_plus3 !== undefined && val >= cal.pp3_plus3) {
      return { code: "PP3 Mod+ (+3)", cls: "tag-red", pts: 3 };
    }
    if (cal.pp3_mod !== null && cal.pp3_mod !== undefined && val >= cal.pp3_mod) {
      return { code: "PP3 Mod (+2)", cls: "tag-red", pts: 2 };
    }
    if (cal.pp3_sup !== null && cal.pp3_sup !== undefined && val >= cal.pp3_sup) {
      return { code: "PP3 Sup (+1)", cls: "tag-amber", pts: 1 };
    }
    if (cal.bp4_mod !== null && cal.bp4_mod !== undefined && val <= cal.bp4_mod) {
      return { code: "BP4 Mod (-2)", cls: "tag-teal", pts: -2 };
    }
    if (cal.bp4_sup !== null && cal.bp4_sup !== undefined && val <= cal.bp4_sup) {
      return { code: "BP4 Sup (-1)", cls: "tag-green", pts: -1 };
    }
    return { code: "No code (0)", cls: "tag-muted", pts: 0 };
  }

  function bp4PointsUnderPolicy(am, cal, policy) {
    if (am === null || am === undefined) return 0;
    const raw = classifyScore(am, cal);
    if (raw.pts >= 0) return 0; // not benign
    if (policy === "policy1") return raw.pts; // collapsed uncapped (-2 Mod, -1 Sup)
    if (policy === "policy2") {
      // Retain GW Moderate <= 0.0990 at -2; cap > 0.0990 up to tool Supporting cutoff at -1
      return am <= 0.099 ? -2 : -1;
    }
    // Policy 3: blanket cap every BP4 call at -1
    return -1;
  }

  function buildCollabMailto(variantOrQuery) {
    let subject = "DYNC1H1 Collaboration Inquiry (De-Identified Variant)";
    let details = "- Variant (NM_001376.5 c. / p.): ";
    if (variantOrQuery && typeof variantOrQuery === "object") {
      const v = variantOrQuery;
      subject = `DYNC1H1 ${v.vus ? "VUS " : ""}Collaboration Inquiry: ${v.p} (${v.c})`;
      details = [
        `- Variant: NM_001376.5:${v.c} (${v.p}, GRCh38 chr14:${v.g})`,
        `- Atlas context: ${v.dom}, ClinVar ${v.cv}, gnomAD v4.1 AC = ${v.ac}`,
        "- Inheritance / Segregation: ",
        "- Clinical category & Brain MRI status: ",
        "- RNA / functional validation interest: "
      ].join("\n");
    } else if (typeof variantOrQuery === "string" && variantOrQuery.trim()) {
      const qClean = variantOrQuery.trim();
      subject = `DYNC1H1 Novel/Unlisted Variant Collaboration: ${qClean}`;
      details = [
        `- Searched variant (not yet in 4,386-allele atlas): ${qClean}`,
        "- HGVS NM_001376.5 c. / p. (if available): ",
        "- Inheritance / Segregation: ",
        "- Clinical category & Brain MRI status: ",
        "- RNA / functional validation interest: "
      ].join("\n");
    }
    const body = [
      "Dear Prof. Cirak,",
      "",
      "I am reaching out regarding a scientific or clinical collaboration on a DYNC1H1 variant (strictly de-identified summary only, no patient identifiers):",
      "",
      details,
      "",
      "Best regards,"
    ].join("\n");
    return `mailto:sebahattin.cirak@uni-ulm.de?subject=${encodeURIComponent(subject)}&body=${encodeURIComponent(body)}`;
  }

  function renderDetailCard(v) {
    selectedVariant = v;
    currentSiteResnum = v.aa || 306;
    const host = document.getElementById("detail-card-host");
    if (!host) return;

    const pm2Pts = v.ac === 0 ? 1 : 0;
    const amCals = summary.calibrators_am;
    const revCals = summary.calibrators_revel;

    // Plain-language clinical summary
    const pills = [];
    if (v.bm === "P") pills.push(`<span class="tag tag-red">ClinVar Benchmark P/LP (${v.st}&#9733;)</span>`);
    else if (v.bm === "B") pills.push(`<span class="tag tag-teal">ClinVar Benchmark B/LB (${v.st}&#9733;)</span>`);
    else if (v.vus) pills.push(`<span class="tag tag-amber">Unresolved ClinVar (${esc(v.cv)})</span>`);
    else if (/pathogenic/i.test(v.cv) && !/conflicting/i.test(v.cv)) pills.push(`<span class="tag tag-red">ClinVar ${esc(v.cv)} (${v.st}&#9733;, outside 1-star BM)</span>`);
    else if (/benign/i.test(v.cv) && !/conflicting/i.test(v.cv)) pills.push(`<span class="tag tag-teal">ClinVar ${esc(v.cv)} (${v.st}&#9733;, outside 1-star BM)</span>`);
    else pills.push(`<span class="tag tag-muted">${esc(v.cv || "Population/Unlisted")}</span>`);

    pills.push(`<span class="tag tag-violet">${esc(v.dom)} (${esc(v.reg)}) &middot; aa ${v.aa} (Exon ${v.ex})</span>`);
    pills.push(v.ac === 0
      ? `<span class="tag tag-red">gnomAD v4.1 AC = 0 (Absent)</span>`
      : `<span class="tag tag-green">gnomAD v4.1 AC = ${v.ac}${v.hom > 0 ? ` (${v.hom} hom)` : ""}</span>`
    );
    if (v.disc) pills.push(`<span class="tag tag-amber">Exact vs. PredictMD AM Discordant</span>`);
    if (v.mcd) {
      const mcdSrcLbl = v.mcd.pub96
        ? "Published Table (n=96)"
        : (v.mcd.src === "Combined_ClinVar_and_Literature" ? "Combined Lit+ClinVar (n=10)" : "ClinVar Registry (n=13)");
      pills.push(v.mcd.y === 1
        ? `<span class="tag tag-red">${mcdSrcLbl}: Reported MCD (${esc(v.mcd.grp)})</span>`
        : `<span class="tag tag-teal">${mcdSrcLbl}: Purely NM (0/46 normal MRI field)</span>`
      );
    }
    if (v.func?.hoang) pills.push(`<span class="tag tag-violet">Hoang 2017 Motility (${esc(v.func.hoang.sev)})</span>`);
    if (v.func?.marzo) pills.push(`<span class="tag tag-violet">Marzo 2019 Yeast (CDD ${esc(v.func.marzo.cdd)})</span>`);

    // Context-sensitive clinical alerts
    const alerts = [];
    if (v.p === "p.His306Arg") {
      alerts.push(`<div class="alert-box-red"><strong>Clinical Sentinel Caution (p.His306Arg):</strong> Quaternary modeling places His306 3.15 &Aring; from cytoplasmic &beta;-actin (ACTB, 100% human-identical) in the dynactin filament of PDB 6F1T (pure-3D OOF 0.8307, clean partner 0.9915). Despite low sequence/integrative scores (AlphaMissense ${fmt(v.am)}, baseline model ${fmt(v.s0)}, integrative ensemble ${fmt(v.s1c)}), this 2-star pathogenic tail variant is confirmed by four laboratories, cosegregation (LOD 3.6; Weedon et al. 2011), and reduced run length (Hoang et al. 2017). Do not downgrade via expanded BP4 cutoffs.</div>`);
    }
    if (v.p === "p.Met466Val") {
      alerts.push(`<div class="alert-box-red"><strong>Dual-Mechanism Protein &amp; Cryptic-Splicing Alert (p.Met466Val / c.1396A&gt;G):</strong> Although pure missense and integrative scores are low (AlphaMissense ${fmt(v.am)}, REVEL ${fmt(v.rev, 3)}, integrative ensemble ${fmt(v.s1c)}), p.Met466Val is the sole AC = 0 benchmark control with SpliceAI &ge; 0.20 (0.8489). Paired AlphaGenome 2 predicts an in-frame Exon 7 cryptic donor (p.Met466_Gln487del, &minus;22 AA; median 33.2% aberrant junction share, 16.8&ndash;52.7% GTEx, 25.9&ndash;48.6% ENCODE; Exon 7 RNA &minus;18.3%). Always pair coding missense scores with splicing evaluation.</div>`);
    }
    if (v.ag2 && v.ag2.cls === "In-frame (3n)" && v.p !== "p.Met466Val") {
      alerts.push(`<div class="alert-box-red"><strong>AlphaGenome 2 In-Frame (3n) Cis-Splicing Candidate (${esc(v.ag2.ev)}):</strong> Predicted protein consequence <code>${esc(v.ag2.prot)}</code> (median aberrant junction share ${v.ag2.frac !== null ? `${v.ag2.frac}%` : "n/a"}, peaking in ${esc(v.ag2.peak)}). 3D Homodimer Context: ${esc(v.ag2.d3)}. In-frame deletions can escape NMD and enter the obligate homodimer; confirm via patient RT-PCR or RNA-seq.</div>`);
    } else if (v.ag2 && v.ag2.cls === "Frameshift (non-3n)") {
      alerts.push(`<div class="alert-box"><strong>AlphaGenome 2 Frameshift (non-3n) Cis-Splicing Signal (${esc(v.ag2.ev)}):</strong> Median predicted aberrant junction share ${v.ag2.frac !== null ? `${v.ag2.frac}%` : "n/a"} (peak: ${esc(v.ag2.peak)}). Because <em>DYNC1H1</em> holds ClinGen haploinsufficiency score 0, frameshift/NMD-prone splicing requires experimental RNA and segregation evidence before inferring dominant pathogenicity.</div>`);
    }
    if (v.ac === 0 && v.am !== null && v.am > 0.169 && v.am <= 0.6416) {
      alerts.push(`<div class="alert-box"><strong>Population-Absent (AC = 0) Benign Expansion Caution:</strong> AlphaMissense (${fmt(v.am)}) lies above the genome-wide Supporting limit (0.1690) inside an expanded gene-level BP4 band. In AC = 0 controls across 1,000,000 resamples, PredictMD and fixed-window W = 50 exceeded the 0.416 local LR- limit, Exact's lower sub-band (0.1690 to 0.3861) rose to 0.421-0.535 upon omitting any single benign component, and Exact's upper sub-band failed directly. By contrast, genome-wide &le; 0.1690 stayed at 0.082-0.087 across all ten leave-one-component-out deletions, whereas &le; 0.0990 rose from 0.161 to 0.185-0.196 (&gt; 0.173 Moderate target). Compare all three policies below.</div>`);
    }
    if (v.sai !== null && v.sai >= 0.2) {
      alerts.push(`<div class="alert-box-red"><strong>RNA Splicing Alert (SpliceAI = ${fmt(v.sai)} &ge; 0.20):</strong> Potential exonic or near-junction splice disruption. Evaluate under ClinGen SVI splicing guidelines alongside RNA/RT-PCR testing in parallel with missense scores.</div>`);
    }
    if (v.p === "p.Glu188Asp") {
      alerts.push(`<div class="alert-box"><strong>gnomAD QC Warning:</strong> p.Glu188Asp is a non-PASS homozygote outside the quality-filtered benchmark set; verify sequencing quality before applying benign frequency criteria.</div>`);
    } else if (v.hom > 0 && v.vus) {
      alerts.push(`<div class="alert-box"><strong>PASS Homozygote Observed (Hom = ${v.hom}):</strong> All 8 quality-passing unlabeled VUS homozygotes scored below 0.50 on both the baseline integrative model and the four-model ensemble.</div>`);
    }
    if (v.mcd && v.mcd.y === 0) {
      alerts.push(`<div class="alert-box"><strong>Brain MRI Provenance Note:</strong> Across all 46 purely neuromuscular records in Table S12, 0/46 documented an explicit normal individual brain MRI. Review primary cortical neuroimaging directly alongside domain enrichment.</div>`);
    }

    // Calibrator grid (AM + REVEL across key calibrators)
    const amCells = amCals.map((c) => {
      const res = classifyScore(v.am, c);
      return `<div class="calib-cell"><span class="cname">${esc(c.short)}</span><span class="tag ${res.cls}">${esc(res.code)}</span></div>`;
    }).join("");
    const revCells = revCals.slice(0, 6).map((c) => {
      const res = classifyScore(v.rev, c);
      return `<div class="calib-cell"><span class="cname">${esc(c.short)}</span><span class="tag ${res.cls}">${esc(res.code)}</span></div>`;
    }).join("");

    // Policy simulator rows (GW, 86-Cluster, PredictMD, Exact): omit net sum when AlphaMissense is missing (unscored MNVs)
    const polCals = ["gw", "cluster86", "predictmd", "exact"].map((id) => amCals.find((c) => c.id === id));
    const polHtml = polCals.map((c) => {
      if (v.am === null || v.am === undefined) {
        return `<div class="calib-cell"><span class="cname">${esc(c.short)}</span><span class="tag tag-muted">BP4 not assessable (missing missense score)</span></div>`;
      }
      const bp4 = bp4PointsUnderPolicy(v.am, c, activePolicy);
      const net = pm2Pts + bp4;
      const cls = net <= -1 ? "tag-amber" : (net === 0 ? "tag-muted" : "tag-teal");
      return `<div class="calib-cell"><span class="cname">${esc(c.short)}</span><span class="tag ${cls}">PM2 (${pm2Pts > 0 ? "+1" : "0"}) + BP4 (${bp4}) = Net ${net > 0 ? `+${net}` : net}</span></div>`;
    }).join("");

    // Multi-DNA-allele selector when multiple nucleotide variants encode the identical amino-acid change (e.g. p.Met581Leu)
    const sameProtein = variants.filter((x) => x.p === v.p);
    const multiAlleleHtml = sameProtein.length > 1
      ? `<div class="alert-box" style="margin-block:0.55rem;padding:0.5rem 0.75rem;display:flex;flex-wrap:wrap;align-items:center;gap:0.4rem;">
          <strong>Multiple DNA alleles encode <code>${esc(v.p)}</code> (${sameProtein.length}):</strong>
          ${sameProtein.map((x) => {
            const active = x.c === v.c;
            const cvShort = x.cv.replace("classifications of pathogenicity", "").trim();
            return `<button type="button" class="chip" data-switch-c="${esc(x.c)}" ${active ? 'style="background:var(--accent);color:#fff;border-color:var(--accent);"' : ""}>${esc(x.c)} (${esc(cvShort)}${x.st ? `, ${x.st}*` : ""})</button>`;
          }).join("")}
        </div>`
      : "";

    // Plain-language synthesis separating reference classification, missense/integrative score, domain, and splicing
    const isMotorStalk = v.reg === "AAA1-AAA4a" || v.reg === "Stalk/MTBD" || v.reg === "AAA4b-AAA6";
    const domDesc = `${v.dom} (${v.reg}${isMotorStalk ? "; motor/stalk region enriched for reported MCD" : ""})`;
    let refPart = "";
    if (v.bm === "P") refPart = `ClinVar reference: ${v.cv} (${v.st}-star benchmark P/LP).`;
    else if (v.bm === "B") refPart = `ClinVar reference: ${v.cv} (${v.st}-star benchmark B/LB).`;
    else if (v.vus) refPart = `ClinVar status: ${v.cv} (unresolved).`;
    else if (/pathogenic|benign/i.test(v.cv)) refPart = `ClinVar status: ${v.cv} (${v.st}-star, outside 1-star benchmark).`;
    else refPart = `ClinVar status: ${v.cv === "LOVD_v3_Only" ? "LOVD v3 only" : "not classified in ClinVar"}.`;

    let scorePart = "";
    if (v.s1c === null) {
      scorePart = `Computational score: multinucleotide substitution lacking dbNSFP missense scores in ${domDesc}.`;
    } else if (v.s1c >= 0.85) {
      scorePart = `Computational score: high integrative ensemble (${fmt(v.s1c)}; dynein structure ${fmt(v.t1a)}, LOCO ${fmt(v.loco)}) in ${domDesc}.`;
    } else if (v.s1c <= 0.15) {
      scorePart = v.bm === "P" || (/pathogenic/i.test(v.cv) && !/conflicting/i.test(v.cv))
        ? `Computational score: low missense/integrative ensemble (${fmt(v.s1c)}) in ${domDesc}, discordant with ClinVar pathogenicity (missense scores do not override clinical classification).`
        : `Computational score: low integrative ensemble (${fmt(v.s1c)}) in ${domDesc}.`;
    } else {
      scorePart = `Computational score: intermediate integrative ensemble (${fmt(v.s1c)}) in ${domDesc}; segregation, phenotype, and functional evidence carry primary weight.`;
    }
    const splicePart = (v.sai !== null && v.sai >= 0.2)
      ? ` Splicing: SpliceAI ${fmt(v.sai)} >= 0.20 flags a candidate RNA splicing effect independent of missense prediction.`
      : "";
    const takeHome = `${refPart} ${scorePart}${splicePart}`;

    const xmlHtml = v.xml
      ? `<p class="mt-sm" style="font-size:0.82rem;color:var(--fg-muted)"><strong>ClinVar XML Audit (${esc(v.xml.vcv)}, ${esc(v.xml.scvs)} SCVs):</strong> ${esc(v.xml.sub)}: ${esc(v.xml.note)}</p>`
      : "";
    const ag2Html = v.ag2
      ? `<div class="policy-box" style="margin-block-end:0.65rem;">
          <strong>Paired AlphaGenome 2 Predicted RNA &amp; Splicing (${esc(v.ag2.coh)}; 12 Reference Tissues, Research Use Only):</strong>
          <div class="detail-grid" style="margin-top:0.4rem;margin-bottom:0.25rem;">
            <div class="detail-stat"><span>Mean |&Delta; Transcript RNA|</span><strong>${fmt(v.ag2.tx, 3)}%</strong></div>
            <div class="detail-stat"><span>Mean |&Delta; Exon RNA|</span><strong>${fmt(v.ag2.ex, 3)}%</strong></div>
            <div class="detail-stat"><span>Max |&Delta; Usage| (500 nt)</span><strong>${fmt(v.ag2.use, 2)} pp</strong></div>
            <div class="detail-stat"><span>Reading-Frame Triage</span><strong>${esc(v.ag2.cls)}</strong></div>
          </div>
          ${v.ag2.ev ? `<p style="margin:0.25rem 0 0;font-size:0.79rem;color:var(--fg-muted)"><strong>Predicted Event:</strong> <code>${esc(v.ag2.ev)}</code> &middot; <strong>Protein Effect:</strong> ${esc(v.ag2.prot)} &middot; <strong>Median Share:</strong> ${v.ag2.frac !== null ? `${v.ag2.frac}%` : "n/a"} (peak: ${esc(v.ag2.peak)}) &middot; <strong>3D Context:</strong> ${esc(v.ag2.d3)}.</p>` : (v.ag2.sc ? `<p style="margin:0.25rem 0 0;font-size:0.79rem;color:var(--fg-muted)">Discretely scanned across 17 GTEx/ENCODE RNA-seq tracks (90-allele prioritized screen): no cataloged cis-local aberrant junction met the &ge;0.50 raw prefilter.</p>` : `<p style="margin:0.25rem 0 0;font-size:0.79rem;color:var(--fg-muted)">Evaluated by canonical flanking-junction and 500-nt splice-site usage screening only (396-allele clinical/reference subset; not part of the 90-allele discrete aberrant-junction scan).</p>`)}
        </div>`
      : `<p class="mt-sm" style="font-size:0.79rem;color:var(--fg-muted)"><strong>AlphaGenome 2 Splicing Screen:</strong> Not in the 486-allele prioritized reference/literature/splice-alert screen (see SpliceAI score above; global addition left ClinVar discrimination unchanged).</p>`;

    host.innerHTML = `
      <div class="detail-card" aria-live="polite">
        <div class="detail-header">
          <div>
            <h3 class="detail-title"><code>${esc(v.p)}</code> (${esc(v.sp)}) &middot; <code>${esc(v.c)}</code></h3>
            <span style="font-size:0.82rem;color:var(--fg-muted)">GRCh38 <code>chr14:${esc(v.g)}</code> &middot; ${esc(v.dom)} &middot; Source: ${esc(v.src)}</span>
          </div>
          <div style="display:flex;flex-wrap:wrap;gap:0.45rem;">
            <button type="button" class="btn btn-primary" id="btn-jump-3d">Inspect aa ${v.aa} in 3D Homodimer</button>
            <a class="btn btn-secondary" target="_blank" rel="noopener" href="${ucscLink(v.pos)}">View in UCSC Browser</a>
            <a class="btn btn-secondary" href="${buildCollabMailto(v)}" title="Open a de-identified collaboration email to Univ.-Prof. Dr. med. Sebahattin Cirak">${v.vus ? "Collaborate on this VUS" : "Inquire / Collaborate"}</a>
          </div>
        </div>

        ${multiAlleleHtml}

        <div class="clinical-summary-box">
          <div class="clinical-pills">${pills.join("")}</div>
          <p style="margin:0;"><strong>Plain-Language Summary:</strong> ${esc(takeHome)}</p>
        </div>

        ${alerts.join("")}

        <div class="detail-grid">
          <div class="detail-stat"><span>Integrative Ensemble (v9.4.21) <em style="font-size:0.68rem;color:var(--fg-muted);display:block;">Research Score (Uncalibrated for ACMG/AMP)</em></span><strong>${fmt(v.s1c)}</strong></div>
          <div class="detail-stat"><span>Baseline Integrative Model <em style="font-size:0.68rem;color:var(--fg-muted);display:block;">Research Score (Uncalibrated for ACMG/AMP)</em></span><strong>${fmt(v.s0)}</strong></div>
          <div class="detail-stat"><span>Dynein Structural Score</span><strong>${fmt(v.t1a)}</strong></div>
          <div class="detail-stat"><span>31-Codon LOCO</span><strong>${fmt(v.loco)}</strong></div>
          <div class="detail-stat"><span>AlphaMissense</span><strong>${fmt(v.am)}</strong></div>
          <div class="detail-stat"><span>REVEL</span><strong>${fmt(v.rev)}</strong></div>
          <div class="detail-stat"><span>BayesDel-noAF / MPC</span><strong>${fmt(v.bd, 3)} / ${fmt(v.mpc, 2)}</strong></div>
          <div class="detail-stat"><span>SpliceAI Max 1D</span><strong>${fmt(v.sai)}</strong></div>
        </div>

        ${ag2Html}

        <div style="margin-block-end:0.65rem;">
          <strong style="font-size:0.84rem;">AlphaMissense Across All 8 ACMG/AMP Calibrators (Prior 0.0441):</strong>
          <div class="calib-mini-grid">${amCells}</div>
        </div>

        <div class="policy-box">
          <strong>Interactive Two-Criterion Point-Balance Comparator (<code>PM2_Supporting + BP4</code>, AlphaMissense):</strong>
          <div class="policy-controls" role="group" aria-label="Compare BP4 scoring policies">
            <button type="button" class="policy-btn" data-policy="policy1" aria-pressed="${activePolicy === "policy1"}">Policy 1: Uncapped Mod (-2)</button>
            <button type="button" class="policy-btn" data-policy="policy2" aria-pressed="${activePolicy === "policy2"}">Policy 2: Cap &gt;0.099 at -1</button>
            <button type="button" class="policy-btn" data-policy="policy3" aria-pressed="${activePolicy === "policy3"}">Policy 3: Blanket Cap (-1)</button>
          </div>
          <div class="calib-mini-grid" style="margin-block-end:0;">${polHtml}</div>
          <p style="margin:0.4rem 0 0;font-size:0.78rem;color:var(--fg-muted)">
            Compares <code>PM2_Supporting</code> (${pm2Pts > 0 ? "+1 for AC = 0" : "0 for AC > 0"}) combined with <code>BP4</code> across all three scenarios.
            <strong>Local AC = 0 stability at &le;0.099:</strong> omitting each of the 5 benign components in &le;0.099 raises the 90% Katz upper limit from 0.161 to 0.185-0.196 (&gt; 0.173 Moderate target in 5/5 deletions), whereas &le;0.169 stays at 0.082-0.087 across all 10 deletions (&le; 0.416 Supporting target). Full classification requires integrating segregation, phenotype, splicing, and functional evidence.
          </p>
        </div>

        <details class="biophysics-details" ${viewMode === "scientist" ? "open" : ""}>
          <summary>Full Calibration &amp; Statistical Breakdown (REVEL 6 Calibrators, ESM1b, Compact 3D &amp; Provenance)</summary>
          <div style="margin-block-start:0.6rem;">
            <strong style="font-size:0.82rem;">REVEL Across 6 ACMG/AMP Calibrators:</strong>
            <div class="calib-mini-grid">${revCells}</div>
            <p style="margin:0.35rem 0 0;font-size:0.81rem;color:var(--fg-muted)">
              ESM1b raw: <code>${fmt(v.esm, 3)}</code> &middot; Compact 3D (pure 3D+LOCO): <code>${fmt(v.c3d)}</code>
              ${v.mcd ? ` &middot; Phenotype source: <code>${esc(v.mcd.src)}</code> (${esc(v.mcd.ref)})` : ""}
            </p>
            ${xmlHtml}
          </div>
        </details>
      </div>
    `;

    document.getElementById("btn-jump-3d")?.addEventListener("click", () => {
      currentSiteResnum = v.aa || 306;
      currentSiteCKey = v.c || null;
      const inp = document.getElementById("mol-resnum");
      if (inp) inp.value = String(currentSiteResnum);
      if (activateTabFn) activateTabFn("tab-structure", false);
      highlightResidue3D(currentSiteResnum, v.c);
    });

    host.querySelectorAll("[data-switch-c]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = variants.find((x) => x.c === btn.dataset.switchC);
        if (target) {
          renderDetailCard(target);
          renderTable();
        }
      });
    });

    host.querySelectorAll(".policy-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        activePolicy = btn.dataset.policy;
        renderDetailCard(v);
      });
    });
  }

  /* ========================================================================
   * 4. Filter, Sort & Render 4,386 Variant Table
   * ====================================================================== */
  function applyFilters() {
    const q = (document.getElementById("var-search")?.value || "").trim().toLowerCase();
    const reg = document.getElementById("region-filter")?.value || "all";
    const cohort = document.getElementById("cohort-filter")?.value || "all";

    filtered = variants.filter((v) => {
      if (reg !== "all" && v.reg !== reg) return false;
      if (cohort === "vus" && !(v.vus && v.am !== null)) return false;
      if (cohort === "vus_ac0" && !(v.vus && v.ac === 0 && v.am !== null)) return false;
      if (cohort === "disc" && !v.disc) return false;
      if (cohort === "bm_p" && v.bm !== "P") return false;
      if (cohort === "bm_b" && v.bm !== "B") return false;
      if (cohort === "mcd" && !v.mcd) return false;
      if (cohort === "func" && !v.func) return false;
      if (cohort === "splice" && !(v.sai !== null && v.sai >= 0.2)) return false;
      if (q) {
        const hay = `${v.p} ${v.sp} ${v.c} ${v.g} ${v.aa} ${v.reg} ${v.dom} ${v.cv}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    filtered.sort((a, b) => {
      let va = a[sortCol];
      let vb = b[sortCol];
      if (typeof va === "string" || typeof vb === "string") {
        const cmp = String(va ?? "").localeCompare(String(vb ?? ""));
        return sortDir === "asc" ? cmp : -cmp;
      }
      const na = va === null || va === undefined ? -1e9 : Number(va);
      const nb = vb === null || vb === undefined ? -1e9 : Number(vb);
      return sortDir === "asc" ? na - nb : nb - na;
    });

    visibleLimit = 120;
    renderTable();
  }

  function renderTable() {
    const tbody = document.getElementById("variants-tbody");
    const meta = document.getElementById("variants-meta");
    const moreBtn = document.getElementById("btn-show-more");
    if (!tbody) return;

    const slice = filtered.slice(0, visibleLimit);
    meta.textContent = `Showing ${slice.length.toLocaleString()} of ${filtered.length.toLocaleString()} matching missense alleles (out of ${variants.length.toLocaleString()} total). Click any row to inspect all 8 calibrators and BP4 policies.`;

    const pmd = summary.calibrators_am.find((c) => c.id === "predictmd");
    const ex = summary.calibrators_am.find((c) => c.id === "exact");

    if (filtered.length === 0) {
      const rawQ = (document.getElementById("var-search")?.value || "").trim();
      const qLabel = rawQ ? ` for <code>${esc(rawQ)}</code>` : "";
      tbody.innerHTML = `
        <tr>
          <td colspan="9">
            <div class="empty-state-box">
              <p><strong>No matching cataloged missense allele found${qLabel}</strong> in the 4,386-variant atlas. Novel or uncataloged <em>DYNC1H1</em> variants are not computed automatically in the browser.</p>
              <p>If you are evaluating a novel or uncertain clinical or research variant, we welcome strictly de-identified scientific or clinical collaboration.</p>
              <div style="display:flex;flex-wrap:wrap;gap:0.5rem;">
                <a class="btn btn-primary" href="${buildCollabMailto(rawQ)}">Collaborate / Inquire${rawQ ? ` on ${esc(rawQ)}` : ""} (De-Identified)</a>
                <a class="btn btn-secondary" href="#collaboration">View Collaboration &amp; Privacy Details</a>
              </div>
            </div>
          </td>
        </tr>
      `;
      moreBtn.hidden = true;
      return;
    }

    tbody.innerHTML = slice.map((v) => {
      const sel = selectedVariant && selectedVariant.p === v.p && selectedVariant.c === v.c ? "row-selected" : "";
      const cPmd = classifyScore(v.am, pmd);
      const cEx = classifyScore(v.am, ex);
      let badge = "";
      if (v.bm === "P") {
        badge = `<span class="tag tag-red">${esc(v.cv)} (${v.st}&#9733;)</span> <span class="tag tag-violet" title="Included in 360-allele ClinVar reference benchmark">Ref BM</span>`;
      } else if (v.bm === "B") {
        badge = `<span class="tag tag-teal">${esc(v.cv)} (${v.st}&#9733;)</span> <span class="tag tag-violet" title="Included in 360-allele ClinVar reference benchmark">Ref BM</span>`;
      } else if (v.vus) {
        badge = `<span class="tag tag-amber">VUS/Conf</span>`;
      } else if (/pathogenic/i.test(v.cv) && !/conflicting/i.test(v.cv)) {
        badge = `<span class="tag tag-red">${esc(v.cv)} (${v.st}&#9733;)</span> <span class="tag tag-muted" title="Classified in ClinVar, outside 360-allele 1-star benchmark">Non-BM</span>`;
      } else if (/benign/i.test(v.cv) && !/conflicting/i.test(v.cv)) {
        badge = `<span class="tag tag-teal">${esc(v.cv)} (${v.st}&#9733;)</span> <span class="tag tag-muted" title="Classified in ClinVar, outside 360-allele 1-star benchmark">Non-BM</span>`;
      } else if (v.cv === "LOVD_v3_Only") {
        badge = `<span class="tag tag-muted">LOVD v3 only</span>`;
      } else {
        badge = `<span class="tag tag-muted">Unlisted</span>`;
      }
      const discTag = v.disc ? ` <span class="tag tag-amber" title="Exact vs PredictMD AM disagree">Diff</span>` : "";
      return `
        <tr class="${sel}" data-key="${esc(v.c)}">
          <th scope="row"><code>${esc(v.p)}</code><br><span style="font-size:0.75rem;color:var(--fg-muted)">${esc(v.c)}</span></th>
          <td>${v.aa} <span style="font-size:0.76rem;color:var(--fg-muted)">(${esc(v.reg)})</span></td>
          <td>${badge}${discTag}</td>
          <td>${v.ac === 0 ? "<strong>0</strong>" : v.ac}</td>
          <td><strong>${fmt(v.s1c)}</strong></td>
          <td>${fmt(v.am)}</td>
          <td>${fmt(v.rev)}</td>
          <td>${fmt(v.t1a)} / ${fmt(v.loco)}</td>
          <td><span class="tag ${cPmd.cls}">${esc(cPmd.code.split(" ")[0])} ${esc(cPmd.code.split(" ")[1] || "")}</span> / <span class="tag ${cEx.cls}">${esc(cEx.code.split(" ")[0])} ${esc(cEx.code.split(" ")[1] || "")}</span></td>
        </tr>
      `;
    }).join("");

    moreBtn.hidden = slice.length >= filtered.length;
    if (!moreBtn.hidden) {
      moreBtn.textContent = `Show next 150 rows (${(filtered.length - slice.length).toLocaleString()} remaining)`;
    }
  }

  function selectVariantByQuery(qStr) {
    const q = qStr.trim().toLowerCase();
    const exactC = variants.find((v) => v.c.toLowerCase() === q);
    const exactP = variants.filter((v) => v.p.toLowerCase() === q || v.sp.toLowerCase() === q);
    exactP.sort((a, b) => ((b.bm ? 10 : 0) + (b.st || 0)) - ((a.bm ? 10 : 0) + (a.st || 0)));
    const match = exactC || exactP[0] || variants.find((v) => `${v.p} ${v.sp} ${v.c}`.toLowerCase().includes(q));
    if (match) {
      renderDetailCard(match);
      renderTable();
    }
  }

  /* ========================================================================
   * 5. Tab 2 (Calibration & Integrative Models) + Tab 4 (LoF, Splicing & Hub)
   * ====================================================================== */
  function renderTab2Tables() {
    const t1Body = document.getElementById("t1-tbody");
    if (t1Body) {
      t1Body.innerHTML = summary.table1.map((r) => `
        <tr ${r.model === "Integrative ensemble" ? 'style="font-weight:600;background:var(--accent-soft);"' : ""}>
          <th scope="row">${esc(r.group)}</th>
          <td>${esc(r.model)}</td>
          <td>${fmt(r.auroc)}</td>
          <td>${fmt(r.ap)}</td>
          <td>${r.logloss !== null ? fmt(r.logloss) : "NA"}</td>
          <td>${r.brier !== null ? fmt(r.brier) : "NA"}</td>
          <td>${esc(r.delta)}</td>
        </tr>
      `).join("");
    }

    const t3Body = document.getElementById("t3-tbody");
    if (t3Body) {
      t3Body.innerHTML = summary.table3.map((r) => `
        <tr>
          <th scope="row">${esc(r.pred)}</th>
          <td>${esc(r.method)}</td>
          <td>${esc(r.pp3)}</td>
          <td>${esc(r.bp4)}</td>
          <td>${esc(r.bm)}</td>
          <td>${esc(r.bp4_p)}</td>
          <td><strong>${r.vus_mod}</strong></td>
          <td>${esc(r.ac0_pol)}</td>
          <td>${esc(r.func)}</td>
        </tr>
      `).join("");
    }

    const lrBody = document.getElementById("ac0-lr-tbody");
    if (lrBody) {
      lrBody.innerHTML = summary.ac0_lr.map((r) => {
        const cls = r.ok === "pass" ? "tag-green" : (r.ok === "borderline" ? "tag-amber" : "tag-red");
        const lbl = r.ok === "pass" ? "Supported" : (r.ok === "borderline" ? "Borderline" : "Unconfirmed");
        return `
          <tr>
            <th scope="row">${esc(r.band)}</th>
            <td><code>${esc(r.range)}</code></td>
            <td>${esc(r.pb)}</td>
            <td>${esc(r.lr)}</td>
            <td>${esc(r.katz)}</td>
            <td>${esc(r.boot)}</td>
            <td><span class="tag ${cls}">${lbl}</span></td>
          </tr>
        `;
      }).join("");
    }

    const s16Body = document.getElementById("s16-tbody");
    if (s16Body) {
      s16Body.innerHTML = summary.table_s16.map((r) => `
        <tr>
          <th scope="row">${esc(r.endpoint)}</th>
          <td>${esc(r.baseline)}</td>
          <td>${esc(r.added)}</td>
          <td>${r.n} (${r.groups})</td>
          <td>${fmt(r.base_auc)}</td>
          <td><strong>${fmt(r.ext_auc)}</strong></td>
          <td>${r.delta >= 0 ? "+" : ""}${fmt(r.delta)} (${r.ci_lo >= 0 ? "+" : ""}${fmt(r.ci_lo)} to ${r.ci_hi >= 0 ? "+" : ""}${fmt(r.ci_hi)})</td>
        </tr>
      `).join("");
    }
  }

  function renderTab4Sentinels() {
    const tbody = document.getElementById("sentinels-tbody");
    if (!tbody) return;
    tbody.innerHTML = summary.sentinels.map((s) => `
      <tr>
        <th scope="row"><code>${esc(s.variant)}</code></th>
        <td><code>${esc(s.grch38)}</code></td>
        <td>${esc(s.class)}</td>
        <td>${s.ac} / ${s.hom}</td>
        <td>${esc(s.score)}</td>
        <td>${esc(s.clinvar)}</td>
        <td>${esc(s.clinical_note)}</td>
      </tr>
    `).join("");

    const copyBtn = document.getElementById("btn-copy-hub");
    const hubInp = document.getElementById("hub-url-input");
    const fb = document.getElementById("copy-feedback");
    if (copyBtn && hubInp) {
      copyBtn.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(hubInp.value);
          fb.textContent = "Copied GRCh38 UCSC hub.txt URL to clipboard.";
        } catch {
          hubInp.select();
          fb.textContent = "Selected URL (press Ctrl/Cmd+C to copy).";
        }
      });
    }
  }

  /* ========================================================================
   * 6. Interactive 3D Homodimer Viewer (3Dmol.js, lazy loaded)
   * ====================================================================== */
  async function fetchPdb(stateKey) {
    if (pdbCache[stateKey]) return pdbCache[stateKey];
    const fname = stateKey === "on"
      ? "webapp/pdb/DYNC1H1_Homodimer_ON_Active_DDA_9292AA_CA.pdb"
      : "webapp/pdb/DYNC1H1_Homodimer_OFF_Phi_9292AA_CA.pdb";
    const resp = await fetch(fname);
    if (!resp.ok) throw new Error(`Failed to fetch ${fname} (${resp.status})`);
    const txt = await resp.text();
    pdbCache[stateKey] = txt;
    return txt;
  }

  async function ensureMolViewer() {
    const status = document.getElementById("mol-status");
    const canvas = document.getElementById("mol-canvas");
    if (!canvas) return;
    if (typeof window.$3Dmol === "undefined") {
      status.textContent = "3Dmol.js library unavailable offline; structural coordinates remain stored in webapp/pdb/.";
      return;
    }
    if (!viewerInitialized) {
      molViewer = window.$3Dmol.createViewer(canvas, { backgroundColor: "#161b22" });
      viewerInitialized = true;
    }
    status.textContent = `Loading ${currentPdbState === "on" ? "Activated ON-DDA-LIS1" : "Autoinhibited OFF-Phi"} 9,292-AA CA homodimer...`;
    try {
      const pdbText = await fetchPdb(currentPdbState);
      molViewer.removeAllModels();
      molViewer.removeAllLabels();
      molViewer.addModel(pdbText, "pdb");
      applyDomainStyling();
      molViewer.zoomTo();
      molViewer.render();
      status.textContent = `Loaded ${currentPdbState === "on" ? "Activated ON-DDA-LIS1 transport state" : "Autoinhibited OFF-Phi particle"} (2 x 4,646 aa CA homodimer). Highlighting residue ${currentSiteResnum} on both heavy chains.`;
    } catch (err) {
      status.textContent = `3D viewer load note: ${err.message}`;
    }
  }

  function applyDomainStyling() {
    if (!molViewer || !summary) return;
    molViewer.setStyle({}, { cartoon: { color: "#64748b", opacity: 0.45, thickness: 0.45 } });
    // Chain A colored by the 6 dynein regions
    summary.domains.forEach((d) => {
      molViewer.setStyle({ chain: "A", resi: `${d.start}-${d.end}` }, {
        cartoon: { color: d.color, opacity: 0.95, thickness: 0.7 }
      });
    });
    // Chain B subtle slate reference
    molViewer.setStyle({ chain: "B" }, {
      cartoon: { color: "#94a3b8", opacity: 0.48, thickness: 0.5 }
    });
  }

  function highlightResidue3D(resnum, cKey = null) {
    const r = Math.max(1, Math.min(4646, Number(resnum) || 306));
    const effectiveCKey = cKey || (r === currentSiteResnum ? currentSiteCKey : null);
    currentSiteResnum = r;
    const domObj = summary.domains.find((d) => r >= d.start && r <= d.end) || summary.domains[0];
    const matching = variants.filter((v) => v.aa === r);
    const vRef = (effectiveCKey ? matching.find((v) => v.c === effectiveCKey) : null)
      || ((selectedVariant && selectedVariant.aa === r) ? selectedVariant : null)
      || matching.find((v) => v.bm === "P")
      || matching.find((v) => v.bm === "B")
      || matching[0];
    currentSiteCKey = vRef ? vRef.c : null;

    const sb = document.getElementById("mol-sidebar-list");
    if (sb) {
      sb.innerHTML = `
        <div><dt>Selected Residue</dt><dd>Codon ${r} (${vRef ? `${esc(vRef.p)} &middot; ${esc(vRef.c)}` : "Q14204"})</dd></div>
        <div><dt>Conformational State</dt><dd>${currentPdbState === "on" ? "Activated ON-DDA-LIS1 Complex" : "Autoinhibited OFF-Phi Particle"}</dd></div>
        <div><dt>Dynein Region</dt><dd>${esc(domObj.name)} (aa ${domObj.start} to ${domObj.end})</dd></div>
        <div><dt>Mechanistic Role</dt><dd style="font-weight:400;font-size:0.82rem;">${esc(domObj.role)}</dd></div>
        <div><dt>Cataloged Missense at Codon ${r}</dt><dd>${matching.length > 0 ? matching.map((x) => `${esc(x.p)} [${esc(x.c)}] (Ensemble ${fmt(x.s1c)})`).join("; ") : "None in 4,386 cataloged alleles"}</dd></div>
      `;
    }

    if (!molViewer) return;
    applyDomainStyling();
    molViewer.removeAllLabels();
    molViewer.addStyle({ resi: r }, { sphere: { color: "#FF3B30", radius: 4.5 } });
    molViewer.addLabel(`aa ${r}${vRef ? ` (${vRef.sp})` : ""}`, {
      fontSize: 12,
      backgroundColor: "#111827",
      fontColor: "#ffffff",
      borderColor: "#BC3C29",
      borderThickness: 1.2
    }, { chain: "A", resi: r });
    molViewer.zoomTo({ resi: r }, 500);
    molViewer.render();
  }

  function init3DControls() {
    const selState = document.getElementById("mol-state");
    const inpRes = document.getElementById("mol-resnum");
    const btnGo = document.getElementById("mol-focus-btn");
    const btnReset = document.getElementById("mol-reset-btn");

    selState?.addEventListener("change", () => {
      currentPdbState = selState.value;
      ensureMolViewer().then(() => highlightResidue3D(currentSiteResnum, currentSiteCKey));
    });
    btnGo?.addEventListener("click", () => highlightResidue3D(inpRes.value, null));
    btnReset?.addEventListener("click", () => {
      if (molViewer) {
        molViewer.zoomTo();
        molViewer.render();
      }
    });
    document.querySelectorAll("[data-mol-site]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const res = Number(btn.dataset.molSite);
        const cKey = btn.dataset.molC || null;
        if (inpRes) inpRes.value = String(res);
        highlightResidue3D(res, cKey);
      });
    });

    // Domain legend bar
    const bar = document.getElementById("domain-bar");
    const leg = document.getElementById("domain-legend");
    if (bar && leg && summary) {
      bar.innerHTML = summary.domains.map((d) => {
        const pct = ((d.end - d.start + 1) / 4646) * 100;
        return `<div style="width:${pct.toFixed(2)}%;background:${d.color}" title="${esc(d.name)} (aa ${d.start}-${d.end})"></div>`;
      }).join("");
      leg.innerHTML = summary.domains.map((d) =>
        `<span><span class="domain-swatch" style="background:${d.color}"></span>${esc(d.name)} (${d.start}–${d.end})</span>`
      ).join("");
    }
  }

  /* ========================================================================
   * 7. Boot
   * ====================================================================== */
  async function boot() {
    initTheme();
    initTabs();
    initTooltips();

    try {
      const [vResp, sResp] = await Promise.all([
        fetch("webapp/data/variants_4386.json"),
        fetch("webapp/data/summary_v9.json")
      ]);
      variants = await vResp.json();
      summary = await sResp.json();
    } catch (err) {
      document.getElementById("variants-meta").textContent = `Data load error: ${err.message}. Serve via local HTTP server (python3 -m http.server).`;
      return;
    }

    initViewMode();
    renderTab2Tables();
    renderTab4Sentinels();
    init3DControls();

    // Wire search & filters
    document.getElementById("var-search")?.addEventListener("input", applyFilters);
    document.getElementById("region-filter")?.addEventListener("change", applyFilters);
    document.getElementById("cohort-filter")?.addEventListener("change", applyFilters);
    document.getElementById("btn-show-more")?.addEventListener("click", () => {
      visibleLimit += 150;
      renderTable();
    });

    // Wire table sorting
    document.querySelectorAll("#variants-table thead button.sort-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const col = btn.dataset.sort;
        if (sortCol === col) sortDir = sortDir === "desc" ? "asc" : "desc";
        else {
          sortCol = col;
          sortDir = col === "aa" || col === "ac" ? "asc" : "desc";
        }
        applyFilters();
      });
    });

    // Wire row clicks
    document.getElementById("variants-tbody")?.addEventListener("click", (ev) => {
      const tr = ev.target.closest("tr[data-key]");
      if (!tr) return;
      const key = tr.dataset.key;
      const found = variants.find((v) => v.c === key);
      if (found) {
        renderDetailCard(found);
        renderTable();
      }
    });

    // Quick-inspect chips
    document.querySelectorAll("[data-preset-var]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const q = btn.dataset.presetVar;
        const inp = document.getElementById("var-search");
        if (inp) inp.value = q;
        document.getElementById("region-filter").value = "all";
        document.getElementById("cohort-filter").value = "all";
        applyFilters();
        selectVariantByQuery(q);
      });
    });

    // Copy collaboration email button
    const copyEmailBtn = document.getElementById("btn-copy-email");
    const copyEmailFb = document.getElementById("copy-email-feedback");
    if (copyEmailBtn) {
      copyEmailBtn.addEventListener("click", async () => {
        const addr = "sebahattin.cirak@uni-ulm.de";
        try {
          await navigator.clipboard.writeText(addr);
          if (copyEmailFb) copyEmailFb.textContent = "Copied sebahattin.cirak@uni-ulm.de to clipboard.";
        } catch (_) {
          if (copyEmailFb) copyEmailFb.textContent = "Email: sebahattin.cirak@uni-ulm.de";
        }
      });
    }

    // Handle URL query params (?variant=H306R & ?tab=calibration|structure|lof|guide)
    const params = new URLSearchParams(window.location.search);
    const qVar = params.get("variant");
    const qTab = params.get("tab");
    if (qVar) {
      const inp = document.getElementById("var-search");
      if (inp) inp.value = qVar;
      applyFilters();
      selectVariantByQuery(qVar);
    } else {
      applyFilters();
      selectVariantByQuery("p.His306Arg");
    }

    const tabMap = {
      atlas: "tab-atlas",
      calibration: "tab-calibration",
      structure: "tab-structure",
      lof: "tab-lof",
      guide: "tab-guide"
    };
    if (qTab && tabMap[qTab] && activateTabFn) {
      activateTabFn(tabMap[qTab], false);
    }
  }

  document.addEventListener("DOMContentLoaded", boot);
})();
