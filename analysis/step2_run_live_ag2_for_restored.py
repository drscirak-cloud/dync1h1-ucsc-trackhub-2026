# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["alphagenome==2.1.0", "python-dotenv>=1.0", "pandas>=2.0", "numpy>=1.26"]
# ///
"""Step 2 (v9.5.0 Option A): Live AlphaGenome 2 (alphagenome==2.1.0, ALL_FOLDS, 1,048,576 bp)
inference for the 11 restored DYNC1H1 missense SNVs (8 restored >=1-star benchmark controls +
3 restored splicing-alert VUS: p.Ile969Ser, p.Val3017Met, p.Ser3111Gly).

Uses the exact 12 biosample conditions, 17 observed RNA-seq tracks, 78 MANE Select exons,
and bit-identical feature aggregation as DYNC1H1_AlphaGenome2.py / features.py.
"""

from __future__ import annotations

import hashlib
import importlib.metadata as im
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from threading import Event

import grpc
import numpy as np
import pandas as pd
from alphagenome.data import genome
from alphagenome.models.v2 import dna_client as dc
from dotenv import dotenv_values

ROOT = Path("/Users/sebinho1/Documents/dynein")
WORK = ROOT / "src" / "v9_5_hgg_option_a"
TARGETS_CSV = WORK / "data_v9_5" / "v9_5_ag2_targets_11.csv"
OUT_DIR = WORK / "ag2_restored"
CACHE_DIR = OUT_DIR / "checkpoints"

EX = [
    [101964572, 101964947], [101975711, 101975799], [101979318, 101979492], [101979718, 101979974],
    [101980363, 101980550], [101983018, 101983290], [101983381, 101983609], [101985686, 101986763],
    [101987452, 101987632], [101988702, 101988852], [101991526, 101991673], [101994183, 101994324],
    [101994672, 101994849], [101994985, 101995096], [101995180, 101995300], [101997034, 101997274],
    [101999988, 102000144], [102000285, 102000399], [102000953, 102001064], [102001144, 102001354],
    [102001534, 102001681], [102002536, 102002703], [102002791, 102002965], [102004517, 102004683],
    [102004761, 102004950], [102005041, 102005236], [102005887, 102006170], [102007007, 102007108],
    [102008177, 102008337], [102009842, 102010086], [102010275, 102010459], [102010739, 102010952],
    [102011874, 102012113], [102012313, 102012470], [102015104, 102015332], [102015855, 102016086],
    [102016348, 102016489], [102016765, 102016999], [102017087, 102017294], [102017382, 102017504],
    [102018450, 102018616], [102019892, 102020056], [102022750, 102022880], [102026573, 102026707],
    [102027173, 102027288], [102027382, 102027544], [102027618, 102027833], [102027936, 102028141],
    [102029538, 102029712], [102029818, 102029938], [102030161, 102030282], [102032271, 102032467],
    [102033064, 102033182], [102033268, 102033484], [102033975, 102034188], [102034324, 102034452],
    [102036488, 102036642], [102038459, 102038606], [102038697, 102038848], [102039000, 102039254],
    [102039411, 102039546], [102039637, 102039732], [102040235, 102040410], [102040597, 102040673],
    [102041573, 102041734], [102042012, 102042124], [102042227, 102042288], [102042383, 102042507],
    [102042634, 102042748], [102043874, 102044045], [102044273, 102044491], [102044594, 102044698],
    [102047816, 102048028], [102048515, 102048669], [102049439, 102049582], [102049713, 102049882],
    [102050070, 102050198], [102050434, 102056443],
]
COND = {
    "UBERON:0013756": "venous blood",
    "UBERON:0011907": "gastrocnemius medialis",
    "EFO:0000572": "lymphoblastoid cell line",
    "UBERON:0001323": "tibial nerve",
    "CL:0000100": "motor neuron",
    "CL:0011020": "neural progenitor cell",
    "UBERON:0006469": "C1 segment of cervical spinal cord",
    "UBERON:0001870": "frontal cortex",
    "UBERON:0002037": "cerebellum",
    "EFO:0002009": "fibroblast derived cell line",
    "UBERON:0001134": "skeletal muscle tissue",
    "UBERON:0001898": "hypothalamus",
}
OUTS = ("rna_seq", "splice_sites", "splice_site_usage", "splice_junctions")
OUTPUTS = [getattr(dc.OutputType, k.upper()) for k in OUTS]
WIDTH = dc.SEQUENCE_LENGTH_1MB
CANON = {(a[1], b[0]): f"E{i}-E{i+1}" for i, (a, b) in enumerate(zip(EX, EX[1:]), 1)}
CLIENT = im.version("alphagenome")


def utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def norm(x) -> str:
    return "" if pd.isna(x) else str(x)


def auth() -> str:
    for n in ("ALPHA_GENOME_API_KEY", "ALPHAGENOME_API_KEY"):
        if os.getenv(n):
            return os.environ[n].strip()
    env_p = Path.home() / ".env"
    if env_p.is_file():
        vals = dotenv_values(env_p, interpolate=False)
        for n in ("ALPHA_GENOME_API_KEY", "ALPHAGENOME_API_KEY"):
            if vals.get(n):
                return vals[n].strip()
    raise RuntimeError("Missing ALPHAGENOME_API_KEY / ALPHA_GENOME_API_KEY")


def channels(ref, alt, field: str, term: str):
    def index(data):
        if data is None:
            raise ValueError("Missing output: " + field)
        found = {}
        for i, m in enumerate(data.metadata.to_dict("records")):
            if norm(m.get("imputation_mode")).lower() != "observed":
                continue
            if norm(m.get("padding")).lower() in ("true", "1") or norm(m.get("name")).endswith("_padding"):
                continue
            strand = norm(m.get("strand"))
            st = norm(m.get("splice_site_type")).lower()
            if field == "rna_seq" and strand not in ("+", "."):
                continue
            if field in ("splice_sites", "splice_site_usage") and strand != "+":
                continue
            if field == "splice_sites" and st not in ("donor", "acceptor"):
                continue
            if norm(m.get("biosample_curie", m.get("ontology_curie"))) not in ("", term):
                raise ValueError("Incorrect tissue metadata")
            meta = dict(
                track=norm(m.get("name")),
                strand=strand,
                source=norm(m.get("data_source")),
                assay=norm(m.get("Assay title")),
                site=st,
                mode="observed",
            )
            k = tuple(meta.values())
            if k in found:
                raise ValueError("Nonunique track metadata")
            found[k] = (i, meta)
        return found

    a, b = index(ref), index(alt)
    if a.keys() != b.keys() or not a:
        raise ValueError(f"Unmatched observed tracks in {field} for {term}")
    for k, (i, meta) in a.items():
        yield i, b[k][0], meta


def vec(track, idx: int, interval):
    if track.resolution != 1 or track.values.ndim != 2:
        raise ValueError("Unexpected track geometry")
    it = track.interval or interval
    if it.chromosome != "chr14" or it.start > EX[0][0] or it.end < EX[-1][1]:
        raise ValueError("Track does not cover transcript")
    return np.asarray(track.values[EX[0][0] - it.start : EX[-1][1] - it.start, idx], dtype=float)


def parse_junctions(data, index: int) -> dict[tuple[int, int], float]:
    out = {}
    for z, j in enumerate(data.junctions):
        if j.strand != "+" or j.chromosome != "chr14" or j.start < EX[0][0] or j.end > EX[-1][1]:
            continue
        k = (int(j.start), int(j.end))
        val = float(data.values[z, index])
        if not math.isfinite(val) or k in out:
            raise ValueError("Invalid/nonunique junction")
        out[k] = val
    return out


def query_and_parse(model, vinfo: dict, term: str) -> dict:
    pos = int(vinfo["pos"])
    ref_b = str(vinfo["ref"])
    alt_b = str(vinfo["alt"])
    vid = f"chr14:{pos}:{ref_b}>{alt_b}"
    exon_n = int(vinfo["mapped_exon"])
    v = genome.Variant(chromosome="chr14", position=pos, reference_bases=ref_b, alternate_bases=alt_b)
    interval = v.reference_interval.resize(WIDTH)
    obj = model.predict_variant(interval=interval, variant=v, condition=term, requested_outputs=OUTPUTS)

    start = EX[0][0]
    z = pos - 1 - start
    ts = utc()
    base = dict(
        variant_id=vid,
        hgvs_c=str(vinfo["hgvs_c"]),
        hgvs_p=str(vinfo["hgvs_p"]),
        condition=term,
        tissue=COND[term],
        exon=exon_n,
        utc=ts,
        start0=int(interval.start),
        end0=int(interval.end),
    )
    assay_rows = {}
    junc_rows = []
    peak_rows = []

    def ident(info):
        return (info["source"], info["assay"])

    for field in OUTS:
        ref_o = getattr(obj.reference, field)
        alt_o = getattr(obj.alternate, field)
        for i, j, info in channels(ref_o, alt_o, field, term):
            if field == "splice_junctions":
                a = parse_junctions(ref_o, i)
                b = parse_junctions(alt_o, j)
                for k in sorted(a.keys() | b.keys()):
                    aa = a.get(k)
                    bb = b.get(k)
                    ev = CANON.get(k, "other")
                    tag = "paired" if (k in a and k in b) else ("REF_only" if k in a else "ALT_only")
                    delta = (bb - aa) if (aa is not None and bb is not None) else None
                    # Store flanking canonical/skip junctions and any non-canonical ('other') junction with signal >= 0.01
                    if (ev == "other" and max(aa or 0.0, bb or 0.0) >= 0.01) or ev in {f"E{exon_n-1}-E{exon_n}", f"E{exon_n}-E{exon_n+1}", f"E{exon_n-1}-E{exon_n+1}", f"E{exon_n-2}-E{exon_n}", f"E{exon_n}-E{exon_n+2}"}:
                        junc_rows.append(dict(
                            **base,
                            source=info["source"],
                            assay=info["assay"],
                            track=info["track"],
                            intron_start0=k[0],
                            intron_end0=k[1],
                            event=ev,
                            returned=tag,
                            REF=aa,
                            ALT=bb,
                            delta_ALT_REF=delta,
                        ))
                    if ident(info) in assay_rows:
                        if ev == f"E{exon_n-1}-E{exon_n}":
                            assay_rows[ident(info)]["in_REF"] = aa
                            assay_rows[ident(info)]["in_ALT"] = bb
                        elif ev == f"E{exon_n}-E{exon_n+1}":
                            assay_rows[ident(info)]["out_REF"] = aa
                            assay_rows[ident(info)]["out_ALT"] = bb
                continue

            a = vec(ref_o, i, interval)
            b = vec(alt_o, j, interval)
            if field == "rna_seq":
                totals = np.zeros(2, dtype=float)
                length = 0
                ex_r = ex_a = None
                for n, (s, e) in enumerate(EX, 1):
                    ar, br = float(a[s - start : e - start].mean()), float(b[s - start : e - start].mean())
                    totals += np.asarray([ar, br]) * (e - s)
                    length += e - s
                    if n == exon_n:
                        ex_r, ex_a = ar, br
                r_mean, t_mean = float(totals[0] / length), float(totals[1] / length)
                assay_rows[ident(info)] = dict(
                    **base,
                    source=info["source"],
                    assay=info["assay"],
                    RNA_REF=r_mean,
                    RNA_ALT=t_mean,
                    exon_REF=ex_r,
                    exon_ALT=ex_a,
                )
            else:
                for span, l, h in [("local_500nt", max(0, z - 500), min(len(a), z + 501)), ("locus", 0, len(a))]:
                    k = l + int(np.argmax(np.abs(b[l:h] - a[l:h])))
                    ar, br = float(a[k]), float(b[k])
                    p1 = int(k + start + 1)
                    peak_rows.append(dict(
                        **base,
                        source=info["source"],
                        assay=info["assay"],
                        track=info["track"],
                        site=info["site"],
                        kind=field,
                        region=span,
                        position1=p1,
                        offset_nt=int(k - z),
                        REF=ar,
                        ALT=br,
                        delta_ALT_REF=br - ar,
                    ))
                    if span == "local_500nt":
                        if field == "splice_site_usage":
                            assay_rows[ident(info)]["usage_REF"] = ar
                            assay_rows[ident(info)]["usage_ALT"] = br
                            assay_rows[ident(info)]["usage_pos"] = p1
                        elif field == "splice_sites":
                            st_k = info["site"]
                            for rr in assay_rows.values():
                                rr[f"{st_k}_REF"] = ar
                                rr[f"{st_k}_ALT"] = br
                                rr[f"{st_k}_pos"] = p1

    for rr in assay_rows.values():
        for k in ("in_REF", "in_ALT", "out_REF", "out_ALT"):
            rr.setdefault(k, None)

    return {
        "variant_id": vid,
        "condition": term,
        "assay_rows": list(assay_rows.values()),
        "junc_rows": junc_rows,
        "peak_rows": peak_rows,
    }


def compute_features(x: pd.DataFrame, manifest_df: pd.DataFrame):
    """Exact replica of DYNC1H1_AG2_407_Analysepaket.zip/features.py."""
    y = x.copy()
    for k in ["RNA", "exon"]:
        y[k + "_pct"] = 100.0 * (y[k + "_ALT"] / y[k + "_REF"] - 1.0)
    for k in ["usage", "donor", "acceptor"]:
        y[k + "_pp"] = 100.0 * (y[k + "_ALT"] - y[k + "_REF"])
    for k in ["in", "out"]:
        y[k + "_diff"] = y[k + "_ALT"] - y[k + "_REF"]
    selected = y.loc[(y.source == "gtex") | y.condition.isin(["CL:0000100", "CL:0011020", "UBERON:0001134"])].copy()
    assert selected.groupby("variant_id").condition.nunique().eq(12).all()
    assert not selected.duplicated(["variant_id", "condition"]).any()
    a = selected[["variant_id", "RNA_pct", "exon_pct", "usage_pp", "donor_pp", "acceptor_pp"]].set_index("variant_id").abs().groupby(level=0)
    out = a.mean()[["RNA_pct", "exon_pct"]].rename(
        columns={"RNA_pct": "mean_abs_transcript_pct", "exon_pct": "mean_abs_exon_pct"}
    )
    out["max_abs_usage_pp"] = a.max()["usage_pp"]
    out["max_abs_site_pp"] = a.max()[["donor_pp", "acceptor_pp"]].max(axis=1)
    for n, z in [("ag_tx", "mean_abs_transcript_pct"), ("ag_ex", "mean_abs_exon_pct"), ("ag_usage", "max_abs_usage_pp")]:
        out[n] = np.log1p(out[z])
    q = y[(y.source == "encode") & (y.assay == "total RNA-seq")].copy()
    q["abs_usage_pp"] = q.usage_pp.abs()
    for label, conditions in [("cortical", ["UBERON:0001870", "CL:0011020"]), ("motor", ["CL:0000100", "UBERON:0001323"])]:
        b = q[q.condition.isin(conditions)].groupby("variant_id")
        assert b.size().eq(2).all() and len(b) == len(out)
        out[label + "_exon_pct"] = b.exon_pct.mean()
        out[label + "_usage_pp"] = b.abs_usage_pp.mean()
    out["ag_d_ex"] = np.arcsinh(out.cortical_exon_pct - out.motor_exon_pct)
    out["ag_d_usage"] = np.log1p(out.cortical_usage_pp) - np.log1p(out.motor_usage_pp)
    assert np.isfinite(out.to_numpy()).all()
    y["used_for_overview"] = y.index.isin(selected.index)
    m_cols = manifest_df[["variant_id", "hgvs_c", "hgvs_p", "pos", "ref", "alt", "mapped_exon"]].rename(
        columns={"mapped_exon": "nearest_exon"}
    )
    feat_df = m_cols.merge(out.reset_index(), on="variant_id", validate="1:1")
    return y, feat_df


def main():
    assert CLIENT == "2.1.0", f"Expected alphagenome==2.1.0, got {CLIENT}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    targets = pd.read_csv(TARGETS_CSV)
    assert len(targets) == 11, f"Expected 11 AG2 target variants, got {len(targets)}"
    targets["variant_id"] = [f"chr14:{int(r.pos)}:{r.ref}>{r.alt}" for r in targets.itertuples()]

    vmap = {r["variant_id"]: r for r in targets.to_dict(orient="records")}
    jobs = [(vid, term) for vid in vmap for term in COND]

    def cache_fp(vid: str, term: str) -> Path:
        return CACHE_DIR / (hashlib.sha256(f"v95|{vid}|{term}".encode()).hexdigest() + ".json")

    pending = [j for j in jobs if not cache_fp(*j).exists()]
    print(f"AG2 v{CLIENT} ALL_FOLDS 1Mb | {len(targets)} variants x 12 conditions = {len(jobs)} pairs | pending={len(pending)}", flush=True)

    stop = Event()
    if pending:
        key = auth()
        model = dc.create(key, model_version=dc.ModelVersion.ALL_FOLDS, timeout=60)
        del key
        avail = model.supported_conditions().set_index("condition")
        assert all(str(avail.loc[t, k]).lower() == "observed" for t in COND for k in OUTS)
        print("Preflight supported_conditions OK; starting workers=3...", flush=True)

        def worker(job):
            vid, term = job
            for att in range(5):
                if stop.is_set():
                    return False
                try:
                    t_req = time.monotonic()
                    rec = query_and_parse(model, vmap[vid], term)
                    fp = cache_fp(vid, term)
                    tmp = fp.with_suffix(".tmp")
                    tmp.write_text(json.dumps(rec, allow_nan=False, separators=(",", ":")), encoding="utf-8")
                    tmp.replace(fp)
                    return True
                except grpc.RpcError as exc:
                    code = exc.code().name
                    print(f"  RPC {code} (att {att+1}/5) on {vid} {term}: {exc.details()}", flush=True)
                    if code in ("UNAVAILABLE", "DEADLINE_EXCEEDED", "RESOURCE_EXHAUSTED") and att < 4:
                        time.sleep([8, 20, 45, 90][att])
                        continue
                    stop.set()
                    print(f"RPC FATAL {code} on {vid} {term}", flush=True)
                    return False
                except Exception as exc:
                    stop.set()
                    print(f"ERROR {type(exc).__name__}: {exc} on {vid} {term}", flush=True)
                    return False
            return False

        done_n = 0
        t0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=3) as pool:
            futs = [pool.submit(worker, j) for j in pending]
            for f in as_completed(futs):
                ok = f.result()
                if ok:
                    done_n += 1
                    if done_n <= 5 or done_n % 6 == 0 or done_n == len(pending):
                        print(f"  Completed {done_n}/{len(pending)} pairs ({time.monotonic()-t0:.1f}s)", flush=True)

    assay_all, junc_all, peak_all = [], [], []
    completed = 0
    for j in jobs:
        fp = cache_fp(*j)
        if fp.exists():
            rec = json.loads(fp.read_text(encoding="utf-8"))
            assay_all.extend(rec["assay_rows"])
            junc_all.extend(rec["junc_rows"])
            peak_all.extend(rec["peak_rows"])
            completed += 1

    assert completed == len(jobs), f"Incomplete AG2 run: {completed}/{len(jobs)}"
    df_assay = pd.DataFrame(assay_all)
    assert len(df_assay) == 17 * len(targets), f"Expected {17*len(targets)} assay rows, got {len(df_assay)}"

    pairs_df, feat_df = compute_features(df_assay, targets)
    pairs_df.to_csv(OUT_DIR / "paired_assays_restored_11.csv", index=False)
    feat_df.to_csv(OUT_DIR / "features_restored_11.csv", index=False)
    pd.DataFrame(junc_all).to_csv(OUT_DIR / "junctions_restored_11.csv", index=False)
    pd.DataFrame(peak_all).to_csv(OUT_DIR / "splice_peaks_restored_11.csv", index=False)

    # Print crisp per-variant summary + any non-canonical / large junction shifts!
    print("\n=== LIVE AlphaGenome 2 (2.1.0 ALL_FOLDS) SUMMARY FOR 11 RESTORED VARIANTS ===")
    print(feat_df[["hgvs_p", "nearest_exon", "mean_abs_transcript_pct", "mean_abs_exon_pct", "max_abs_usage_pp", "max_abs_site_pp", "ag_tx", "ag_ex", "ag_usage"]].to_string(index=False))

    jdf = pd.DataFrame(junc_all)
    if len(jdf):
        ab = jdf[(jdf["event"] == "other") & (jdf["ALT"].fillna(0) >= 0.05)]
        print(f"\nNon-canonical ('other') junctions with ALT >= 0.05: {len(ab)} rows")
        if len(ab):
            print(ab.groupby(["hgvs_p", "intron_start0", "intron_end0"]).agg(n_tracks=("ALT", "size"), max_ALT=("ALT", "max"), max_REF=("REF", "max")).to_string())

    summary = {
        "client_version": CLIENT,
        "model_version": "ALL_FOLDS",
        "width_bp": WIDTH,
        "n_variants": int(len(targets)),
        "n_conditions": len(COND),
        "n_pairs_completed": completed,
        "n_assay_rows": int(len(df_assay)),
        "completed_utc": utc(),
        "features": feat_df.to_dict(orient="records"),
    }
    (OUT_DIR / "run_summary_restored_11.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\nSAVED ALL OUTPUTS TO", OUT_DIR)


if __name__ == "__main__":
    main()
