#!/usr/bin/env python3
"""Multi-corpus dev sweep runner & strict Holm-Bonferroni promotion gate for Phase 4.

Enforces dev-only exploration across local BEIR fixtures (scifact, nfcorpus, fiqa),
computes 20,000-resample paired bootstrap + sign-flip permutation p-values, Holm-Bonferroni
adjusted p-values across corpora, pooled nDCG@10 & Recall@100 CIs, and prints an explicit
PASS/FAIL promotion gate verdict.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
from pathlib import Path
from typing import Any


DEFAULT_FIXTURES = ("scifact", "nfcorpus", "fiqa")


def paired_stats(
    base_scores: dict[str, float],
    cand_scores: dict[str, float],
    n_resamples: int = 20000,
    seed: int = 42,
) -> dict[str, float]:
    qids = sorted(set(base_scores) & set(cand_scores))
    n = len(qids)
    if n == 0:
        return {"n": 0, "delta": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "p_boot": 1.0, "p_perm": 1.0}
    diffs = [cand_scores[q] - base_scores[q] for q in qids]
    mean_d = sum(diffs) / n
    abs_mean = abs(mean_d)

    rng = random.Random(seed)
    boots = []
    boot_opp = 0
    perm_ext = 0
    for _ in range(n_resamples):
        # Bootstrap resample
        bs = 0.0
        for _ in range(n):
            bs += diffs[rng.randrange(n)]
        bs /= n
        boots.append(bs)
        if (mean_d >= 0.0 and bs <= 0.0) or (mean_d < 0.0 and bs >= 0.0):
            boot_opp += 1
        # Exact paired sign-flip permutation
        ps = 0.0
        for d in diffs:
            ps += d if (rng.getrandbits(1)) else -d
        if abs(ps / n) >= abs_mean - 1e-15:
            perm_ext += 1

    boots.sort()
    p_boot = min(1.0, 2.0 * (boot_opp + 1) / (n_resamples + 1))
    p_perm = min(1.0, (perm_ext + 1) / (n_resamples + 1))
    return {
        "n": n,
        "delta": mean_d,
        "ci_lo": boots[int(0.025 * n_resamples)],
        "ci_hi": boots[int(0.975 * n_resamples)],
        "p_boot": p_boot,
        "p_perm": p_perm,
    }


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    """Return Holm-Bonferroni adjusted p-values preserving monotone order."""
    ordered = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(ordered)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (key, p) in enumerate(ordered):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        adjusted[key] = running_max
    return adjusted


def run_manifest_on_fixture(
    runner: Path,
    manifest: Path,
    fixture_dir: Path,
    split: str,
    per_query_path: Path,
    variant: str | None = None,
) -> list[dict[str, Any]]:
    cmd = [
        str(runner),
        str(manifest),
        "--fixture",
        str(fixture_dir),
        "--split",
        split,
        "--per-query-out",
        str(per_query_path),
    ]
    if variant:
        cmd += ["--variant", variant]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        raise RuntimeError(f"runner failed ({proc.returncode}) on {fixture_dir.name}: {' '.join(cmd)}")
    return [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]


def load_per_query(path: Path) -> dict[str, dict[str, dict[str, float]]]:
    """Return by_variant[variant][metric][qid] = value."""
    out: dict[str, dict[str, dict[str, float]]] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        v = out.setdefault(row["variant"], {"ndcg_at_10": {}, "recall_at_100": {}})
        v["ndcg_at_10"][row["query_id"]] = float(row["ndcg_at_10"])
        v["recall_at_100"][row["query_id"]] = float(row["recall_at_100"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path, help="Exploration .exp manifest path")
    ap.add_argument(
        "--runner",
        type=Path,
        default=Path("build-release/benchmarks/simeon_embedding_experiment"),
        help="Path to simeon_embedding_experiment binary",
    )
    ap.add_argument("--fixtures-root", type=Path, default=Path("fixtures"))
    ap.add_argument("--fixtures", nargs="+", default=list(DEFAULT_FIXTURES))
    ap.add_argument("--split", default="dev", choices=("dev",))
    ap.add_argument("--variant", default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("benchmarks/results/phase4"))
    ap.add_argument("--baseline-variant", default=None)
    ap.add_argument("--resamples", type=int, default=20000)
    args = ap.parse_args()

    if not args.runner.exists():
        sys.stderr.write(f"error: runner not found at {args.runner}\n")
        return 2

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.manifest.stem
    all_results: list[dict[str, Any]] = []
    pq_by_fx: dict[str, dict[str, dict[str, dict[str, float]]]] = {}

    for fx in args.fixtures:
        fx_dir = args.fixtures_root / fx
        if not fx_dir.exists():
            sys.stderr.write(f"warning: skipping missing fixture {fx_dir}\n")
            continue
        pq_path = args.out_dir / f"{stem}.{fx}.{args.split}.per_query.jsonl"
        rows = run_manifest_on_fixture(
            args.runner, args.manifest, fx_dir, args.split, pq_path, args.variant
        )
        all_results.extend(rows)
        pq_by_fx[fx] = load_per_query(pq_path)

    out_jsonl = args.out_dir / f"{stem}.{args.split}.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for row in all_results:
            fh.write(json.dumps(row, sort_keys=True) + "\n")

    by_variant: dict[str, dict[str, dict[str, Any]]] = {}
    for row in all_results:
        fx = row["provenance"]["fixture_name"]
        by_variant.setdefault(row["variant"], {})[fx] = row

    print(
        f"{'Variant':<28} {'Dim':>4} {'Macro nDCG@10':>13} {'Macro R@100':>11} "
        f"{'Aniso':>7} {'EffDim%':>8} {'Qry(us)':>9} {'Art(KiB)':>9}"
    )
    print("-" * 102)
    for var_name, fx_map in by_variant.items():
        n = len(fx_map)
        dim = next(iter(fx_map.values()))["execution"]["effective_output_dim"]
        ndcg = sum(r["metrics"]["ndcg_at_10"] for r in fx_map.values()) / n
        r100 = sum(r["metrics"]["recall_at_100"] for r in fx_map.values()) / n
        aniso = sum(r.get("isotropy", {}).get("anisotropy_ratio", math.nan) for r in fx_map.values()) / n
        eff = sum(r.get("isotropy", {}).get("variance_effective_fraction", math.nan) for r in fx_map.values()) / n
        qus = sum(r["timing_us"]["query_score_mean"] for r in fx_map.values()) / n
        art_kib = sum(r["resources"]["artifact_bytes"] for r in fx_map.values()) / (n * 1024.0)
        print(
            f"{var_name:<28} {dim:>4} {ndcg:>13.4f} {r100:>11.4f} "
            f"{aniso:>7.3f} {100.0 * eff:>7.1f}% {qus:>9.1f} {art_kib:>9.1f}"
        )

        # Matched-dimension baseline comparison with Holm-Bonferroni & R@100 checks.
        base_map = by_variant.get(args.baseline_variant, {}) if args.baseline_variant else {}
        base_dim = (
            next(iter(base_map.values()))["execution"]["effective_output_dim"]
            if base_map
            else None
        )
        matched = (
            args.baseline_variant is not None
            and args.baseline_variant != var_name
            and base_dim == dim
        )

        per_fx_ndcg: dict[str, dict[str, float]] = {}
        per_fx_r100: dict[str, dict[str, float]] = {}
        pooled_b_n, pooled_c_n = {}, {}
        pooled_b_r, pooled_c_r = {}, {}

        if matched:
            for fx in args.fixtures:
                if fx not in fx_map or fx not in base_map:
                    continue
                bn = pq_by_fx[fx].get(args.baseline_variant, {}).get("ndcg_at_10", {})
                cn = pq_by_fx[fx].get(var_name, {}).get("ndcg_at_10", {})
                br = pq_by_fx[fx].get(args.baseline_variant, {}).get("recall_at_100", {})
                cr = pq_by_fx[fx].get(var_name, {}).get("recall_at_100", {})
                per_fx_ndcg[fx] = paired_stats(bn, cn, args.resamples)
                per_fx_r100[fx] = paired_stats(br, cr, args.resamples)
                for q, v in bn.items():
                    pooled_b_n[f"{fx}:{q}"] = v
                for q, v in cn.items():
                    pooled_c_n[f"{fx}:{q}"] = v
                for q, v in br.items():
                    pooled_b_r[f"{fx}:{q}"] = v
                for q, v in cr.items():
                    pooled_c_r[f"{fx}:{q}"] = v

            p_adj_map = holm_bonferroni(
                {fx: max(st["p_boot"], st["p_perm"]) for fx, st in per_fx_ndcg.items()}
            )
            pooled_n = paired_stats(pooled_b_n, pooled_c_n, args.resamples)
            pooled_r = paired_stats(pooled_b_r, pooled_c_r, args.resamples)
            base_macro_ndcg = sum(r["metrics"]["ndcg_at_10"] for r in base_map.values()) / len(base_map)
            macro_delta = ndcg - base_macro_ndcg

            for fx in args.fixtures:
                if fx not in fx_map:
                    continue
                r = fx_map[fx]
                sn = per_fx_ndcg[fx]
                sr = per_fx_r100[fx]
                padj = p_adj_map[fx]
                print(
                    f"  └─ {fx:<10} nDCG={r['metrics']['ndcg_at_10']:.4f} "
                    f"(Δ={sn['delta']:+.4f} CI[{sn['ci_lo']:+.4f},{sn['ci_hi']:+.4f}] "
                    f"p={max(sn['p_boot'], sn['p_perm']):.4f} p_adj={padj:.4f}) | "
                    f"R@100={r['metrics']['recall_at_100']:.4f} (Δ={sr['delta']:+.4f})"
                )

            sig_wins = sum(
                1 for fx, st in per_fx_ndcg.items() if st["delta"] > 0.0 and p_adj_map[fx] < 0.05
            )
            sig_losses = sum(
                1 for fx, st in per_fx_ndcg.items() if st["delta"] < 0.0 and p_adj_map[fx] < 0.05
            )
            min_ndcg_delta = min(st["delta"] for st in per_fx_ndcg.values())
            min_r100_delta = min(st["delta"] for st in per_fx_r100.values())
            gate_pass = (
                sig_wins >= 2
                and sig_losses == 0
                and min_ndcg_delta >= -0.002
                and max(pooled_n["p_boot"], pooled_n["p_perm"]) < 0.001
                and macro_delta >= 0.015
                and pooled_r["delta"] >= 0.0
                and min_r100_delta >= -0.010
            )
            verdict = "GATE: PASS" if gate_pass else "GATE: FAIL"
            print(
                f"  └─ POOLED     ΔnDCG={pooled_n['delta']:+.4f} "
                f"CI[{pooled_n['ci_lo']:+.4f},{pooled_n['ci_hi']:+.4f}] "
                f"p={max(pooled_n['p_boot'], pooled_n['p_perm']):.5f} | "
                f"MacroΔ={macro_delta:+.4f} | ΔR@100={pooled_r['delta']:+.4f} | "
                f"sig_wins={sig_wins}/3 | {verdict}"
            )
        else:
            for fx in args.fixtures:
                if fx not in fx_map:
                    continue
                r = fx_map[fx]
                iso = r.get("isotropy", {})
                note = f"  [dim mismatch: {dim} vs {base_dim}]" if (base_dim and base_dim != dim) else ""
                print(
                    f"  └─ {fx:<10} nDCG={r['metrics']['ndcg_at_10']:.4f} "
                    f"R@100={r['metrics']['recall_at_100']:.4f} "
                    f"aniso={iso.get('anisotropy_ratio', math.nan):.3f} "
                    f"qry={r['timing_us']['query_score_mean']:.1f}us{note}"
                )

    print(f"\nSaved JSONL: {out_jsonl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
