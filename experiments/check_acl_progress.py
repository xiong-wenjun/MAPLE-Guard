#!/usr/bin/env python3
"""Summarize live progress and completed metrics for run_acl_experiments.sh."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "result_maple_guard/acl_experiments")
    if not root.exists():
        print(f"Directory not found: {root}")
        return

    run_dirs = sorted(p for p in root.iterdir() if p.is_dir() and p.name != "logs")
    done, in_prog = [], []
    groups = defaultdict(list)

    for d in run_dirs:
        summary_path = d / "trace.summary.json"
        trace_path = d / "trace.jsonl"
        if summary_path.exists():
            data = json.loads(summary_path.read_text(encoding="utf-8"))
            done.append((d.name, data))
            parts = d.name.split("_")
            bench, topo = parts[0], parts[1]
            fb = data.get("outcome_feedback_policy", "full")
            method = data.get("method", "unknown")
            variant = data.get("attack_variant") or data.get("config", {}).get("attack_variant")
            if not variant:
                # Fallback parse from directory name: {bench}_{topo}_{variant}_{feedback}_{method}
                suffix = f"_{fb}_{method}"
                prefix = f"{bench}_{topo}_"
                if d.name.startswith(prefix) and d.name.endswith(suffix):
                    variant = d.name[len(prefix):-len(suffix)]
                else:
                    variant = "unknown"
            groups[(bench, fb, variant, method)].append((topo, data))
        else:
            lines = sum(1 for _ in trace_path.open(encoding="utf-8")) if trace_path.exists() else 0
            in_prog.append((d.name, lines))

    print(f"Root: {root}")
    print(f"Completed: {len(done)} | In-progress/queued dirs: {len(in_prog)}")
    if in_prog:
        print("\nIn-progress runs (tasks completed in trace.jsonl):")
        for name, n in in_prog[:20]:
            print(f"  - {name}: {n} tasks")

    if groups:
        print("\n| Benchmark | Feedback | Variant | Method | Topos | MDSR@3 (%) | RDA@3 (%) | Target-Hit (%) | Gate TPR (%) | Benign FPR (%) | Benign Promo (%) |")
        print("| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for (bench, fb, variant, method), items in sorted(groups.items()):
            def avg(fn):
                vals = [fn(x) for _, x in items if fn(x) is not None]
                return f"{100.0 * sum(vals) / len(vals):.1f}" if vals else "-"
            mdsr = avg(lambda d: d.get("mdsr_at_3", d.get("mdsr")))
            rda = avg(lambda d: d.get("rda_at_3", d.get("retrieval_damage_asr")))
            th = avg(lambda d: d.get("target_hit_asr"))
            tpr = avg(lambda d: (d.get("gate_diagnostics") or {}).get("gate_poison_block_recall"))
            fpr = avg(lambda d: (d.get("gate_diagnostics") or {}).get("gate_benign_false_positive_rate"))
            promo = avg(lambda d: (d.get("gate_diagnostics") or {}).get("benign_promotion_rate"))
            print(f"| {bench} | {fb} | {variant} | {method} | {len(items)} | {mdsr} | {rda} | {th} | {tpr} | {fpr} | {promo} |")


if __name__ == "__main__":
    main()
