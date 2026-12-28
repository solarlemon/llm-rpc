#!/usr/bin/env python3
"""Benchmark the baseline and packed Qwen Prefill paths in one process."""

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = Path("/mnt/windowsD/szq/HuggingFaceWeights/Qwen3-0.6B/model.safetensors")
TIMINGS = ("prefill_ms", "matmul_ms", "packing_ms", "q_proj_ms", "gate_proj_ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--lengths", nargs="+", type=int, default=[1, 7, 8, 9, 16, 64])
    parser.add_argument("--chunk", type=int, default=8)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--gen", type=int, default=8)
    parser.add_argument("--cpu", type=int, help="Pin the single-threaded benchmark to this logical CPU")
    parser.add_argument("--out", type=Path, required=True, help="Directory for samples.jsonl and summary.json")
    args = parser.parse_args()
    model = (args.model / "model.safetensors" if args.model.is_dir() else args.model).resolve()
    executable = ROOT / "bin/llm_rpc_prefill_matmul_bench"
    if not model.is_file():
        parser.error(f"checkpoint not found: {model}")
    if not executable.is_file():
        parser.error("build target llm_rpc_prefill_matmul_bench first")
    if min(args.chunk, args.reps, args.gen, *args.lengths) <= 0:
        parser.error("chunk, reps, gen and lengths must be positive")
    if len(set(args.lengths)) != len(args.lengths):
        parser.error("prompt lengths must be unique")
    if args.cpu is not None:
        if args.cpu not in os.sched_getaffinity(0):
            parser.error("requested CPU is outside the allowed affinity")
        # 子进程继承 CPU 亲和性，两条路径在同一个逻辑核上测量。
        os.sched_setaffinity(0, {args.cpu})

    args.out.mkdir(parents=True, exist_ok=True)
    summary_path = args.out / "summary.json"
    summary_path.unlink(missing_ok=True)
    command = [str(executable), str(model), *map(str, [args.chunk, args.reps, args.gen, *args.lengths])]
    records = []
    # C++ 程序每轮输出一条成对样本，逐条保存便于实验中断后查看已完成的数据。
    with (args.out / "samples.jsonl").open("w", encoding="utf-8") as samples:
        with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as process:
            for line in process.stdout:
                row = json.loads(line)
                records.append(row)
                samples.write(line)
                samples.flush()
                print(f"{row['tokens']} tokens, rep {row['rep'] + 1}/{args.reps}", file=sys.stderr)
            if process.wait():
                raise SystemExit("benchmark or validation failed; see samples.jsonl for any completed runs")

    cases = []
    for length in args.lengths:
        rows = [r for r in records if r["tokens"] == length]
        if len(rows) != args.reps or "output_ids" not in rows[0]:
            raise SystemExit(f"incomplete results for {length} tokens")
        case = {"tokens": length, "samples_per_path": len(rows)}
        for path in ("baseline", "packed"):
            case[path] = {key: statistics.median(row[path][key] for row in rows) for key in TIMINGS}
        case.update(
            max_logits_abs_error=max(row["max_logits_abs_error"] for row in rows),
            max_kv_abs_error=rows[0]["max_kv_abs_error"],
            max_decode_logits_abs_error=rows[0]["max_decode_logits_abs_error"],
            decode_calls=rows[0]["decode_calls"],
            finish_reason=rows[0]["finish_reason"],
            output_ids=rows[0]["output_ids"],
        )
        cases.append(case)

    if not any(case["decode_calls"] > 0 for case in cases) and args.gen > 1:
        print("All prompts stopped before an incremental Decode step.", file=sys.stderr)

    summary = {
        "model": str(model), "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "chunk": args.chunk, "gen_limit": args.gen, "cases": cases,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("medians in ms (baseline → packed; packing is included)")
    print("tokens | all matmuls | Q projection | gate projection | packing | full Prefill")
    for case in cases:
        baseline, packed = case["baseline"], case["packed"]
        pair = [f"{baseline[k]:.2f} → {packed[k]:.2f}" for k in
                ("matmul_ms", "q_proj_ms", "gate_proj_ms", "prefill_ms")]
        print(f"{case['tokens']:>6} | {pair[0]} | {pair[1]} | {pair[2]} | "
              f"{packed['packing_ms']:.2f} | {pair[3]}")


if __name__ == "__main__":
    main()
