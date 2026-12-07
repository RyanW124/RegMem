"""Mutation score: delete random facts from each saved final memory and see how many the suite catches.

  python mutation_score.py --out results/final --instances 0 1 2 [--budget 2000] [--facts 10]

A deletion is caught when a test that shares a content word with the fact passes on the full memory and
fails without it (other tests failing is judge noise). Facts are sampled from all of memory, whether or
not a test covers them, so a suite gets no credit for choosing easy ones.
Works on older RegMem runs too (their suite is read from the last cycle's trace). Needs the model.
Writes {out}/analysis/mutation_score_b{budget}.json.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
import random
from dataclasses import replace
from pathlib import Path

from regmem import Verifier
from regmem.proposer import key_words, normalize
from regmem.typedefs import DecisionCase, MemoryItem, MemoryState
from run_memconflict import load_llm


def final_state(out, name):
    lines = (out / "arms" / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines[1:]]
    memory = MemoryState(items=[MemoryItem(**x) for x in rows[-1]["memory"]])
    tests = rows[-1].get("gate")
    if tests is None:  # runs before this script logged the suite only in traces
        trace = next(r["trace"] for r in reversed(rows) if r.get("trace"))
        tests = json.loads((out / "traces" / name / Path(trace).name).read_text())[
            "final_suite"
        ]["tests"]
    return memory, [DecisionCase(**t) for t in tests]


def score(verifier, memory, tests, n_facts, seed):
    passed = {
        r.test_id
        for r in verifier.verify_each([(memory, t) for t in tests]).results
        if r.passed
    }
    tests = [t for t in tests if t.id in passed]
    texts = [normalize(x.content) for x in memory.items]
    unique = [
        x for x, text in zip(memory.items, texts) if texts.count(text) == 1
    ]  # a repeated fact is not lost
    picked = random.Random(seed).sample(unique, min(n_facts, len(unique)))
    rows = []
    for item in picked:
        mutant = replace(memory, items=[x for x in memory.items if x.id != item.id])
        related = [
            t
            for t in tests
            if key_words(f"{t.query} {t.expected_answer}") & key_words(item.content)
        ]
        failed = verifier.verify_each([(mutant, t) for t in related]).failed_test_ids
        rows.append({"fact": item.content, "caught_by": failed})
    return {
        "memory_items": len(memory.items),
        "unique_items": len(unique),
        "passing_tests": len(tests),
        "deleted": len(rows),
        "caught": sum(bool(r["caught_by"]) for r in rows),
        "facts": rows,
    }


def score_instances(args, instances, gpu):
    if gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu
        os.environ.setdefault("OMP_NUM_THREADS", "2")
        os.environ.setdefault("MKL_NUM_THREADS", "2")
    out = Path(args.out)
    states = {
        i: final_state(
            out, f"inst{i}_regmem" + (f"_b{args.budget}" if args.budget else "")
        )
        for i in instances
    }  # fail on a missing run before the slow model load
    verifier, results = Verifier(load_llm(args)), {}
    for instance, (memory, tests) in states.items():
        results[instance] = score(
            verifier, memory, tests, args.facts, args.seed + instance
        )
        print(
            f"inst{instance}: caught {results[instance]['caught']}/{results[instance]['deleted']} deleted facts with "
            f"{results[instance]['passing_tests']} passing tests",
            flush=True,
        )
    return results


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--out", required=True, help="run directory written by run_memconflict.py"
    )
    parser.add_argument("--instances", type=int, nargs="+", required=True)
    parser.add_argument("--budget", type=int, default=2000)
    parser.add_argument(
        "--facts", type=int, default=10, help="facts to delete per user"
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen3-8B",
        help="HF model id, or 'stub' for a local dry run",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if os.getenv("TMPDIR"):
        Path(os.environ["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    out = Path(args.out)
    devices = os.getenv("CUDA_VISIBLE_DEVICES") or os.getenv("SLURM_JOB_GPUS")
    gpus = devices.split(",") if devices else []
    gpus = gpus[: len(args.instances)]
    if len(gpus) <= 1:
        results = score_instances(args, args.instances, gpus[0] if gpus else None)
    else:
        groups = [args.instances[slot :: len(gpus)] for slot in range(len(gpus))]
        with ProcessPoolExecutor(
            max_workers=len(gpus), mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            reports = pool.map(score_instances, [args] * len(gpus), groups, gpus)
            results = {i: row for report in reports for i, row in report.items()}
        results = {i: results[i] for i in args.instances}
    path = out / "analysis" / f"mutation_score_b{args.budget}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    caught, deleted = (
        sum(r[key] for r in results.values()) for key in ("caught", "deleted")
    )
    path.write_text(
        json.dumps(
            {
                "args": vars(args),
                "caught": caught,
                "deleted": deleted,
                "instances": results,
            },
            ensure_ascii=False,
            indent=1,
        )
    )
    print(
        f"mutation score {caught}/{deleted} = {caught / max(deleted, 1):.3f}; wrote {path}"
    )


if __name__ == "__main__":
    main()
