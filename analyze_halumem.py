"""Assemble RegMem's per-user HaluMem outputs and summarize run diagnostics.

The resulting *_eval_results.jsonl file is an input to HaluMem's official
LLM-based evaluator. This script does not substitute its own QA accuracy score.
"""
import argparse
import json
import re
import shutil
from collections import Counter
from pathlib import Path


def arm_name(arm, budget):
    return f"{arm}_b{budget}" if budget else arm


def selected_instances(directory, name, requested):
    if requested is not None:
        return sorted(set(requested))
    pattern = re.compile(rf"inst(\d+)_{re.escape(name)}\.json")
    return sorted(int(match.group(1)) for path in directory.glob(f"inst*_{name}.json")
                  if (match := pattern.fullmatch(path.name)))


def assemble(out, arm, budget, requested=None, expected_users=None, official_eval_dir=None, version="default"):
    name = arm_name(arm, budget)
    official_dir = out / "official"
    instances = selected_instances(official_dir, name, requested)
    if not instances:
        raise ValueError(f"No completed users for {name} in {official_dir}")
    if expected_users is not None and len(instances) != expected_users:
        raise ValueError(f"Expected {expected_users} users for {name}, found {len(instances)}")
    users, statuses, sessions, questions, updates, empty_updates = [], Counter(), 0, 0, 0, 0
    final_tokens, final_gate_sizes, final_probe_rates = [], [], []
    uuids = set()
    for index in instances:
        user_path = official_dir / f"inst{index}_{name}.json"
        log_path = out / "arms" / f"inst{index}_{name}.jsonl"
        user = json.loads(user_path.read_text(encoding="utf-8"))
        lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line]
        if not lines or lines[0].get("config", {}).get("protocol_version") != 2:
            raise ValueError(f"{log_path} uses the earlier HaluMem protocol; rerun with the revised runner")
        config = lines[0]["config"]
        if config.get("arm") != arm or config.get("budget") != budget or config.get("uuid") != user["uuid"]:
            raise ValueError(f"{log_path} does not match the selected arm, budget, or user")
        rows = lines[1:]
        if len(rows) != len(user["sessions"]):
            raise ValueError(f"Incomplete run for instance {index}: {len(rows)} rows, "
                             f"{len(user['sessions'])} sessions")
        if user["uuid"] in uuids:
            raise ValueError(f"Duplicate HaluMem uuid: {user['uuid']}")
        uuids.add(user["uuid"])
        users.append(user)
        statuses.update(row["status"] for row in rows)
        sessions += len(rows)
        questions += sum(len(s.get("questions", [])) for s in user["sessions"])
        updates += sum(1 for s in user["sessions"] for p in s.get("memory_points", [])
                       if str(p.get("is_update", "")).lower() == "true" and p.get("original_memories"))
        empty_updates += sum(1 for s in user["sessions"] for p in s.get("memory_points", [])
                             if str(p.get("is_update", "")).lower() == "true" and
                             p.get("original_memories") and not p.get("memories_from_system"))
        if rows:
            final_tokens.append(rows[-1]["memory_tokens"])
            final_gate_sizes.append(rows[-1]["gate_size"])
            if "probe_pass_rate" in rows[-1]:
                final_probe_rates.append(rows[-1]["probe_pass_rate"])
    merged = official_dir / f"{name}_eval_results.jsonl"
    merged.write_text("".join(json.dumps(user, ensure_ascii=False) + "\n" for user in users), encoding="utf-8")
    summary = {"arm": arm, "budget": budget, "instances": instances, "users": len(users),
               "sessions": sessions, "statuses": dict(statuses), "questions": questions,
               "reference_updates": updates, "empty_update_contexts": empty_updates,
               "mean_final_memory_tokens": sum(final_tokens) / len(final_tokens) if final_tokens else None,
               "mean_final_gate_size": sum(final_gate_sizes) / len(final_gate_sizes) if final_gate_sizes else None,
               "mean_final_probe_pass_rate": (sum(final_probe_rates) / len(final_probe_rates)
                                              if final_probe_rates else None),
               "official_input": str(merged.resolve()),
               "note": "Run HaluMem's official evaluator for extraction, update, and QA scores."}
    if official_eval_dir is not None:
        eval_dir = Path(official_eval_dir)
        if not (eval_dir / "evaluation.py").is_file():
            raise ValueError(f"{eval_dir} does not contain evaluation.py")
        target = eval_dir / "results" / f"{name}-{version}" / f"{name}_eval_results.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(merged, target)
        summary["official_evaluator_input"] = str(target.resolve())
    summary_path = out / "summary" / f"{name}.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/halumem")
    parser.add_argument("--arm", nargs="+", required=True,
                        choices=["extract", "extract-exc", "summarize", "regmem", "trustmem"])
    parser.add_argument("--budget", nargs="+", type=int, default=[2000])
    parser.add_argument("--instances", nargs="+", type=int, help="required instance IDs; default: all found")
    parser.add_argument("--expected-users", type=int, help="fail if this many complete users are not found")
    parser.add_argument("--official-eval-dir", help="path to the official HaluMem eval/ directory")
    parser.add_argument("--version", default="default", help="official evaluator output version")
    args = parser.parse_args(argv)
    if any(value < 0 for value in args.budget) or (args.instances and any(i < 0 for i in args.instances)):
        parser.error("budgets and instance IDs must be nonnegative")
    for budget in args.budget:
        for arm in args.arm:
            print(json.dumps(assemble(Path(args.out), arm, budget, args.instances, args.expected_users,
                                      args.official_eval_dir, args.version), indent=2))


if __name__ == "__main__":
    main()
