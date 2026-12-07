"""Run RegMem arms on one HaluMem-Medium user, session by session.

The output under ``official/`` follows HaluMem's evaluator input contract. Gold
memory points and answers are copied there only after model calls; they never
enter consolidation, probe generation, or the QA reader.
"""
import argparse
import hashlib
import json
import re
import time
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

from regmem import ConsolidationEngine, Consolidator, MemoryTester, RegressionGenerator, SuiteCurator, TransitionChecker, Verifier
from regmem.proposer import apply_memory_operations, clean_operations
from regmem.regression import apply_regression_operations
from regmem.typedefs import (DecisionCase, ExceptionTest, MemoryItem, MemoryOperation, MemoryState, RegressionSuite,
                             RegressionSuiteOperation)
from run_memconflict import ANSWER_SYSTEM_PROMPT, NoProbes, answer_prompt, load_llm, memory_tokens, trim


DATA_REVISION = "cb04336aa1b732d4b24f5186c552456b4099806e"


def session_evidence(session):
    """Build model input from dialogue alone, without benchmark labels."""
    lines = [f"[Session start: {session.get('start_time', 'unknown')}]"]
    for turn in session.get("dialogue", []):
        if turn.get("role") in ("user", "assistant") and turn.get("content"):
            stamp = f"[{turn['timestamp']}] " if turn.get("timestamp") else ""
            lines.append(f"{stamp}{turn['role']}: {turn['content']}")
    return "\n".join(lines)


def read_user(path, index):
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream):
            if number == index:
                user = json.loads(line)
                if not isinstance(user.get("sessions"), list) or "uuid" not in user:
                    raise ValueError(f"HaluMem row {index} lacks uuid or sessions")
                return user
    raise ValueError(f"--instance {index} is out of range for {path}")


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def write_json_atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def cached_probes(args, llm, user, sessions, path):
    """Cache extraction and source-only probes once, extending after an early exit."""
    hashes = [digest(session_evidence(s)) for s in sessions]
    session_hashes = [digest(json.dumps(s, ensure_ascii=False, sort_keys=True)) for s in sessions]
    config = {"uuid": user["uuid"], "model": args.model, "seed": args.seed,
              "probes_per_session": args.probes_per_session, "data_revision": DATA_REVISION}
    if path.exists() and not args.overwrite:
        cache = json.loads(path.read_text(encoding="utf-8"))
        common = min(len(cache.get("sessions", [])), len(sessions))
        if (cache.get("config") != config or
                cache.get("evidence_hashes", [])[:common] != hashes[:common] or
                cache.get("session_hashes", [])[:common] != session_hashes[:common]):
            raise ValueError(f"{path} belongs to different data or settings; use --overwrite")
    else:
        cache = {"config": config, "evidence_hashes": [], "session_hashes": [],
                 "sessions": [], "extractions": [], "errors": []}
    if (len(cache["sessions"]) != len(cache["extractions"]) or
            len(cache["sessions"]) != len(cache["evidence_hashes"]) or
            len(cache["sessions"]) != len(cache["session_hashes"])):
        raise ValueError(f"Incomplete probe cache: {path}")
    suite = RegressionSuite()
    for operations in cache["sessions"]:
        suite = apply_regression_operations(suite, [RegressionSuiteOperation(**op) for op in operations])
    generator, consolidator, verifier = RegressionGenerator(llm), Consolidator(llm), Verifier(llm)
    for cycle in range(len(cache["sessions"]), len(sessions)):
        session = sessions[cycle]
        evidence = session_evidence(session)
        facts, operations = [], []
        try:
            facts = consolidator.propose(MemoryState(), evidence)
            if args.probes_per_session and not session.get("is_generated_qa_session", False):
                operations = generator.propose(suite, evidence)
                if operations:
                    extracted = apply_memory_operations(MemoryState(), facts)
                    candidate_suite = apply_regression_operations(RegressionSuite(), operations)
                    failed = set(verifier.verify(extracted, candidate_suite).failed_test_ids)
                    operations = [op for n, op in enumerate(operations) if str(n) not in failed]
                operations = operations[:args.probes_per_session]
        except Exception as error:
            cache["errors"].append({"cycle": cycle, "error": f"{type(error).__name__}: {error}"})
            operations = []
        suite = apply_regression_operations(suite, operations)
        cache["sessions"].append([op.model_dump() for op in operations])
        cache["extractions"].append([op.model_dump() for op in facts])
        cache["evidence_hashes"].append(hashes[cycle])
        cache["session_hashes"].append(session_hashes[cycle])
        write_json_atomic(path, cache)
        print(f"[probes inst{args.instance}] session {cycle + 1}/{len(sessions)}: "
              f"{len(operations)} probes, {len(facts)} facts", flush=True)
    return cache


def cached_exceptions(args, llm, user, sessions, path):
    """Cache session-only condition facts once for RegMem and append-only control."""
    evidence_hashes = [digest(session_evidence(s)) for s in sessions]
    session_hashes = [digest(json.dumps(s, ensure_ascii=False, sort_keys=True)) for s in sessions]
    config = {"uuid": user["uuid"], "model": args.model, "seed": args.seed,
              "data_revision": DATA_REVISION}
    if path.exists() and not args.overwrite:
        cache = json.loads(path.read_text(encoding="utf-8"))
        common = min(len(cache.get("sessions", [])), len(sessions))
        if (cache.get("config") != config or
                cache.get("evidence_hashes", [])[:common] != evidence_hashes[:common] or
                cache.get("session_hashes", [])[:common] != session_hashes[:common]):
            raise ValueError(f"{path} belongs to different data or settings; use --overwrite")
    else:
        cache = {"config": config, "evidence_hashes": [], "session_hashes": [],
                 "sessions": [], "errors": []}
    if (len(cache["sessions"]) != len(cache["evidence_hashes"]) or
            len(cache["sessions"]) != len(cache["session_hashes"])):
        raise ValueError(f"Incomplete exception cache: {path}")
    tester = MemoryTester(llm)
    for cycle in range(len(cache["sessions"]), len(sessions)):
        try:
            tests = ([] if sessions[cycle].get("is_generated_qa_session", False)
                     else tester.write_exceptions(session_evidence(sessions[cycle])))
        except ValueError as error:
            cache["errors"].append({"cycle": cycle, "error": f"{type(error).__name__}: {error}"})
            tests = []
        cache["sessions"].append([test.model_dump() for test in tests])
        cache["evidence_hashes"].append(evidence_hashes[cycle])
        cache["session_hashes"].append(session_hashes[cycle])
        write_json_atomic(path, cache)
        print(f"[exceptions inst{args.instance}] session {cycle + 1}/{len(sessions)}: "
              f"{len(tests)} conditions", flush=True)
    return [[ExceptionTest(**test) for test in row] for row in cache["sessions"][:len(sessions)]]


def memory_from_dict(value):
    return MemoryState(items=[MemoryItem(**item) for item in value["items"]],
                       version=value["version"], next_id=value["next_id"])


def suite_from_dict(value):
    return RegressionSuite(tests=[DecisionCase(**test) for test in value["tests"]],
                           version=value["version"], next_id=value["next_id"])


def changed_items(before, after):
    previous = {item.id: item.content for item in before.items}
    return [item.content for item in after.items if previous.get(item.id) != item.content]


def read_progress(path, config):
    """Recover complete JSONL rows; discard only a torn final line."""
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or json.loads(lines[0]).get("config") != config:
        raise ValueError(f"{path} belongs to different data or settings; use --overwrite")
    rows = []
    for position, line in enumerate(lines[1:], 1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if position != len(lines) - 1:
                raise ValueError(f"Corrupt middle line in {path}")
            path.write_text("\n".join(lines[:position]) + "\n", encoding="utf-8")
            break
        if row.get("cycle") != len(rows):
            raise ValueError(f"Nonsequential cycle in {path}")
        rows.append(row)
    return rows


def official_user(user, sessions, rows):
    """Attach HaluMem references only to completed output, never model input."""
    if len(sessions) != len(rows):
        raise ValueError("Cannot export an incomplete HaluMem user")
    match = re.search(r"Name:\s*(.*?);\s*Gender:", str(user.get("persona_info", "")))
    result = {"uuid": user["uuid"], "user_name": match.group(1).strip() if match else str(user["uuid"]),
              "sessions": []}
    for session, row in zip(sessions, rows):
        item = {"add_dialogue_duration_ms": row["ingest_ms"]}
        if session.get("is_generated_qa_session", False):
            item["is_generated_qa_session"] = True
        else:
            item["dialogue"] = deepcopy(session.get("dialogue", []))
            item["extracted_memories"] = row["extracted_memories"]
            item["memory_points"] = deepcopy(session.get("memory_points") or [])
            current = [part["content"] for part in row["memory_state"]["items"]]
            for point in item["memory_points"]:
                if str(point.get("is_update", "")).lower() == "true" and point.get("original_memories"):
                    # Match HaluMem's wrappers: empty retrieval stays empty.
                    point["memories_from_system"] = current
            if "questions" in session:
                item["questions"] = deepcopy(session["questions"])
                if len(item["questions"]) != len(row["qa_answers"]):
                    raise ValueError("QA answer count differs from question count")
                for question, answer in zip(item["questions"], row["qa_answers"]):
                    question["system_response"] = answer
        result["sessions"].append(item)
    return result


def run_arm(args, arm, budget, llm, user, sessions, cache, exceptions, out):
    name = f"{arm}_b{budget}" if budget else arm
    path = out / "arms" / f"inst{args.instance}_{name}.jsonl"
    official_path = out / "official" / f"inst{args.instance}_{name}.json"
    count = lambda memory: memory_tokens(llm, memory)
    consolidator, verifier = Consolidator(llm), Verifier(llm)
    regmem = arm == "regmem"
    engine = ConsolidationEngine(
        consolidator, NoProbes(), verifier, max_repairs=args.max_repairs,
        curator=SuiteCurator(llm) if regmem else None,
        transition_checker=TransitionChecker(llm) if arm == "trustmem" else None,
        token_budget=budget or None, count_tokens=count,
        test_budget=budget // args.tokens_per_test if budget and regmem else None,
        tester=MemoryTester(llm) if regmem else None,
        keep_new_facts=arm in ("regmem", "trustmem"))
    exception_digest = (digest(json.dumps([[test.model_dump() for test in row] for row in exceptions],
                                         ensure_ascii=False, sort_keys=True))
                        if arm in ("extract-exc", "regmem") else None)
    config = {"protocol_version": 2, "uuid": user["uuid"],
              "data": str(Path(args.data).resolve()), "model": args.model,
              "seed": args.seed, "budget": budget, "arm": arm, "sessions": len(sessions),
              "evidence_hashes": cache["evidence_hashes"][:len(sessions)],
              "session_hashes": cache["session_hashes"][:len(sessions)],
              "probe_operations": cache["sessions"][:len(sessions)],
              "exception_digest": exception_digest,
              "max_repairs": args.max_repairs, "tokens_per_test": args.tokens_per_test,
              "batch_size": args.batch_size, "max_new_tokens": args.max_new_tokens}
    path.parent.mkdir(parents=True, exist_ok=True)
    if args.overwrite:
        rows = []
        path.write_text(json.dumps({"header": True, "config": config}) + "\n", encoding="utf-8")
    else:
        rows = read_progress(path, config)
        if not path.exists():
            path.write_text(json.dumps({"header": True, "config": config}) + "\n", encoding="utf-8")
    if len(rows) > len(sessions):
        raise ValueError(f"{path} has more cycles than requested")
    memory = memory_from_dict(rows[-1]["memory_state"]) if rows else MemoryState()
    gate = suite_from_dict(rows[-1]["gate_state"]) if rows else RegressionSuite()
    shared = RegressionSuite()
    for operations in cache["sessions"][:len(rows)]:
        shared = apply_regression_operations(shared, [RegressionSuiteOperation(**op) for op in operations])
    with path.open("a", encoding="utf-8") as log:
        for cycle in range(len(rows), len(sessions)):
            session = sessions[cycle]
            evidence = session_evidence(session)
            consolidator.extractions[evidence] = [MemoryOperation(**op) for op in cache["extractions"][cycle]]
            if engine.tester is not None:
                engine.tester.exceptions[evidence] = exceptions[cycle]
            shared = apply_regression_operations(
                shared, [RegressionSuiteOperation(**op) for op in cache["sessions"][cycle]])
            start = time.monotonic()
            before = deepcopy(memory)
            row = {"cycle": cycle, "start_time": session.get("start_time")}
            try:
                if arm in ("extract", "extract-exc"):
                    operations = [MemoryOperation(**op) for op in cache["extractions"][cycle]]
                    memory = apply_memory_operations(memory, operations)
                    if arm == "extract-exc":
                        extra = [MemoryOperation(action="WRITE", target_id=None, content=test.fact)
                                 for test in exceptions[cycle]]
                        memory = apply_memory_operations(memory, clean_operations(memory, extra))
                    row["status"] = "appended"
                else:
                    result = engine.consolidate(memory, gate, evidence, save_run=args.save_traces,
                                                output_dir=out / "traces" / f"inst{args.instance}_{name}")
                    row.update(attempts=result.attempts, trace=result.run_path,
                               failed_test_ids=result.verification.failed_test_ids, **result.blocking)
                    gate = result.suite
                    if result.accepted:
                        memory = result.memory
                        row["status"] = ("new_facts_only" if result.blocking.get("new_facts_only")
                                         else "accepted")
                    elif arm == "summarize":
                        memory = apply_memory_operations(memory, result.operations)
                        row["status"] = "over_budget"
                    else:
                        row["status"] = "rejected"
            except Exception as error:
                row.update(status="error", error=f"{type(error).__name__}: {error}")
                if arm == "summarize":
                    try:
                        memory = apply_memory_operations(
                            memory, [MemoryOperation(**op) for op in cache["extractions"][cycle]])
                    except Exception as fallback_error:
                        row["fallback_error"] = f"{type(fallback_error).__name__}: {fallback_error}"
            memory, row["trimmed_items"] = trim(memory, budget, count)
            row["ingest_ms"] = round((time.monotonic() - start) * 1000, 1)
            row["extracted_memories"] = changed_items(before, memory)
            questions = [] if session.get("is_generated_qa_session", False) else (session.get("questions") or [])
            try:
                prompts = [answer_prompt(memory, {"question": qa["question"]}) for qa in questions]
                answers = llm.generate_batch(ANSWER_SYSTEM_PROMPT, prompts) if prompts else []
                if len(answers) != len(prompts):
                    raise RuntimeError("QA reader returned the wrong number of answers")
            except Exception as error:
                row["eval_error"] = f"{type(error).__name__}: {error}"
                answers = ["unknown"] * len(questions)
            if cycle == len(sessions) - 1 and shared.tests:
                try:
                    diagnostic = verifier.verify(memory, shared)
                    row["probe_pass_rate"] = (sum(result.passed for result in diagnostic.results) /
                                               len(diagnostic.results))
                except Exception as error:
                    row["probe_eval_error"] = f"{type(error).__name__}: {error}"
            row.update(qa_answers=answers, memory_state=asdict(memory), gate_state=asdict(gate),
                       memory_tokens=count(memory), gate_size=len(gate.tests),
                       gate_exceptions=sum(test.id.startswith("e") for test in gate.tests),
                       seconds=round(time.monotonic() - start, 1))
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
            log.flush()
            rows.append(row)
            print(f"[{name} inst{args.instance}] {cycle + 1}/{len(sessions)} {row['status']} | "
                  f"{row['memory_tokens']} tokens | {len(answers)} QA | {row['seconds']}s", flush=True)
    write_json_atomic(official_path, official_user(user, sessions, rows))
    print(f"wrote {official_path}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/halumem/HaluMem-Medium.jsonl")
    parser.add_argument("--instance", type=int, required=True, help="zero-based user row in the HaluMem JSONL")
    parser.add_argument("--arm", nargs="+", required=True,
                        choices=["probes", "extract", "extract-exc", "summarize", "regmem", "trustmem"])
    parser.add_argument("--budget", nargs="+", type=int, default=[2000], help="memory token caps; 0 means no cap")
    parser.add_argument("--model", default="Qwen/Qwen3-8B", help="HF model ID, or stub for a GPU-free smoke run")
    parser.add_argument("--out", default="results/halumem")
    parser.add_argument("--max-sessions", type=int, help="ingest only the first N sessions")
    parser.add_argument("--probes-per-session", type=int, default=3)
    parser.add_argument("--tokens-per-test", type=int, default=50)
    parser.add_argument("--max-repairs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-traces", action="store_true")
    parser.add_argument("--overwrite", action="store_true", help="replace the selected cache/log instead of resuming")
    args = parser.parse_args(argv)
    if args.instance < 0 or any(b < 0 for b in args.budget) or args.tokens_per_test < 1 or args.probes_per_session < 0:
        parser.error("instance and budgets must be nonnegative; tokens-per-test must be positive")
    if args.max_sessions is not None and args.max_sessions < 1:
        parser.error("--max-sessions must be positive")
    user = read_user(args.data, args.instance)
    sessions = user["sessions"][:args.max_sessions]
    out = Path(args.out)
    cache_path = out / "probes" / f"inst{args.instance}.json"
    if "probes" not in args.arm and not cache_path.exists():
        parser.error(f"{cache_path} missing; run --arm probes first (or include probes in --arm)")
    preflight = None
    if cache_path.exists() and not (args.overwrite and "probes" in args.arm):
        preflight = json.loads(cache_path.read_text(encoding="utf-8"))
        if preflight.get("config", {}).get("uuid") != user["uuid"]:
            parser.error(f"{cache_path} belongs to a different user")
        common = min(len(preflight.get("sessions", [])), len(sessions))
        expected_evidence = [digest(session_evidence(s)) for s in sessions[:common]]
        expected_sessions = [digest(json.dumps(s, ensure_ascii=False, sort_keys=True))
                             for s in sessions[:common]]
        if (preflight.get("evidence_hashes", [])[:common] != expected_evidence or
                preflight.get("session_hashes", [])[:common] != expected_sessions):
            parser.error(f"{cache_path} does not match selected data; use --overwrite")
        if "probes" not in args.arm and len(preflight["sessions"]) < len(sessions):
            parser.error(f"{cache_path} covers only {len(preflight['sessions'])} sessions")
        if "probes" in args.arm:
            for field in ("model", "seed", "probes_per_session"):
                if preflight["config"].get(field) != getattr(args, field):
                    parser.error(f"{cache_path} uses different {field}; use --overwrite")
    llm = load_llm(args)
    cache = (cached_probes(args, llm, user, sessions, cache_path) if "probes" in args.arm
             else preflight)
    if cache.get("config", {}).get("uuid") != user["uuid"]:
        parser.error(f"{cache_path} belongs to a different user")
    for field in ("model", "seed", "probes_per_session"):
        if cache.get("config", {}).get(field) != getattr(args, field):
            print(f"warning: cached probes use {field}={cache['config'].get(field)!r}; "
                  f"this run uses {getattr(args, field)!r}", flush=True)
    if len(cache["sessions"]) < len(sessions):
        parser.error(f"{cache_path} covers only {len(cache['sessions'])} sessions")
    hashes = [digest(session_evidence(s)) for s in sessions]
    session_hashes = [digest(json.dumps(s, ensure_ascii=False, sort_keys=True)) for s in sessions]
    if (cache.get("evidence_hashes", [])[:len(sessions)] != hashes or
            cache.get("session_hashes", [])[:len(sessions)] != session_hashes):
        parser.error(f"{cache_path} does not match selected sessions")
    needs_exceptions = {"extract-exc", "regmem"} & set(args.arm)
    exceptions = (cached_exceptions(args, llm, user, sessions,
                                    out / "exceptions" / f"inst{args.instance}.json")
                  if needs_exceptions else [])
    for budget in args.budget:
        for arm in args.arm:
            if arm != "probes":
                run_arm(args, arm, budget, llm, user, sessions, cache, exceptions, out)


if __name__ == "__main__":
    main()
