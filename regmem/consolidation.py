"""Transactional propose → verify → bounded repair → accept/reject."""

from copy import deepcopy
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Callable
from uuid import uuid4
from .proposer import (
    Consolidator,
    apply_memory_operations,
    clean_operations,
    move_restated_to_end,
    normalize,
)
from .regression import (
    MemoryTester,
    RegressionGenerator,
    SuiteCurator,
    apply_regression_operations,
    limit_tests,
)
from .typedefs import (
    ConsolidationResult,
    DecisionCase,
    MemoryOperation,
    MemoryState,
    RegressionSuite,
    VerificationResult,
)
from .verifier import TransitionChecker, Verifier


class ConsolidationEngine:
    """With no tests and no transition checker this is unverified consolidation; the token budget,
    when set, is checked the same way for every variant. A tester writes tests tied to memory items.
    keep_new_facts retries a rejected update with the new facts alone before giving up on it.
    """

    def __init__(
        self,
        consolidator: Consolidator,
        regression_generator: RegressionGenerator,
        verifier: Verifier,
        max_repairs: int = 2,
        *,
        curator: SuiteCurator | None = None,
        transition_checker: TransitionChecker | None = None,
        token_budget: int | None = None,
        count_tokens: Callable[[MemoryState], int] | None = None,
        test_budget: int | None = None,
        tester: MemoryTester | None = None,
        keep_new_facts: bool = False,
    ):
        if max_repairs < 0:
            raise ValueError("max_repairs must be nonnegative")
        if token_budget is not None and count_tokens is None:
            raise ValueError("token_budget needs count_tokens")
        self.consolidator = consolidator
        self.regression_generator = regression_generator
        self.verifier = verifier
        self.max_repairs = max_repairs
        self.curator = curator
        self.transition_checker = transition_checker
        self.token_budget = token_budget
        self.count_tokens = count_tokens
        self.test_budget = test_budget
        self.tester = tester
        self.keep_new_facts = keep_new_facts

    def consolidate(
        self,
        memory: MemoryState,
        suite: RegressionSuite,
        evidence: str,
        *,
        save_run: bool = False,
        output_dir: str | Path = "results/runs",
    ) -> ConsolidationResult:
        """Optionally save a JSON trace, including rejected and errored runs.

        Saving is disabled by default. File-system errors propagate to the caller.
        """
        trace = None
        if save_run:
            trace = {
                "schema_version": 1,
                "started_at": datetime.now(timezone.utc).isoformat(),
                "max_repairs": self.max_repairs,
                "evidence": evidence,
                "initial_memory": asdict(memory),
                "initial_suite": asdict(suite),
                "events": [],
            }
        try:
            result = self._consolidate(memory, suite, evidence, trace)
        except Exception as error:
            if trace is not None:
                trace.update(
                    status="error",
                    error={"type": type(error).__name__, "message": str(error)},
                )
                self._save_trace(trace, output_dir)
            raise
        if trace is not None:
            trace.update(
                status="accepted" if result.accepted else "rejected",
                final_memory=asdict(result.memory),
                final_suite=asdict(result.suite),
                attempts=result.attempts,
            )
            result.run_path = self._save_trace(trace, output_dir)
        return result

    @staticmethod
    def _save_trace(trace: dict, output_dir: str | Path) -> str:
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        trace["finished_at"] = datetime.now(timezone.utc).isoformat()
        path = (
            directory
            / f"run-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}-{uuid4().hex}.json"
        )
        # Exclusive creation and a random filename prevent concurrent runs overwriting each other.
        with path.open("x", encoding="utf-8") as stream:
            json.dump(trace, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        return str(path.resolve())

    @staticmethod
    def _attempt(propose, record, attempt):
        # A malformed proposal (invalid JSON or an op on an unknown id) is an empty patch, so
        # verification fails and the bounded repair loop retries instead of aborting the cycle.
        # pydantic's ValidationError subclasses ValueError.
        try:
            return list(propose())
        except ValueError as error:
            record(
                "invalid_proposal",
                attempt=attempt,
                error=f"{type(error).__name__}: {error}",
            )
            return []

    def _over_by(self, memory):
        return (
            max(0, self.count_tokens(memory) - self.token_budget)
            if self.token_budget is not None
            else 0
        )

    def _budget(self, memory):
        if self.token_budget is None:
            return None
        return {
            "memory_budget_tokens": self.token_budget,
            "memory_tokens": self.count_tokens(memory),
            "over_budget_by_tokens": self._over_by(memory),
        }

    def _evictions(self, memory, pinned):
        """Prunes that fit memory to the budget: oldest items first, those a protected test needs last."""
        operations, memory = [], deepcopy(memory)
        for item in sorted(
            memory.items, key=lambda x: x.id in pinned
        ):  # stable, so oldest first
            if not self._over_by(memory):
                break
            memory.items = [x for x in memory.items if x.id != item.id]
            operations.append(
                MemoryOperation(content=None, action="PRUNE", target_id=item.id)
            )
        return operations

    @staticmethod
    def _intact(test, before, after):
        """Memory still holds the test's source item word for word, so it has not lost what the test
        protects; a different answer now would come from the new evidence, not from forgetting.
        """
        return test.source_id in before and before[test.source_id] == after.get(
            test.source_id
        )

    def _missing_exceptions(self, written, exceptions):
        cases = [
            (written, DecisionCase(str(n), t.query, t.expected_answer))
            for n, t in enumerate(exceptions)
        ]
        failed = set(self.verifier.verify_each(cases).failed_test_ids)
        return [
            MemoryOperation(content=t.fact, action="WRITE", target_id=None)
            for n, t in enumerate(exceptions)
            if str(n) in failed
        ]

    def _update_tests(self, tests, protected, exceptions, before, candidate, record):
        """The accepted memory's suite: old tests pointed at the items that hold their facts now, plus new
        tests, each confirmed by deleting its item. They protect memory from the next session on.
        """
        after = {x.id: x.content for x in candidate.items}
        moved = {
            t.id: replace(
                t,
                source_id=self.tester.find_source(
                    candidate, f"{t.query} {t.expected_answer}"
                ),
            )
            for t in tests
            if t.source_id is not None
            and not (t.id in protected and self._intact(t, before, after))
        }
        proposed = []
        for t in exceptions:
            source = self.tester.find_source(
                candidate, f"{t.fact} {t.query} {t.expected_answer}"
            )
            proposed.append(
                DecisionCase(f"e{source}", t.query, t.expected_answer, source)
            )
        new_items = [x for x in candidate.items if before.get(x.id) != x.content]
        proposed += self._attempt(
            lambda: self.tester.write_item_tests(new_items), record, attempt=0
        )
        ids, queries, new = (
            {t.id for t in tests},
            {normalize(t.query) for t in tests},
            [],
        )
        for t in proposed:
            if (
                t.source_id is not None
                and t.id not in ids
                and normalize(t.query) not in queries
            ):
                new.append(t)
                ids.add(t.id)
                queries.add(normalize(t.query))
        confirmed = {
            t.id: t
            for t in self._attempt(
                lambda: self.tester.confirm(
                    self.verifier, candidate, [*moved.values(), *new]
                ),
                record,
                attempt=0,
            )
        }
        record(
            "new_tests",
            proposed=[asdict(t) for t in new],
            moved=[asdict(t) for t in moved.values()],
            confirmed=sorted(confirmed),
        )
        # A moved test with no confirmed item stays, checked every session instead of by its item.
        kept = [
            confirmed.get(t.id, replace(t, source_id=None)) if t.id in moved else t
            for t in tests
        ]
        return limit_tests(
            kept + [confirmed[t.id] for t in new if t.id in confirmed], self.test_budget
        )

    def _consolidate(self, memory, suite, evidence, trace):
        def record(event, **details):
            if trace is not None:
                trace["events"].append({"event": event, **details})

        # Freeze the expanded suite before the memory proposal, so neither proposal nor repair can weaken it.
        test_operations = self.regression_generator.propose(suite, evidence)
        record(
            "regression_proposal",
            operations=[op.model_dump() for op in test_operations],
        )
        expanded = apply_regression_operations(suite, test_operations)
        next_id = expanded.next_id
        if self.curator is not None and expanded.tests:
            edits = self._attempt(
                lambda: self.curator.curate(
                    expanded, evidence, suite.next_id, self.test_budget
                ),
                record,
                attempt=0,
            )
            record("suite_edits", operations=[op.model_dump() for op in edits])
            expanded = apply_regression_operations(expanded, edits)
        if self.test_budget is not None and len(expanded.tests) > self.test_budget:
            # The curator left the suite over budget: drop the newest tests, which protect nothing yet.
            expanded.tests = expanded.tests[: self.test_budget]
        # A regression is a test the current memory passes. The suite keeps only tests the accepted
        # memory passed, so exactly the unchanged old tests are protected; this session's new tests and
        # revised tests do not block, and join the suite only if the accepted memory passes them.
        old_answers = {t.id: t.expected_answer for t in suite.tests}
        protected = {
            t.id for t in expanded.tests if old_answers.get(t.id) == t.expected_answer
        }
        record("expanded_suite", suite=asdict(expanded), protected=sorted(protected))

        # Code adds the session's facts, so a bad proposal cannot lose them; the model only edits old items.
        facts = self._attempt(
            lambda: self.consolidator.extract(evidence), record, attempt=1
        )
        base = move_restated_to_end(memory, facts)
        exceptions = []
        if self.tester is not None:
            known = {normalize(t.query) for t in expanded.tests}
            exceptions = [
                t
                for t in self._attempt(
                    lambda: self.tester.write_exceptions(evidence), record, attempt=1
                )
                if normalize(t.query) not in known
            ]
            written = apply_memory_operations(base, clean_operations(base, facts))
            missing = self._attempt(
                lambda: self._missing_exceptions(written, exceptions), record, attempt=1
            )
            record(
                "exceptions",
                tests=[t.model_dump() for t in exceptions],
                added=[op.content for op in missing],
            )
            facts = facts + missing
        writes = clean_operations(base, facts)
        written = apply_memory_operations(base, writes)
        operations = list(writes)
        if base.items:
            operations += self._attempt(
                lambda: self.consolidator.edit(base, writes, self._budget(written)),
                record,
                attempt=1,
            )
        record("memory_proposal", operations=[op.model_dump() for op in operations])
        candidate = apply_memory_operations(base, operations)
        record("candidate", attempt=1, memory=asdict(candidate))
        before = {x.id: x.content for x in base.items}
        by_id = {t.id: t for t in expanded.tests}

        def check(candidate, attempt):
            after = {x.id: x.content for x in candidate.items}
            at_risk = [
                t
                for t in expanded.tests
                if not (t.id in protected and self._intact(t, before, after))
            ]
            verification = (
                self.verifier.verify(candidate, RegressionSuite(at_risk))
                if at_risk
                else VerificationResult([])
            )
            broken = [
                r
                for r in verification.results
                if not r.passed and r.test_id in protected
            ]
            problems = (
                self.transition_checker.check(
                    memory, evidence, candidate, self.token_budget
                )
                if self.transition_checker is not None
                else []
            )
            blocking = {
                "broken_test_ids": [r.test_id for r in broken],
                "problems": problems,
                "over_budget_by": self._over_by(candidate),
            }
            passed = not any(blocking.values())
            record(
                "verification",
                attempt=attempt,
                passed=passed,
                failed_test_ids=verification.failed_test_ids,
                **blocking,
                results=[asdict(r) for r in verification.results],
            )
            return passed, verification, broken, blocking

        def accept(candidate, operations, attempt, verification, blocking):
            # All internal patches form one externally visible transaction.
            candidate.version = memory.version + int(bool(operations))
            kept = deepcopy(expanded)
            kept.tests = [
                t for t in kept.tests if t.id not in set(verification.failed_test_ids)
            ]
            if self.tester is not None:
                kept.tests = self._update_tests(
                    kept.tests, protected, exceptions, before, candidate, record
                )
            return ConsolidationResult(
                True,
                candidate,
                kept,
                verification,
                attempt,
                operations,
                blocking=blocking,
            )

        for attempt in range(1, self.max_repairs + 2):
            passed, verification, broken, blocking = check(candidate, attempt)
            if passed:
                return accept(candidate, operations, attempt, verification, blocking)
            if attempt <= self.max_repairs:
                # Repair sees what memory answered, never the reference answer or the judge's
                # reason (written with the reference in view), so it cannot copy gold to pass.
                failures = [
                    {
                        "test_id": r.test_id,
                        "query": by_id[r.test_id].query,
                        "predicted_answer": r.predicted_answer,
                    }
                    for r in broken
                ] + [{"problem": problem} for problem in blocking["problems"]]
                # The last accepted memory passed the protected tests, so regressions usually trace to
                # items this cycle revised or pruned: hand repair their pre-cycle versions.
                current = {x.id: x.content for x in candidate.items}
                previous_items = [
                    asdict(x) for x in memory.items if current.get(x.id) != x.content
                ]
                patch = []
                if failures:
                    patch = self._attempt(
                        lambda: self.consolidator.repair(
                            candidate, evidence, failures, previous_items
                        ),
                        record,
                        attempt=attempt + 1,
                    )
                    candidate = apply_memory_operations(candidate, patch)
                if self._over_by(
                    candidate
                ):  # shrinking is its own call, so a repair only has to restore facts
                    shrink = self._attempt(
                        lambda: self.consolidator.edit(
                            candidate, [], self._budget(candidate)
                        ),
                        record,
                        attempt=attempt + 1,
                    )
                    candidate = apply_memory_operations(candidate, shrink)
                    patch = patch + shrink
                record(
                    "repair_patch",
                    after_attempt=attempt,
                    failures=failures,
                    previous_items=previous_items,
                    operations=[op.model_dump() for op in patch],
                )
                record("candidate", attempt=attempt + 1, memory=asdict(candidate))
                operations.extend(patch)
        if self.keep_new_facts:
            # A test the current memory also fails was not broken by this update (an unstable or stale
            # test), so it must not block every later session.
            if broken:
                stale = set(
                    self.verifier.verify(
                        base, RegressionSuite([by_id[r.test_id] for r in broken])
                    ).failed_test_ids
                )
                expanded.tests = [t for t in expanded.tests if t.id not in stale]
                protected -= stale
            # Keep the session's facts and undo everything else; make room with the oldest items no test needs.
            pinned = {t.source_id for t in expanded.tests if t.id in protected}
            fallback = writes + self._evictions(written, pinned)
            candidate = apply_memory_operations(base, fallback)
            record(
                "new_facts_only",
                operations=[op.model_dump() for op in fallback],
                pinned=len(pinned - {None}),
            )
            attempt = self.max_repairs + 2
            passed, verification, broken, blocking = check(candidate, attempt)
            if passed:
                return accept(
                    candidate,
                    fallback,
                    attempt,
                    verification,
                    {**blocking, "new_facts_only": True},
                )
        # Reject rolls back memory and suite. next_id still advances, so test ids keep matching the
        # order the probes were generated in.
        rolled_back = deepcopy(suite)
        rolled_back.next_id = next_id
        return ConsolidationResult(
            False,
            base,
            rolled_back,
            verification,
            attempt,
            operations,
            blocking=blocking,
        )
