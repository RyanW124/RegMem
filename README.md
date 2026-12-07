# RegMem

Regression-guided memory consolidation that preserves decision-relevant information.

The regression suite is cumulative. Each evidence batch generates new probes, then
an LLM proposes WRITE / REVISE / PRUNE memory operations. A solver answers every old
and new probe using only candidate memory. An LLM judge scores semantic correctness,
including constraints and exceptions. Failed candidates get up to `max_repairs`
repair patches and are checked against the same frozen suite again. Acceptance
requires every test the current memory passes to still pass; new tests join the
suite only if the accepted memory passes them.

New facts come from the evidence alone and are added in code; the model only edits older
items. Code also drops repeated or invalid operations and turns a REVISE that shares no
content word with its item into a WRITE, so it cannot overwrite an unrelated fact.

Optional engine arguments: `token_budget` (with `count_tokens`) makes a candidate
over the budget fail the check, so repair has to compress. `curator=SuiteCurator(llm)`
with `test_budget` revises tests whose changeable fact the evidence updates and prunes
the suite to `test_budget` before the proposal, so it can never drop a test to let a
candidate pass. `transition_checker=TransitionChecker(llm)` adds a TrustMem-style
review of each update (coverage, preservation, faithfulness). `tester=MemoryTester(llm)`
writes tests tied to one memory item each: a test joins only if it passes on memory and
fails once code deletes that item. It blocks an update only when that item was changed or
removed. The tester also finds conditions and exceptions in the evidence and adds the ones
memory cannot answer. `keep_new_facts=True` retries a rejected update with its new facts
alone, making room by dropping the oldest items no test needs. `mutation_score.py` deletes
random facts from saved memories and reports how many deletions the suite catches.

```python
from regmem import ConsolidationEngine, Consolidator, RegressionGenerator, Verifier
from regmem.llm import LLM
from regmem.typedefs import MemoryState, RegressionSuite

llm = LLM('Qwen/Qwen3-0.6B')
engine = ConsolidationEngine(
    Consolidator(llm), RegressionGenerator(llm), Verifier(llm), max_repairs=2)
memory, suite = MemoryState(), RegressionSuite()

for evidence in ['I prefer tea.', 'I cannot have milk.']:
    result = engine.consolidate(memory, suite, evidence)
    if result.accepted:
        memory, suite = result.memory, result.suite
    else:
        print('Rejected:', result.verification.failed_test_ids)
```

Inputs are never modified. A rejection returns copies of the original memory and
suite; callers should retain rejected evidence for retry. Model/schema errors
raise without committing either state. Repair operations apply sequentially to
the candidate; the returned operation list can be replayed against original memory.
An accepted cycle increments memory version once when operations were proposed.

`Verifier(llm, judge=another_llm)` supports a separate judge. The solver never sees
reference answers or raw evidence. The judge sees query, reference, and prediction.
Generated tests and LLM judgments are fallible: passing the suite establishes only
preservation covered by those probes. An empty suite passes vacuously.

Install the model dependencies from `requirements.txt` in your GPU environment.
The existing LLM wrapper uses Transformers and Outlines; the core only needs
Pydantic 2. 

To save the details of a consolidation run:

```python
result = engine.consolidate(
    memory, suite, evidence, save_run=True, output_dir='results/runs')
print(result.run_path)
```

`save_run` defaults to `False` (no files are written and `run_path` is `None`).
Each enabled call writes a uniquely named JSON file containing the evidence,
initial memory and suite, generated test operations, initial memory operations,
candidate snapshots, every completed verification (answers, pass/fail and judge
reasons), repair patches and their failure feedback, and final accepted/rejected
state. Timestamps are UTC. Relative output paths resolve from the working directory.
Errored runs save the completed events plus exception type/message before reraising;
operations or partial verifier results that never returned cannot be recorded.
File-writing errors propagate. Logs contain the supplied memory and evidence.

## Benchmarks

See [HaluMem-Medium evaluation](HALUMEM.md) for the session-by-session runner,
Slurm command, and official scoring handoff.
