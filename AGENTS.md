# passing-check: agent contract

A pre-registered experiment record on what a passing KV cache reuse check establishes. `README.md` says
what the record is; `ledger/ledger.md` is the source of truth for hypotheses, rules, results and
verdicts. This file holds only the stable rules, for any person and any agent. `CLAUDE.md` adds notes for
Claude Code sessions on top of it.

## Who this binds
Everyone who works in this repository, and every agent working for them. "The operator" is the maintainer:
the one person who owns `main`, appends to the ledger and registers a config. A contributor is anyone else.
A rule that binds only one of the two says so.

## Invariants
- The record stands alone. No code here imports from or invokes another repository, and no rule here
  is defined by reference to another record: a statistic, tolerance, threshold or control is stated in
  full by the entry that registers it. `tests/test_imports.py` holds the import half of this: `src/`
  imports the standard library, this package, and numpy, torch and transformers.
- `ledger/ledger.md` is append-only by numbered entry and hash-chained in file order;
  `ledger_check --against <rev>` makes the trailing entry immutable too. A verdict cell changes only
  through an entry with a `verdict:` line.
- Never write a number into the ledger or a doc that was not recomputed from this repository's raw
  output by a summarizer. An entry that prints a figure from anywhere else names the figure and says
  where it was read from. A fact from outside the repo carries a primary source and a retrieval date, or
  the word "unverified".
- Never edit a hypothesis after its experiment starts. Never edit a committed entry. Append.
- Raw output (`results/`, `data/`, `traces/`) never enters git history.
- The scope sentence is held verbatim in `README.md` and is not paraphrased anywhere else. `lint_scope`
  checks `README.md`, the ledger and any Markdown file under `docs/`, a folder this repository does not
  have yet; it reads no other file.
- Ledger entries are short: what was registered, ruled or measured, its sources, its status.
- Build what the next step calls. A module nothing imports does not belong here yet.
- Working documents (handoffs, learnings, designs in progress, paper drafts) stay out of the
  repository.

## Where to read current state
Not restated here. Read `ledger/ledger.md`: the hypothesis table, then the entries its cells cite. The
summary files an entry cites are under `summaries/`, each folder with its checksum list.

## Before changing anything
- Run `git status`: parallel sessions leave uncommitted work in a tree.
- Leave to the operator, or do only on the operator's explicit instruction: appending an entry, taking
  or reinterpreting a ruling, requesting or releasing a GPU, adding a dependency, editing a registered
  config. That instruction is one the operator gives to an agent working for the operator. A contributor's
  pull request does none of these (*Contributing by pull request*).

## Checks: the definition of done
`$PY` is the repo venv: `.venv/Scripts/python.exe` (Windows) or `.venv/bin/python` (Linux, macOS).
`README.md` has the setup. Python 3.12; `transformers` is pinned in `pyproject.toml`.
```
$PY -m pytest -q                       # synthetic, offline
$PY -m passing_check.lint_scope
$PY -m passing_check.ledger_check      # --against <rev> in CI
```
A green suite proves the tools work, not a scientific claim. Green means the CI run
(`.github/workflows/ci.yml`, Linux). The suite needs `git` on the path: the ledger tests make a throwaway
repository with a few commits in a temporary folder, and never touch this repository's history.

## Contributing by pull request
For contributors. The operator's own changes land on `main` directly.
- Work on a branch of your own clone or fork and open a pull request against `main`. Proposed: a
  contributor never pushes to `main`.
- CI runs on every push and every pull request: the suite, `lint_scope`, `ledger_check`, and then
  `ledger_check --against <base>`, which requires every entry block committed at the base to be
  byte-identical in the pull request. A base it cannot read fails; it never skips.
- A pull request does not touch `ledger/ledger.md`. An entry is appended by the operator.
- A pull request does not change a file that an entry names by digest: a registered config under `config/`,
  or anything under `summaries/` (stored byte for byte, see `.gitattributes`). A changed setting is a new
  config file, proposed until an entry names it.
- A pull request carries no raw output, no private note, and no token, key, balance, host name or address.
- Adding a dependency is the operator's. Proposed: new code comes with a test that runs on CPU on made-up
  inputs.
- One concern per commit, a conventional subject line (`feat:`, `fix:`, `docs:`, `test:`), and no line
  crediting a tool or a model, in a commit or in the pull request's description.
- Proposed: merging is the operator's, by a merge commit, so that the commits CI checked are the ones that
  land on `main`.

## A run made by a contributor
Proposed; the operator rules each case. The order is what makes a run's figures usable here.
1. Before anything is scored, open a pull request with the config and nothing computed from the run. The
   operator appends the registering entry, which names the config by digest. No output is read before that
   entry is on `main`.
2. Run at the commit that carries the entry. Keep the whole raw output, with a checksum list over it.
3. Hand the raw output to the operator outside git. The operator recomputes every figure from it with the
   summarizer on another machine, and appends the outcome entry. The summaries go under `summaries/<run>/`
   with the checksum list.
4. The runner does not append or number an entry, and writes no figure from the run into a doc.

## A LEARNINGS.md at the root
If a file named `LEARNINGS.md` sits at the repository root, it is untracked and ignored (`.gitignore`). It
is a digest for people writing from this record, passed along outside git. Its figures are pointers into the
ledger, not evidence: every number still comes from the entry or the summary file it names. A clone without
the file loses nothing that is on the record.

## Layout
- `src/passing_check/`: `ledger_check` (structure, chain, block diff, verdict-cell provenance) and
  `lint_scope` (the scope sentence); `traces` (handoffs in the public trajectories, token alignment),
  `cache` (the reused and the random cache, the key deviation, logits, greedy decode), `names` (what a
  continuation names), `stats`, `run_a` (prepare, run, summarize), `gold` (whether a stored decode names
  a target file; reads output, runs no model), and `readers` (two readers paired on their prepared cells, their summaries
  side by side). `tests/` covers each on CPU.
- `config/run-a.toml`: Run A's settings. Proposed until a ledger entry names the file by digest.
- `config/run-a-4b.toml`: Run A on a second reader: `run-a.toml` with the model and its revision changed; the same
  rule.
- `config/run-a-scaled.toml`: the noise scales of Run A's reduced-size pass; the same rule.
- `config/run-a-repair.toml`, `config/run-a-repair-ranked.toml`: the budgets of Run A's repair pass, with
  and without the random selection; the same rule.
- `config/run-a-raw.toml`: Run A's cells with no chat wrapper, under `run-a.toml`'s settings, with the outside
  figures their summary is set beside; the same rule.
- `config/run-a-halves.toml`, `config/run-a-halves-teacher-forced.toml`: Run A's keys-and-values pass, with and
  without a decode under its two arms; the same rule.
- `config/gold-files.toml`: the gold-file reading's targets, per instance and per submission, with the pinned
  public files they were read from, the readout's four settings, the sets of arms it reads and the corpus it
  pins; the same rule.
- `summaries/`: the summary files the entries cite, in folders that each carry a `SHA256SUMS`. The raw output
  behind them is not in this repository.
- `ledger/ledger.md`: the record.
- `UPSTREAM.md`: where the ledger tooling was copied from. Provenance only; nothing is imported or invoked.
