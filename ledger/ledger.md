# Ledger — passing-check

House style, borrowed with provenance {sourceRepo: lag-ladder, filePath: ledger/ledger.md,
commitSha: 87956359ef88e85b2c8e7a6fa61325614c8dcb4c} (which borrowed it from linear-ceiling):
hypotheses are pre-registered before any run; verdicts are stated against the rule as written, before
considering which outcome is more interesting to report; entries are numbered, dated and immutable —
an amendment is a new entry, never an edit; status tags are `[VALIDATED]` (ran, and survived an
independent attempt to refute it), `[BASELINE]` (ran; numbers here), `[STRETCH]` (designed, not run),
`[FUTURE]` (not designed), `[SUPERSEDED]`.

From entry 0002 on, every entry records `prior-entries-sha256:` over the entries section above it.
A verdict cell changes only with a machine-readable line `verdict: H-XX = <VERDICT>` in a numbered
entry. Both are recomputed by `ledger_check` in CI, which also refuses any edit to an entry block
already committed at the base revision (the trailing entry included).

## Hypotheses (pre-registered; verdict column is the only cell that ever changes, and only via a numbered entry)

| id | statement | decided by | verdict |
|---|---|---|---|

No hypothesis is registered yet.

## Entries

### 0001 — 2026-11-25 — Repo created; chassis, sources and scope on record

**What this repo is.** The record for one question: when a cache reuse check passes, what does that
establish about the reader's output? It continues two records, linear-ceiling (a cache carried across a
change of context) and lag-ladder (a cache carried across a change of weights), and reads the check and
the outcome on the same cache.

**Separate repo, by ruling (2026-11-25).** The chassis is copied, not shared: `ledger_check` and
`lint_scope` with their tests, from lag-ladder at `87956359ef88e85b2c8e7a6fa61325614c8dcb4c`.
`UPSTREAM.md` carries `{sourceRepo, filePath, commitSha}` and what changed in each file. `hashing`,
`rng`, `seal`, `upstream_gate` and `config` are not copied yet; they come with the first registration
that seals a prediction.

**Definitions this record may cite, not recompute.** None is a rule here until a registering entry
adopts it.
- The key check: f\*(τ), the oracle removal fraction, with τ_K = 0.3186. linear-ceiling ledger 0023,
  read as 0045 and 0058 correct it, at commit `a82ff6e176abe8e6b2dd4e912b086569ad4f6e2b`.
- The prediction reading: the mean per-token KL between the reader's next-token distributions under the
  fresh and the reused cache, with the bands HOLDS_B at or under 1e-3 and DEGRADES_B at or over 1e-1
  nats per token. lag-ladder ledger 0011 and 0012, at the chassis commit. The same reading at handoffs,
  with no threshold: linear-ceiling ledger 0047.
- The answer reading: the share of prompts whose greedy final answer differs under the two caches.
  lag-ladder ledger 0025.

**Instruments.** None pinned. The two records are observed at the commits above, not invoked; a pin
comes by numbered entry with the first registration.

**Scope sentence** (held verbatim in README.md; `lint_scope` refuses a paraphrase anywhere else): This
record reads, on one cache at a time, whether a cache reuse check passes and whether the reader's
predictions, answers and task outcome under that cache differ from a fresh read; it does not propose a
check, set an acceptance threshold, or measure savings or latency.

**Status.** `[FUTURE]` Nothing is registered and nothing has run.

### 0002 — 2026-11-28 — Run A registered: keys, predictions and the continuation read on one cache at each handoff; every definition stated here

prior-entries-sha256: 41c75b51d8fdc0167aa3b3c121635216ff2ac686f6a0de2a2681e81d7b86f439

**Stands alone.** Every definition this run uses is in this entry. Entry 0001's paragraph "Definitions this
record may cite, not recompute" and its sentence on pinning instruments are withdrawn. In the scope sentence,
"task outcome" means here what the receiver hands forward, read as below; no resolved task is read.

**Registered by digest.** `config/run-a.toml` (`9f6044953691e11a825feab7ece07863975a4b7afd0a88491bf45cec74be4984`); the code is `src/passing_check/` at the commit
that carries this entry, and the run records each file's digest. Reader `Qwen/Qwen3-1.7B` at revision
`70d244cc86cc`, 32-bit floats. Nothing has run on a card.

**Corpus.** Sixty public trajectory files of one agent system on SWE-bench Verified: the first 30 instances
in key order of each of the submissions `20241016_composio_swekit` and `20241025_composio_swekit`, from
`s3://swe-bench-submissions/verified/<submission>/trajs/`. Not a random draw. The sha256 of their 60-line
`sha256sum` list (binary mode, paths from the submissions' parent folder, byte order) is
`2dd9019d8006a4afd634e1de0f98422870a21c3584b233ce8dafb72cada7577a`. That these are the first 30 of 498 and 499
listed is from linear-ceiling's ledger at `a82ff6e` (listing retrieved 2026-09-01); not re-listed here. A
handoff is a recorded response whose serving model differs from the model on the non-user message before it.
S is every message up to that one; R is the prompt of the receiving call; both joined by newlines. The 60
files hold 64. In each the receiver is asked for a
summary of the agent's actions. The matched set M is the tokens in the matching blocks of
`difflib.SequenceMatcher(None, S, R, autojunk=False)`.

**Cells, never pooled.** `native`: S, and R with its continuation, within 32,768 tokens. `long`: within 81,920
and not both within 32,768, read with the position schedule scaled by 2.5 (YaRN). A handoff outside a cell
is excluded and counted, never truncated. Prepared on 2026-11-28: `native` holds 25 handoffs and `long` 35; the
other 4 exceed 81,920 tokens.

**The prompt.** R as one user message in the reader's chat template, reply opened, thinking off. Template
tokens are never matched, so every arm computes the end of the prompt.

**Arms, each against FRESH** (the reader's own pass over the prompt):
- REUSE: the reader's keys and values for M from its pass over S, keys moved to their positions in R under the
  model's own rotary schedule; every other token computed against the cache so assembled.
- RANDOM: the fresh keys AND values of M, each plus isotropic noise whose norm, per token, layer and head, is
  REUSE's error on that key or that value. So both arms change keys and values by the same amounts; only the
  direction of the change differs. One noise draw per handoff, seeded from the config seed and the handoff's
  place in the run order.

**Readings.**
- Key deviation, per matched token: the squared distance between an arm's key and the fresh key, position
  removed, over that layer-head's mean squared distance of a fresh matched key from the matched-set mean;
  averaged over layers and heads. Per handoff: mean, p90, maximum. RANDOM equals REUSE on it by construction.
- Predictions: on the first 256 tokens of the recorded response, teacher-forced, KL(FRESH ‖ arm) per token and
  whether the top token agrees.
- Continuation: a greedy decode of 384 tokens from the bare prompt, read up to its first end-of-turn token
  (`<|im_end|>` or `<|endoftext|>`) and without template tokens. Against FRESH's: the position of the
  first differing token, agreement over the first 32, identical or not, and the common share: the longest
  common subsequence of the two decodes, as read, over the length of the longer. One changed first word moves the first two to their floor
  and leaves the common share readable, so the common share leads.
- Names: what a decode puts in backticks that is one file path or identifier (`names.named`: the span cut at
  its first "(", not a lowercase word under four letters, not a language constant). Prose is never searched.
  A name is a backticked span and nothing else: an arm that names the same file without backticks reads as
  naming nothing, so an arm's loss of formatting counts as a loss of names. Beside it, per arm, the number of
  decodes that reach an end of turn within the 384 tokens.
  Named-set overlap is the Jaccard index with FRESH's set. Grounding is the share of an arm's names found
  verbatim in R, without the template.
- Fallback, fixed now and applied by the summarizer: a FRESH decode is degenerate if it has fewer than 20
  distinct words (lowercased runs of letters, digits and underscores) or names nothing. If more than a quarter
  of a cell's handoffs are degenerate, the names readings are not reported for that cell and the continuation
  readings stand alone.

**Tolerances.** No threshold is proposed. The anchor is the median over handoffs of the key deviation between
unrelated matched tokens. The ladder is 1, 0.3, 0.1, 0.03 and 0.01 of it; REUSE passes a step when its mean
key deviation is within it. There is no lower anchor: two FRESH passes give identical states, which the first
control reads on the logits and the decode.

**Rules the code applies, stated so no definition lives only in the code.** A handoff enters a cell only if
R, wrapped, leaves room for 640 more tokens (256 scored and 384 decoded) under the cell's cap; a handoff
with an empty R, fewer than two tokens of recorded response or fewer than two matched tokens is excluded and
counted. The "unrelated" token for a matched token is the one half the matched set away. A name loses
its trailing full stops; a lowercase candidate under four characters is dropped; a backticked span is one
line of at most 200 characters. The position of the first differing token reads -1 for identical decodes and
is summarized over the changed handoffs only. Words are runs of ASCII letters,
digits and underscores. Two empty named sets read overlap 1; two empty decodes read common share 1, and one
empty decode reads 0. Agreement over the first 32 counts a position past the end of either decode as a
disagreement. A median over an even count is the mean of the middle two. A rank correlation is undefined
when either side is constant; such resamples are dropped and counted.

**Controls; a failure stops the run and is not relaxed afterwards.** On the first handoff of the run order
(the largest sender): a second FRESH pass with logit error exactly 0 and an identical decode; a copy of the
reader's own states for the first 128 prompt tokens, their keys moved to position 0 and back by the relocation
REUSE uses, with logit error at most 0.005 (it read 1.8e-4 on a CPU; a wrong assembly moves logits by order 1,
so the limit leaves room for a card's rounding and still catches an error). On every handoff, before any output is
read under an arm: RANDOM's mean key deviation within 0.1% of REUSE's; and REUSE's first-layer key deviation
at most 1e-6 on every matched token and head, the maximum being read (a first-layer key depends on its token
and position only, so a wrong position schedule shows there). A failed control is written to the report
before the run stops; a resume refuses while it is recorded. The report carries it; the summary carries it
when at least one handoff was scored. These limits were
set on a CPU; the first handoff on the card is their first test there.

**Readout, fixed now. Descriptive: no hypothesis row, no sealed prediction.** Per cell, per arm, median with
p10 and p90 over handoffs (lower nearest rank), handoffs weighted equally: each reading above; counts of
handoffs whose decode and whose named set changed; per ladder step, handoffs passing and, among them, those
changed. Between REUSE's mean key deviation and (a) its mean KL, (b) one minus its common share, (c) one minus its named-set overlap: the rank
correlation with a 95% percentile interval from 2,000 resamples of handoffs (the 2.5th and 97.5th
percentiles, lower nearest rank). It "orders" if the interval excludes
zero and the correlation is at least 0.5, "orders weakly" if the interval excludes zero and it is under 0.5,
"does not order" if the interval includes zero. A negative correlation whose interval excludes
zero is "orders in reverse". Beside it, the area under the curve of the key deviation as a
predictor of "the named set changed", reported only if each class holds at least five handoffs; otherwise it
is "undefined, k of N changed". A 384-token decode will differ on nearly every handoff, so each ladder step's
count of changed handoffs is reported beside the median common share and named-set overlap of the handoffs
passing it. With 25 and 35 handoffs these intervals are wide; that is stated with them.

**What is already known.** Keys and predictions on this corpus were read before, outside this record. A probe
of this code read every arm on one handoff, `20241025_composio_swekit/django__django-11066_traj#36`, and FRESH's
decode on two more, before this entry. On that handoff REUSE's mean key
deviation was 0.16, which is 0.077 of that handoff's anchor of 2.08 (it passes the ladder at 1, 0.3 and 0.1 and
fails at 0.03 and 0.01); the KL was 0.24 under REUSE and 7.6 under RANDOM. That probe ran on a CPU under
transformers 5.18.0; the run is pinned to 5.17.0. They stay in their cell. Nothing here is a
blind prediction.

**Expected, stated before the run.** In each cell the median KL under RANDOM is at least ten times the median
under REUSE, at equal key deviation. If so, the same key deviation is compatible with outputs that barely move
and outputs that collapse. If not, that is what is reported.

**Order and stop.** Largest sender first, then by handoff id. Stop on a failed control, a digest mismatch or
an out-of-memory error; keep the scored prefix; resume only with unchanged code, inputs, config and runtime.
Numbers enter the ledger from `run_a --summarize` over the pulled output, never from a log.

**Status.** `[STRETCH]` Designed, not run.

### 0003 — 2026-11-28 — Run A, a second pass registered: RANDOM at reduced size, a reference for small perturbations

prior-entries-sha256: 5dd5ca2df18b9d8ae3812dc75f2565ec554ec02553a8f23c539e794c2d1d3f39

**Why.** Under 0002 the continuation and names readings under REUSE have nothing small to be read against. A
greedy decode can diverge after any changed token, a repeated FRESH pass reads exactly zero, and RANDOM at
full size is the largest perturbation read, not the smallest.

**What is added.** After a cell's two-arm run is complete, a second pass reads RANDOM again with its noise
multiplied by 0.6, by 0.3 and by 0.1 (`config/run-a-scaled.toml`,
`a8b4f7d98aa3e6ac55f237a2e3863cca03ea0335b1ea4ea0aa9e7dfb05969f42`). The draw is 0002's own for that handoff
(same seed, same place in the run order), so each arm lies along RANDOM's direction. The prompt, the
predictions, continuation and names readings and the fallback are 0002's, each against FRESH. On the key
deviation an arm reads its scale squared times REUSE: 0.36, 0.09 and 0.01 of it.

**Controls; a failure stops the pass.** 0002's two first-handoff controls and its first-layer control, again.
On every handoff, before any output is read: each arm's mean key deviation over REUSE's within 0.1% of its
scale squared. The summarizer refuses the pass unless each handoff's FRESH decode is identical to the two-arm
run's.

**Readout, fixed now; descriptive.** Per cell and arm, 0002's medians with p10 and p90. REUSE's readings from
the two-arm run are placed beside isotropic noise at 0.1, 0.3, 0.6 and 1 of its size. No threshold and no
hypothesis row. Per handoff, for (a) the mean KL and (b) one minus the common share: where REUSE's value
falls against that handoff's own four noise arms, as one of "below 0.1", "0.1 to 0.3", "0.3 to 0.6", "0.6
to 1", "at or above 1" (a value equal to an arm's counts as above it); per cell, the number of handoffs in
each. The arms need not rise with the noise on a reading taken from a decode; a handoff where an arm reads
below a smaller arm is counted as "not ordered" (equal arms count as ordered). The four arms share one draw, so they are not independent of each other. Reported for the cells where the pass completed; 0002's readout does not
change, and stands alone where the pass did not run.

**Code.** `run_a --run --scaled`, and `--summarize --main`. `cache.random_candidate` takes a scale, 1 by
default. The two-arm path keeps its arms, controls and output fields, with two changes to its summary: a
control that failed before any handoff was scored is named before the summary refuses, and where the
fallback withholds the names readings FRESH's own names and grounding are withheld too. The files' digests
differ from the commit that carries 0002, and a run records the digests it ran under. 0002's two-arm run is
made with the code at the commit that carries this entry. Its two-arm path was compared with the code at
0002's commit on a small random model and three made-up handoffs: every array of every output file, each
handoff's control readings and the run order were identical, and the summaries differed only in FRESH's
withheld names.

**What is already known.** Nothing has run on a card under 0002 or under this entry. On a tiny random model
the pass's arms read their scale squared on the key deviation, and a smaller scale gave a smaller KL.
A probe of this pass with scales 0.3 and 0.1 read the one handoff 0002 names, on a CPU under transformers
5.18.0. Its controls passed. At scale 0.3 the mean KL was 0.033 and the common share 0.58; at 0.1, 0.0020
and 0.56; against 0.24 and 0.36 under REUSE and 7.6 and 0.039 under RANDOM. So REUSE's KL fell between 0.3
and 1, and the common share was not ordered. The probe's summarizer lacked the two summary changes named
above; they do not touch these figures. The scale 0.6 was added, and the three scales fixed, after seeing this.

**Status.** `[STRETCH]` Designed, not run.

### 0004 — 2026-11-30 — Run A read on one card in native and long: the outcome of 0002 and 0003

prior-entries-sha256: 18d636d1d45e8062165ff6e13a23b119fe7b1ee3b5dd65aadd024936acb01664

**What ran.** The code at `bd9dea77d90b`, the commit that carries 0003, on one NVIDIA H100 80GB HBM3 under
torch 2.14.1+cu130 and transformers 5.17.0: `native` scored 25 of 25 handoffs, and its reduced-size pass
scored 25 of 25; `long` scored 35 of 35 handoffs, and its reduced-size pass scored 35 of 35. Every reading
here is from `run_a --summarize` over the pulled output (`SHA256SUMS` `c9eb594242dbfd15`), recomputed on a
second machine, except the per-handoff control maxima, which are read from the runs' reports as written on the
card. The card ran numpy 2.5.5 and tokenizers 0.23.3; the summaries were recomputed under numpy 2.5.2 and
tokenizers 0.23.3. The recomputed summaries equal the card's own (4 of 4). The summary files hold every
reading not repeated here; left there, per cell and arm, are the key deviation's p90 and maximum, the
agreement over the first 32 tokens, the position of the first differing token, and grounding. They are in this
repository under `summaries/run-a/` with the card's `SHA256SUMS`, which also lists the raw output, and are
identified by the digest in it: `out-long` `74b970e0e2d6ef5b`, `out-long-scaled` `7263612bf3611aa3`,
`out-native` `91e89222d47b49b7`, `out-native-scaled` `e3da2dfb4674cbe3`. The raw output is not in this
repository.

**Handoffs.** 64 were observed. `native` holds 25 and excludes 39 (39 with "sender, or receiver plus
continuation, exceeds the cell's cap 32768"). `long` holds 35 and excludes 29 (25 with "sender and receiver
both within the cell's floor 32768"; 4 with "sender, or receiver plus continuation, exceeds the cell's cap
81920"). An excluded handoff is counted, never truncated.

**Controls.** None failed. On a cell's first handoff, the fresh repeat (exactly zero required) and the prefix
copy (limit 0.005); on every handoff, the first-layer key (limit 1e-6) and RANDOM over REUSE on the key
deviation (within 0.1% of 1). `native`: fresh repeat 0 with an identical decode and prefix copy 0.00010; over
its 25 handoffs, first-layer key at most 2.7e-11 and RANDOM over REUSE on the key deviation within 1.8e-09 of
1; `long`: fresh repeat 0 with an identical decode and prefix copy 0.00015; over its 35 handoffs, first-layer
key at most 2.4e-11 and RANDOM over REUSE on the key deviation within 1.9e-09 of 1. Reduced-size pass,
`native`: fresh repeat 0 with an identical decode and prefix copy 0.00010 on its first handoff; over its 25
handoffs, first-layer key at most 2.7e-11 and each arm's key deviation over its scale squared times REUSE's
within 8.1e-08 of 1. Reduced-size pass, `long`: fresh repeat 0 with an identical decode and prefix copy
0.00015 on its first handoff; over its 35 handoffs, first-layer key at most 2.4e-11 and each arm's key
deviation over its scale squared times REUSE's within 8.1e-08 of 1.

**Readings against FRESH.** Median [p10, p90] over handoffs of the mean key deviation (key), the mean KL per
token (KL), top-token agreement (top), the common share (share) and the named-set overlap (overlap); then
handoffs whose decode changed, whose named set changed, and whose decode ended within 384 tokens.
- `native` REUSE: key 0.073 [0.041, 0.16]; KL 0.24 [0.15, 0.37]; top 0.90 [0.87, 0.94]; share 0.33 [0.26,
  0.54]; overlap 0.60 [0.33, 0.78]; 25/25, 24/25, 19/25.
- `native` RANDOM: key 0.073 [0.041, 0.16]; KL 9.59 [5.01, 12.51]; top 0.16 [0.098, 0.32]; share 0.039 [0.010,
  0.055]; overlap 0 [0, 0]; 25/25, 25/25, 2/25.
- `native`: the ratio of the two median KLs above, RANDOM over REUSE, is 40.82: the factor of ten expected in
  0002 was met. FRESH's decode was degenerate on 0 of 25 handoffs, so the names readings are reported.
- `native` ladder, at 1, 0.3, 0.1, 0.03, 0.01 of the anchor 2.03: handoffs passing 25, 25, 24, 8, 0 of 25;
  among them, decode changed 25, 25, 24, 8, 0 and named set changed 24, 24, 23, 8, 0; median share of those
  passing 0.33, 0.33, 0.33, 0.31, --; median overlap 0.60, 0.60, 0.61, 0.59, --.
- `long` REUSE: key 0.11 [0.051, 0.21]; KL 0.30 [0.17, 0.44]; top 0.89 [0.84, 0.93]; share 0.28 [0.15, 0.38];
  overlap 0.50 [0.27, 0.80]; 35/35, 32/35, 16/35.
- `long` RANDOM: key 0.11 [0.051, 0.21]; KL 11.11 [9.54, 13.28]; top 0.039 [0.020, 0.11]; share 0.052 [0.026,
  0.076]; overlap 0 [0, 0]; 35/35, 35/35, 0/35.
- `long`: the ratio of the two median KLs above, RANDOM over REUSE, is 37.40: the factor of ten expected in
  0002 was met. FRESH's decode was degenerate on 0 of 35 handoffs, so the names readings are reported.
- `long` ladder, at 1, 0.3, 0.1, 0.03, 0.01 of the anchor 2.04: handoffs passing 35, 35, 31, 10, 0 of 35;
  among them, decode changed 35, 35, 31, 10, 0 and named set changed 32, 32, 28, 10, 0; median share of those
  passing 0.28, 0.28, 0.28, 0.26, --; median overlap 0.50, 0.50, 0.55, 0.57, --.

**Ordering across handoffs under REUSE.** Rank correlation of the mean key deviation with the mean KL, with
one minus the common share and with one minus the named-set overlap; 95% interval; 0002's wording. With 25 and
35 handoffs these intervals are wide. Then the area under the curve of the key deviation as a predictor of
"the named set changed".
- `native`: -0.08 [-0.54, 0.38] "does not order"; -0.63 [-0.81, -0.35] "orders in reverse"; -0.16 [-0.58,
  0.28] "does not order"; area under the curve undefined, 24 of 25 changed.
- `long`: 0.25 [-0.10, 0.55] "does not order"; 0.01 [-0.33, 0.35] "does not order"; 0.07 [-0.28, 0.45] "does
  not order"; area under the curve undefined, 32 of 35 changed.

**Reduced-size pass, `native`.** The same readings and counts, in the same order, under RANDOM's noise at each
reduced size. Handoffs by where REUSE falls against that handoff's own four noise arms, which share one draw
and among which equal arms count as ordered, KL: 0 in "below 0.1", 0 in "0.1 to 0.3", 24 in "0.3 to 0.6", 1 in
"0.6 to 1", 0 in "at or above 1", 0 in "not ordered"; one minus the share: 0 in "below 0.1", 0 in "0.1 to
0.3", 14 in "0.3 to 0.6", 5 in "0.6 to 1", 0 in "at or above 1", 6 in "not ordered".
- `native` noise at 0.1: key 0.00073 [0.00041, 0.0016]; KL 0.0011 [0.00076, 0.0027]; top 0.99 [0.98, 1.00];
  share 0.84 [0.62, 1.00]; overlap 1.00 [0.56, 1.00]; 21/25, 7/25, 25/25.
- `native` noise at 0.3: key 0.0066 [0.0037, 0.015]; KL 0.026 [0.013, 0.12]; top 0.97 [0.93, 0.98]; share 0.62
  [0.44, 0.84]; overlap 0.78 [0.43, 1.00]; 25/25, 16/25, 25/25.
- `native` noise at 0.6: key 0.026 [0.015, 0.058]; KL 1.03 [0.30, 2.23]; top 0.73 [0.62, 0.89]; share 0.29
  [0.089, 0.46]; overlap 0.40 [0, 0.86]; 25/25, 23/25, 20/25.

**Reduced-size pass, `long`.** The same readings and counts, in the same order, under RANDOM's noise at each
reduced size. Handoffs by where REUSE falls against that handoff's own four noise arms, which share one draw
and among which equal arms count as ordered, KL: 0 in "below 0.1", 4 in "0.1 to 0.3", 31 in "0.3 to 0.6", 0 in
"0.6 to 1", 0 in "at or above 1", 0 in "not ordered"; one minus the share: 1 in "below 0.1", 5 in "0.1 to
0.3", 18 in "0.3 to 0.6", 4 in "0.6 to 1", 0 in "at or above 1", 7 in "not ordered".
- `long` noise at 0.1: key 0.0011 [0.00051, 0.0021]; KL 0.0026 [0.0016, 0.0046]; top 0.99 [0.98, 1.00]; share
  0.71 [0.35, 0.94]; overlap 0.83 [0.44, 1.00]; 33/35, 23/35, 34/35.
- `long` noise at 0.3: key 0.010 [0.0045, 0.019]; KL 0.086 [0.035, 0.26]; top 0.93 [0.88, 0.96]; share 0.41
  [0.28, 0.60]; overlap 0.60 [0.29, 0.89]; 35/35, 32/35, 33/35.
- `long` noise at 0.6: key 0.041 [0.018, 0.074]; KL 1.94 [0.83, 2.88]; top 0.59 [0.50, 0.77]; share 0.14
  [0.049, 0.27]; overlap 0.091 [0, 0.60]; 35/35, 35/35, 21/35.

**Status.** `[BASELINE]` Ran; numbers here. No hypothesis was registered, so no verdict is set.

### 0005 — 2026-11-30 — Run A, a third pass registered: REUSE with its most deviating matched tokens recomputed, placed on the noise ruler

prior-entries-sha256: c84662b9fb6234c3e86856caa2195d20a02ce8435926372de5ef299a2edb7aa0

**Why.** Under 0002 REUSE recomputes nothing. 0004 placed it on 0003's ruler: in `long` its KL falls between
its own noise arms at 0.3 and 0.6 on 31 of 35 handoffs and between 0.1 and 0.3 on 4. This pass reads where it
falls after a bounded repair, and what the repair does to the decode.

**What is added.** After a cell's two passes are complete, a third pass reads three arms, REPAIR-5,
REPAIR-10 and REPAIR-20 (`config/run-a-repair.toml`, `d23d4fc9e250a5b4fb788182decf622e026989e9a3fe703731e00b38ad308271`). For a handoff with n
matched tokens, d is REUSE's key deviation per matched token, averaged over layers and heads (0002's
reading). REPAIR-p takes the ⌈n × p / 100⌉ matched tokens with the largest d, ties going to the earlier
position in R, out of the matched set: the reader computes them in the order of R against the cache
assembled so far, as it computes every unmatched token, so a recomputed token reads reused states before it
and later tokens read the recomputed one. The other matched tokens keep REUSE's states. The ranking reads
the fresh states, so it is an oracle: no deployment has d without the fresh pass that reuse is meant to save.

Beside REPAIR-10, SELECT-RANDOM-10 recomputes the same number of matched tokens drawn uniformly without
replacement, seeded from the sum of the config seed, the handoff's 0-based place in the run order and
1000003. The two are stated side by side; no paired statistic is read.

**Readings, each against FRESH.** 0002's, with its fallback: the key deviation over all of M (a recomputed
token's key is read from the assembled cache and need not equal the fresh one), the predictions, the
continuation and the names. The first scored token is predicted from the prompt alone, so it is also read
apart: per arm, the KL at the first scored token, the mean KL over the tokens after it, and the number of
handoffs whose first predicted token is FRESH's; the same three for REUSE and for each noise arm, from the
two earlier passes' output. And 0003's placement: per handoff, for the mean KL and for one minus the common
share, where each arm falls against that handoff's own noise arms at 0.1, 0.3, 0.6 and 1, with 0003's labels
and its "not ordered" rule; per cell, the number of handoffs under each label.

**The decode, wording fixed now.** Per handoff a decode is kept if, read up to its first end-of-turn token,
it is identical to FRESH's. Per cell and arm the decode is "preserved" if it is kept on at least nine in
ten of the cell's handoffs, "not preserved" if on at most half, "partly preserved" otherwise. This is a
wording for a count and no threshold for accepting a cache. Beside it, always: the count kept under noise at
0.1 in 0004, and the placement of the common share.

**Controls; a failure stops the pass.** 0002's two first-handoff controls and its first-layer control,
again. On the first handoff, a repair with every matched token taken out: its logit error against FRESH
exactly 0 and its decode identical, since nothing is then reused. Each arm recomputes exactly its count of
matched tokens, and the run stores which. The summarizer refuses the pass unless each handoff's FRESH decode
is identical to both earlier passes', each earlier output file is the one its own report records, REUSE's
mean key deviation is within 0.1% of the two-arm run's, a REPAIR arm's stored tokens are the ranking of the
stored d, and SELECT-RANDOM-10's stored set has the registered size, lies in the matched rows and has no
repeat. Whether that set equals the draw made again from its seed is stated with the outcome and is not
required, since it depends on the numpy version.

**Expected, stated before the run.** In `long`, noise at 0.1 of the reuse error changes the decode on 33 of
35 handoffs, and every handoff's KL under REUSE is more than 27 times its own noise arm at 0.1. Outside
this record, on the same 35 handoffs and reader under a prompt with no chat wrapper, linear-ceiling's ledger
(entries 0061 and 0069 at `a82ff6e`, read 2026-11-30) reports the median KL falling from 0.1424 nats to 0.0676,
0.0481 and 0.0340 at these budgets. If each handoff's KL here fell by those median proportions, 9, 14 and 24
of the 35 would read between 0.1 and 0.3 at 5%, 10% and 20%, the rest between 0.3 and 0.6, and none below
0.1. So the expectation is: no arm brings any handoff's KL below its noise arm at 0.1; the decode reads "not
preserved" under every arm; the median common share lies between REUSE's 0.28 and the 0.71 of noise at 0.1.
No expectation is held for the first token: that record does not score it, and nothing read here says what
a repair does to it. It is the way the expectation on the decode could fail. Against that, in 0004's
summaries the decode under REUSE begins with FRESH's first token on 14 of the 35 and still differs on all 14.
If any of this is not so, that is what is reported.

Added after the probe below was read, and changing nothing above: that expectation is held for `long`,
whose 35 handoffs its figures come from. None is held for `native`.

**Readout, fixed now; descriptive.** Per cell and arm, 0002's medians with p10 and p90, the first-token
readings, the placement counts and the decode's wording. No threshold and no hypothesis row. `long` is read
first, `native` after it; the pass is reported for the cells where it completed, and 0004 stands unchanged.

**Code.** `run_a --run --repair`, and `--summarize --main --ruler`. `cache.repair_rows` chooses the tokens; a
repair arm is the assembly REUSE already uses, on the matched tokens that are left. The two-arm run and the
reduced-size pass keep their arms, controls, output fields and summaries: on a small random model and three
made-up handoffs, under the code at the commit that carries 0004 and under this code, every array of every
output file of both passes, each handoff's control readings, the run order and both summaries were identical.

**What is already known.** Nothing has run on a card under this entry. A probe of this pass, with the two
earlier passes made again beside it, read the one handoff 0002 names
(`20241025_composio_swekit/django__django-11066_traj#36`, 3,622 matched tokens) on a CPU under transformers
5.18.0; the run is pinned to 5.17.0. That handoff is in `native`; `long` excludes it, so it is not one of
the 35 the expectation is about. It stays in its cell, as in 0002. Its controls passed: the fresh repeat
exact, the prefix copy at 1.8e-4, the first-layer key at 1.5e-12, and the repair of every matched token with
logit error 0 and an identical decode. REUSE read a mean KL of 0.24, a KL of 3.1 at the first scored token
with a first token that is not FRESH's, and a common share of 0.36. REPAIR-5, REPAIR-10 and REPAIR-20 read
mean KLs of 0.18, 0.17 and 0.14; at the first scored token 0.0038, 0.0031 and 0.0035, with FRESH's first
token under each; common shares of 0.72, 0.74 and 0.56; a key deviation over M of 0.86, 0.75 and 0.57 of
REUSE's; no decode identical, the first difference at position 41, 59 and 17. SELECT-RANDOM-10 read a mean KL
of 0.24, 4.6 at the first scored token with a first token that is not FRESH's, and a common share of 0.43.
That handoff's noise arms at 0.1, 0.3 and 0.6 read mean KLs of 0.0020, 0.033 and 2.1 and common shares of
0.56, 0.58 and 0.18, so every arm's KL falls between 0.3 and 0.6 and the common share is not ordered.
Setting these figures beside the expectation above, which was written before this probe and is not changed
by it, is a comparison across cells and not a draw from the set the expectation is about. Against it: the
mean KL fell to 0.77, 0.72 and 0.60 of REUSE's, far less than the proportions the expectation borrows (0.47,
0.34 and 0.24); and the common share under all three budgets (0.7238, 0.7381 and 0.5622) is above this
handoff's own noise arm at 0.1 (0.5584), where the expectation places `long`'s median between REUSE's and
that arm's. With it: no arm's KL is below the
noise arm at 0.1, and no decode is identical. The first token, for which no expectation is held, is where
the ranked repair acted most: its KL fell by a factor of more than 800 at every budget, and it did not fall
under the random selection.

**Timed first, a rule fixed now.** In a cell, the first handoff of the run order (the largest sender) is
read alone and its wall time t is taken, from the driver's start to its return for that handoff. The
projected time for the cell is t × (the sum of S + R tokens over the handoffs of the cell's run order, its
included handoffs) / (that handoff's S + R tokens), from the prepared manifest; it is expected to overstate
(model load and the first-handoff controls fall in t), not guaranteed. At most 8 hours projected: the pass
continues as started. Above that and at most 11 hours: it is started again under
`config/run-a-repair-ranked.toml` (`04559d0c01706b3239f5008d59ed9059f3dd10327bf729b65be74e70a7877abc`),
the same file with no random budget, and SELECT-RANDOM-10 is not read. Above 11 hours the pass does not
start in that cell, and the outcome says so. Both thresholds are read on this one projection.

**Order and stop.** As 0002. For this pass its "out-of-memory error" is an error that ends the driver or
fails a handoff. A warning from the allocator that it freed memory and retried, after which the handoff is
scored with every control passing, is not one; the number of such warnings in the log is stated with the
outcome.

**Status.** `[STRETCH]` Designed, not run.

### 0006 — 2026-11-30 — Run A, the repair pass read in long: the outcome of 0005

prior-entries-sha256: 26a7d260f1623dec688194d838a28cf11bc78ba8bcd9b35d53610fa5f4c4b192

**What ran.** The code at `93409e332209`, the commit that carries 0005, on one NVIDIA H100 80GB HBM3 under
torch 2.14.1+cu130, transformers 5.17.0 and numpy 2.5.5: `long` scored 35 of 35 handoffs under REPAIR-5,
REPAIR-10, REPAIR-20 and SELECT-RANDOM-10. Timed first: the first handoff took 1063 seconds, which projects
6.17 hours for the cell against limits of 8 and 11, so the pass continued as started. By the card's status log
the stages that read handoffs took 3.96 hours. Every reading here is from `run_a --summarize --main --ruler`
over the pulled output (`SHA256SUMS` `9c95b09781ac24ae`) and 0004's, recomputed on a second machine under
numpy 2.5.2, except the first-layer maximum, the timed-first figures, the count of allocator warnings and the
hours taken, which are read from the run's report and logs as written on the card. The status log, which gives
the hours, is not under the pull's checksum list. The recomputed summary equals the card's own apart from the
numpy version it records. The card's summary is in this repository under `summaries/run-a-repair/` with the
pull's `SHA256SUMS`, which also lists the raw output, and is identified by the digest in it: `out-long-repair`
`38b347be98880ea0`. The raw output is not in this repository. The run log holds 25 allocator warnings; every
handoff was scored with its controls passing, so none is a stop under 0005. `native` was not run under this
entry; for it 0005 stands as registered, not run.

**Controls.** None failed. On the first handoff: the fresh repeat 0 with an identical decode, the prefix copy
1.5e-4, and the repair of every matched token with logit error 0 and an identical decode. Over the 35 handoffs
the first-layer key is at most 2.4e-11. The summarizer's checks of 0005 passed on every handoff.
SELECT-RANDOM-10's stored set equals the draw made again on the second machine on 35 of 35 handoffs.

**Readings against FRESH.** Median [p10, p90] over handoffs of the mean key deviation over M (key), the mean
KL per token (KL), the KL at the first scored token (first), the mean KL over the tokens after it (rest),
top-token agreement (top), the common share (share) and the named-set overlap (overlap); then handoffs whose
first predicted token is FRESH's, whose decode changed, whose decode is kept, whose named set changed, and
whose decode ended within 384 tokens.
- REPAIR-5: key 0.094 [0.039, 0.19]; KL 0.094 [0.044, 0.28]; first 0.038 [0.00054, 0.52]; rest 0.093 [0.044,
  0.28]; top 0.93 [0.88, 0.96]; share 0.44 [0.33, 0.59]; overlap 0.60 [0.38, 1.00]; 33/35, 35/35, 0/35, 31/35,
  32/35.
- REPAIR-10: key 0.084 [0.034, 0.17]; KL 0.079 [0.031, 0.26]; first 0.054 [0.00040, 0.42]; rest 0.079 [0.030,
  0.26]; top 0.94 [0.89, 0.96]; share 0.46 [0.31, 0.66]; overlap 0.60 [0.40, 1.00]; 31/35, 35/35, 0/35, 31/35,
  32/35.
- REPAIR-20: key 0.068 [0.027, 0.14]; KL 0.059 [0.022, 0.24]; first 0.010 [0.00015, 0.13]; rest 0.059 [0.022,
  0.25]; top 0.95 [0.89, 0.97]; share 0.46 [0.32, 0.64]; overlap 0.60 [0.33, 1.00]; 34/35, 35/35, 0/35, 30/35,
  33/35.
- SELECT-RANDOM-10: key 0.11 [0.049, 0.20]; KL 0.26 [0.15, 0.41]; first 2.60 [0.054, 11.35]; rest 0.23 [0.14,
  0.38]; top 0.90 [0.85, 0.93]; share 0.26 [0.16, 0.37]; overlap 0.46 [0.18, 0.71]; 15/35, 35/35, 0/35, 34/35,
  16/35.
- FRESH's decode was degenerate on 0 of 35 handoffs, so the names readings are reported; it ended within 384
  tokens on 33 of 35. Left in the summary file, per arm: the key deviation's p90 and maximum, the agreement
  over the first 32 tokens, the position of the first differing token, and grounding.
- Beside them, from the two earlier passes' output on the same handoffs, with the first token's count and the
  decode kept (their top-token agreement, overlap and other counts are in 0004), REUSE: key 0.11 [0.051,
  0.21]; KL 0.30 [0.17, 0.44]; first 2.91 [0.071, 11.89]; rest 0.25 [0.17, 0.41]; share 0.28 [0.15, 0.38];
  14/35, 0/35.
- Noise at 0.1: key 0.0011 [0.00051, 0.0021]; KL 0.0026 [0.0016, 0.0046]; first 0.0024 [2.9e-05, 0.11]; rest
  0.0026 [0.0016, 0.0034]; share 0.71 [0.35, 0.94]; 32/35, 2/35.
- Noise at 0.3: key 0.010 [0.0045, 0.019]; KL 0.086 [0.035, 0.26]; first 0.15 [0.0012, 2.60]; rest 0.080
  [0.031, 0.22]; share 0.41 [0.28, 0.60]; 26/35, 0/35.
- Noise at 0.6: key 0.041 [0.018, 0.074]; KL 1.94 [0.83, 2.88]; first 10.14 [3.57, 16.45]; rest 1.92 [0.79,
  2.83]; share 0.14 [0.049, 0.27]; 1/35, 0/35.
- RANDOM: key 0.11 [0.051, 0.21]; KL 11.11 [9.54, 13.28]; first 7.42 [1.84, 14.11]; rest 11.13 [9.56, 13.30];
  share 0.052 [0.026, 0.076]; 3/35, 0/35.
- REPAIR-10 and SELECT-RANDOM-10 side by side, as 0005 states them, with no paired statistic: a median KL of
  0.079 and 0.26; FRESH's first token on 31 and 15 of 35 handoffs.

**Placement on 0003's ruler.** Handoffs under each label, in the order below 0.1, 0.1 to 0.3, 0.3 to 0.6, 0.6
to 1, at or above 1, not ordered. REPAIR-5: mean KL 0, 11, 24, 0, 0, 0; one minus the common share 3, 14, 11,
0, 0, 7. REPAIR-10: mean KL 0, 18, 17, 0, 0, 0; one minus the common share 4, 14, 10, 0, 0, 7. REPAIR-20: mean
KL 0, 22, 13, 0, 0, 0; one minus the common share 5, 13, 10, 0, 0, 7. SELECT-RANDOM-10: mean KL 0, 5, 30, 0,
0, 0; one minus the common share 0, 4, 21, 3, 0, 7.

**The decode.** Under REPAIR-5 it is kept on 0 of 35 handoffs: "not preserved". Under REPAIR-10 it is kept on
0 of 35 handoffs: "not preserved". Under REPAIR-20 it is kept on 0 of 35 handoffs: "not preserved". Under
SELECT-RANDOM-10 it is kept on 0 of 35 handoffs: "not preserved". Beside it: under noise at 0.1 it is kept on
2 of 35, and under REUSE on 0.

**Against 0005's expectation, sentence by sentence.** 0005 writes "no arm" and "every arm" and derives its
figures for the three budgets; each sentence is read here for REPAIR-5, REPAIR-10 and REPAIR-20, and
SELECT-RANDOM-10 is stated beside it. The KL below the noise arm at 0.1: on 0, 0 and 0 of 35 handoffs under
the three budgets; the expectation was none, and it held; under SELECT-RANDOM-10, 0 of 35. The decode: "not
preserved", "not preserved" and "not preserved"; the expectation was "not preserved", and it held; under
SELECT-RANDOM-10, "not preserved". The median common share, 0.44, 0.46 and 0.46, against REUSE's 0.28 and the
0.71 of noise at 0.1: the expectation placed it between them, and it held; under SELECT-RANDOM-10 it is 0.26,
below REUSE's 0.28, so the sentence does not hold for it if it is read to cover the random selection. The
proportions borrowed there would have placed 9, 14 and 24 of 35 between 0.1 and 0.3; the pass reads 11, 18 and
22 of 35 there. The first token, for which no expectation was held: FRESH's under REUSE on 14 of 35 handoffs,
and on 33, 31, 34 and 15 under REPAIR-5, REPAIR-10, REPAIR-20 and SELECT-RANDOM-10; the median KL at that
token is 2.91 under REUSE and 0.038, 0.054, 0.010 and 2.60 under those arms.

**Post hoc, not registered.** Four readings set down after output was read, with no claim beyond them. Chosen
when 11 of the 35 handoffs had been read: from the summary's per-handoff rows, each arm's mean KL over REUSE's
on the same handoff, REPAIR-5 median 0.37, above 1 on 1 of 35; REPAIR-10 median 0.31, above 1 on 1 of 35;
REPAIR-20 median 0.24, above 1 on 1 of 35; SELECT-RANDOM-10 median 0.90, above 1 on 1 of 35. Chosen after all
35 were read: on `20241016_composio_swekit/astropy__astropy-13236_traj#126` every ranked budget reads above
REUSE, 0.24, 0.25 and 0.24 against 0.21, and 0.20 under SELECT-RANDOM-10. Chosen after all 35 were read:
across REPAIR-5, REPAIR-10 and REPAIR-20 the median common share reads 0.44, 0.46 and 0.46 while the median KL
reads 0.094, 0.079 and 0.059. Chosen after all 35 were read: beside REPAIR-5's KL of 0.094 and share of 0.44,
the cell's noise arm at 0.3 reads 0.086 and 0.41.

**Status.** `[BASELINE]` Ran in `long`; numbers here. No hypothesis was registered, so no verdict is set. 0004
stands unchanged.

### 0007 — 2026-11-30 — Run A, the repair pass read in native: the outcome of 0005 in that cell

prior-entries-sha256: 87698f1c5c5162506004beb4a6dc351bec21fb8a77abd98f6cb053ee0109388e

**What ran.** The code at `93409e332209`, the commit that carries 0005, on one NVIDIA H100 80GB HBM3 under
torch 2.14.1+cu130, transformers 5.17.0 and numpy 2.5.5: `native` scored 25 of 25 handoffs under REPAIR-5,
REPAIR-10, REPAIR-20 and SELECT-RANDOM-10. Timed first: the first handoff took 724 seconds, which projects
3.63 hours for the cell against limits of 8 and 11, so the pass continued as started. By the card's status log
the stages that read handoffs took 2.27 hours. Every reading here is from `run_a --summarize --main --ruler`
over the pulled output (`SHA256SUMS` `38ddec5ff60bf3cd`) and 0004's, recomputed on a second machine under
numpy 2.5.2, except the first-layer maximum, the timed-first figures, the count of allocator warnings and the
hours taken, which are read from the run's report and logs as written on the card. The status log, which gives
the hours, is not under the pull's checksum list. The recomputed summary equals the card's own apart from the
numpy version it records. The card's summary is in this repository under `summaries/run-a-repair-native/` with
the pull's `SHA256SUMS`, which also lists the raw output, and is identified by the digest in it:
`out-native-repair` `0eb60afcab6f61bc`. The raw output is not in this repository. The run log holds 0
allocator warnings; every handoff was scored with its controls passing, so none is a stop under 0005. 0006
reports `long`. One of these handoffs, `20241025_composio_swekit/django__django-11066_traj#36`, was read by
0005's probe before the run; it stays in its cell, as 0002 and 0005 say.

**Controls.** None failed. On the first handoff: the fresh repeat 0 with an identical decode, the prefix copy
1.0e-4, and the repair of every matched token with logit error 0 and an identical decode. Over the 25 handoffs
the first-layer key is at most 2.7e-11. The summarizer's checks of 0005 passed on every handoff.
SELECT-RANDOM-10's stored set equals the draw made again on the second machine on 25 of 25 handoffs.

**Readings against FRESH.** Median [p10, p90] over handoffs of the mean key deviation over M (key), the mean
KL per token (KL), the KL at the first scored token (first), the mean KL over the tokens after it (rest),
top-token agreement (top), the common share (share) and the named-set overlap (overlap); then handoffs whose
first predicted token is FRESH's, whose decode changed, whose decode is kept, whose named set changed, and
whose decode ended within 384 tokens.
- REPAIR-5: key 0.054 [0.027, 0.14]; KL 0.079 [0.041, 0.18]; first 0.0097 [0.00015, 0.18]; rest 0.080 [0.042,
  0.18]; top 0.94 [0.91, 0.96]; share 0.55 [0.45, 0.68]; overlap 0.71 [0.50, 1.00]; 24/25, 25/25, 0/25, 19/25,
  25/25.
- REPAIR-10: key 0.044 [0.021, 0.12]; KL 0.053 [0.017, 0.17]; first 0.0016 [3.4e-05, 0.17]; rest 0.053 [0.017,
  0.17]; top 0.95 [0.91, 0.97]; share 0.57 [0.39, 0.74]; overlap 0.67 [0.50, 1.00]; 25/25, 25/25, 0/25, 20/25,
  25/25.
- REPAIR-20: key 0.028 [0.012, 0.093]; KL 0.026 [0.0079, 0.10]; first 0.00073 [1.9e-05, 0.019]; rest 0.026
  [0.0079, 0.10]; top 0.96 [0.92, 0.99]; share 0.62 [0.47, 0.79]; overlap 0.71 [0.50, 1.00]; 25/25, 25/25,
  0/25, 19/25, 25/25.
- SELECT-RANDOM-10: key 0.070 [0.040, 0.16]; KL 0.21 [0.14, 0.33]; first 2.82 [0.024, 11.47]; rest 0.19 [0.13,
  0.30]; top 0.91 [0.88, 0.94]; share 0.37 [0.29, 0.56]; overlap 0.60 [0.33, 1.00]; 8/25, 25/25, 0/25, 22/25,
  21/25.
- FRESH's decode was degenerate on 0 of 25 handoffs, so the names readings are reported; it ended within 384
  tokens on 25 of 25. Left in the summary file, per arm: the key deviation's p90 and maximum, the agreement
  over the first 32 tokens, the position of the first differing token, and grounding.
- Beside them, from the two earlier passes' output on the same handoffs, with the first token's count and the
  decode kept (their top-token agreement, overlap and other counts are in 0004), REUSE: key 0.073 [0.041,
  0.16]; KL 0.24 [0.15, 0.37]; first 4.42 [0.031, 12.07]; rest 0.21 [0.14, 0.36]; share 0.33 [0.26, 0.54];
  6/25, 0/25.
- Noise at 0.1: key 0.00073 [0.00041, 0.0016]; KL 0.0011 [0.00076, 0.0027]; first 0.00043 [4.3e-06, 0.032];
  rest 0.0011 [0.00075, 0.0026]; share 0.84 [0.62, 1.00]; 25/25, 4/25.
- Noise at 0.3: key 0.0066 [0.0037, 0.015]; KL 0.026 [0.013, 0.12]; first 0.016 [0.00025, 0.60]; rest 0.024
  [0.013, 0.12]; share 0.62 [0.44, 0.84]; 24/25, 0/25.
- Noise at 0.6: key 0.026 [0.015, 0.058]; KL 1.03 [0.30, 2.23]; first 5.38 [0.023, 20.14]; rest 0.97 [0.27,
  2.17]; share 0.29 [0.089, 0.46]; 8/25, 0/25.
- RANDOM: key 0.073 [0.041, 0.16]; KL 9.59 [5.01, 12.51]; first 10.06 [4.53, 17.98]; rest 9.61 [5.00, 12.53];
  share 0.039 [0.010, 0.055]; 0/25, 0/25.
- REPAIR-10 and SELECT-RANDOM-10 side by side, as 0005 states them, with no paired statistic: a median KL of
  0.053 and 0.21; FRESH's first token on 25 and 8 of 25 handoffs.

**Placement on 0003's ruler.** Handoffs under each label, in the order below 0.1, 0.1 to 0.3, 0.3 to 0.6, 0.6
to 1, at or above 1, not ordered. REPAIR-5: mean KL 0, 3, 22, 0, 0, 0; one minus the common share 1, 8, 10, 0,
0, 6. REPAIR-10: mean KL 0, 4, 21, 0, 0, 0; one minus the common share 2, 7, 10, 0, 0, 6. REPAIR-20: mean KL
0, 15, 10, 0, 0, 0; one minus the common share 1, 10, 8, 0, 0, 6. SELECT-RANDOM-10: mean KL 0, 0, 24, 1, 0, 0;
one minus the common share 0, 0, 15, 4, 0, 6.

**The decode.** Under REPAIR-5 it is kept on 0 of 25 handoffs: "not preserved". Under REPAIR-10 it is kept on
0 of 25 handoffs: "not preserved". Under REPAIR-20 it is kept on 0 of 25 handoffs: "not preserved". Under
SELECT-RANDOM-10 it is kept on 0 of 25 handoffs: "not preserved". Beside it: under noise at 0.1 it is kept on
4 of 25, and under REUSE on 0.

**Expectation.** 0005 holds none for `native`, so no sentence is set against these readings.

**Post hoc, not registered.** One reading set down after output was read, with no claim beyond it. Chosen on
2026-11-30 after all 25 were read: the label "below 0.1" for one minus the common share falls on 2 handoffs:
on `20241016_composio_swekit/astropy__astropy-14508_traj#62` the noise arm at 0.1 shares 0.45 with FRESH and
REPAIR-5, REPAIR-10 and REPAIR-20 share 0.64, 0.62 and 0.70; on
`20241025_composio_swekit/astropy__astropy-7671_traj#76` the noise arm at 0.1 shares 0.63 with FRESH and
REPAIR-10 shares 0.66. Over the cell that noise arm's median share is 0.84.

**Status.** `[BASELINE]` Ran in `native`; numbers here. No hypothesis was registered, so no verdict is set.
0004 and 0006 stand unchanged.

### 0008 — 2026-11-30 — Run A, two more passes registered: the prompt with no chat wrapper, and the keys and the values of REUSE read apart

prior-entries-sha256: 63ea089f5a9e8b1b242db173ae7e01d0cad65f84bc3a4adcaf20fe35f7bd6605

**Why.** Two things 0004 to 0007 leave open. First: in `long`, REUSE's median KL is 0.30 nats, and 0.25 over
tokens 2 to 256 of the recorded response (0006's row for REUSE). Outside this record, on the same 35 handoffs
and reader, linear-ceiling's ledger (entries 0049 and 0069 at `a82ff6e`, read 2026-11-30) reports 0.1424 over
those tokens, under a prompt that is R with no chat wrapper. Second: REUSE replaces the matched tokens' keys
and values together, so its readings do not say which of the two moves the output, and a check on the keys
reads only the keys. Each is read by its own pass below; neither changes 0002 to 0007.

**No wrapper: what is added.** Two cells, `long-raw` and `native-raw` (`config/run-a-raw.toml`,
`ad24e44312ad7f2588cd92fc7faa7b14c65a5cf66df745d6dc144a761109bf49`): the handoffs, S, the matched tokens and
the recorded response of `long` and `native`, with R itself as the prompt. They are made from those cells'
prepared inputs by taking away the template's 3 tokens before R and 9 after it; every other setting is
`config/run-a.toml`'s. The prompt then ends on a matched token on 32 of `long-raw`'s 35 handoffs and on 25 of
`native-raw`'s 25. That token is copied like any other matched token, the reader is given the first token of
the recorded response, and tokens 2 to 256 are scored, teacher-forced. Arms: REUSE and RANDOM as in 0002, each
against FRESH. No decode and no names are read: a prompt with no wrapper opens no reply.

**No wrapper: what it can show.** For `long-raw` the prepared inputs are that record's inputs: the sender, the
receiver, the matched pairs in order and the recorded response are identical on 35 of 35 (387,508 pairs),
compared on 2026-11-30 with the public dataset of that record's repair run, which its README lists for entries
0061, 0067 and 0069. The assembly is that record's as well (**Code**). So the cell reads two things: whether
this code and runtime reproduce 0.1424 with no wrapper, and, by difference from 0004's run on the same tokens,
what the template's 12 tokens do. No outside figure exists for `native-raw`.

**No wrapper: readings.** 0002's key deviation; on tokens 2 to 256, the KL per token and whether the top token
agrees; under FRESH, per token, the entropy of its distribution and the probability of its top token. Per
handoff, the ratio of REUSE's mean KL to its mean KL over the same tokens in the two-arm run of the wrapped
cell, from that run's output. For `long-raw`, per handoff, the ratio of REUSE's mean KL to that record's mean
KL on the same handoff and tokens (8,908 in all): its 35 means are in the config, computed from its per-token
files, which are identical by sha256 to those of the public dataset named above.

**No wrapper: controls; a failure stops the cell.** 0002's, each read on tokens 2 to 256: on the first handoff
the fresh repeat exact and the prefix copy within 0.005; on every handoff REUSE's first-layer key deviation at
most 1e-6 and RANDOM within 0.1% of REUSE on the key deviation. The summarizer refuses a cell unless each
handoff's S, matched tokens and recorded response are those of the wrapped cell's prepared input, its prompt
is that cell's prompt without the template, and the two-arm output it is set beside is the one that run's
report records; it refuses `long-raw` if w is not above the outside figure. In a cell's reduced form, REUSE
alone, the control on RANDOM is not read.

**No wrapper: wording, fixed now, for `long-raw`.** With w the median over handoffs of REUSE's mean KL on
tokens 2 to 256 in the two-arm run, r the same median here, and g = (w - r) / (w - 0.1424): the wrapper
"accounts for the gap" if g is at least 0.8, "accounts for part of the gap" if g is at least 0.2 and under
0.8, "does not account for the gap" if g is under 0.2. Beside it, always: r, w, the number of handoffs where
this cell reads lower than the two-arm run, the median ratio to it, and the ratio to that record per handoff:
its median, minimum and maximum, and the number of handoffs within 10% of 1. That last reading is descriptive
and carries no threshold. The 0.1424 is that record's published median. For `native-raw` the readout is the
ratio to the two-arm run only.

**No wrapper: expected, stated before the run.** In `long-raw`, r is expected within 0.13 to 0.16, so the
wrapper accounts for the gap. The reason: the inputs and the assembly are that record's, and the receivers of
the two runs here differ only by the template's 12 tokens. If r is above 0.1645, where that wording ends,
something other than the template differs between the two records, in the code's relocation or assembly or in
the runtime, and that is what is reported. If r is outside 0.13 to 0.16 the expectation did not hold, and that
is what is reported, whichever wording r falls under. None is held for `native-raw`.

**Keys and values: what is added.** After a cell's two-arm run is complete, a pass reads two arms on the same
handoffs (`config/run-a-halves.toml`, `e6b25c5ca20a16fbe8f27b3b5574de251f7457d5084b308fcc4de231e7784cb8`).
KEYS: REUSE's keys for M, moved as in 0002, with FRESH's values for M. VALUES: FRESH's keys for M with REUSE's
values for M. In both, every other token of R is computed against the cache so assembled, as under REUSE.
REUSE itself is assembled again and read teacher-forced, with no decode, so that its predictions stand beside
the two arms'.

**Keys and values: readings, each against FRESH.** 0002's, with its fallback. The value deviation, defined as
0002 defines the key deviation but with no position to remove: per matched token, the squared distance between
an arm's value and the fresh value, over that layer and head's mean squared distance of a fresh matched value
from the matched-set mean; averaged over layers and heads. Under FRESH, per scored token, the entropy of its
distribution and the probability of its top token. The first scored token apart from the rest, as in 0005. Per
handoff, a = the mean KL under KEYS over the mean KL under REUSE made again, and b = the same for VALUES;
these are readings and carry no wording.

**Keys and values: shares.** Per scored token, with p FRESH's distribution and d_X = log q_X - log p for arm
X, c(X, Y) is the covariance under p of d_X and d_Y. Per handoff, K = the sum over scored tokens of c(KEYS,
REUSE) over the sum of c(REUSE, REUSE), V the same for VALUES, and 1 - K - V is what the two halves do only
together. The three sum to one by construction. They are shares of the variance of REUSE's shift under FRESH;
that sum is twice the summed KL only for small shifts, so the sum of c(REUSE, REUSE) over twice the summed KL
is stated beside them. The same three for the first scored token alone and for the tokens after it.

**Keys and values: controls; a failure stops the pass.** 0002's two first-handoff controls. On every handoff,
before any output is read: REUSE's first-layer key deviation at most 1e-6; KEYS reads REUSE's key deviation
and a value deviation of exactly 0; VALUES reads a key deviation of exactly 0 and REUSE's value deviation. The
summarizer refuses the pass unless each handoff's FRESH decode is identical to the two-arm run's, and REUSE's
mean key deviation and its mean KL made again are each within 0.1% of that run's; it refuses the shares on a
span of tokens where REUSE's shift has no variance.

**Keys and values: wording, fixed now.** Per cell, from the medians over handoffs of K and V: "the keys carry
it" if K is at least 0.7 and V is under 0.7; "the values carry it" if V is at least 0.7 and K is under 0.7;
"each alone carries it" if both are at least 0.7, where the remainder is negative; "split" if both are under
0.7. K, V, the remainder and the sum beside them are always stated. The medians are taken quantity by
quantity, so the three medians need not sum to one. The same for the first scored token and for the tokens
after it. Between the value deviation under REUSE and its mean KL, 0002's rank correlation with its interval
and its wording.

**Keys and values: expected, stated before the run.** None is held, in either cell. A key and a value are two
projections of the same state, and RANDOM's reading says only that REUSE's error is far from isotropic, not in
which half.

**Readout, fixed now; descriptive.** No wrapper: per cell and arm, medians with p10 and p90 of the readings;
FRESH's entropy and top-token probability, beside the same two under the wrapped prompt from the
keys-and-values pass where it completed; the wording and the ratios above. Keys and values: per cell and arm,
0002's medians with p10 and p90, the value deviation, a and b, the shares, the first-token readings and the
wording above. No threshold on a cache and no hypothesis row. 0004, 0006 and 0007 stand unchanged.

**Code.** `run_a --prepare --wrapped`, `--run [--reuse-only]` and `--summarize --wrapped --main` for a cell
with no wrapper; `--run --halves` and `--summarize --main` for the keys-and-values pass. With no wrapper the
assembly is the one linear-ceiling's code at `a82ff6e` performs (`tools/cache_behavior/core.py`, read
2026-11-30): the prompt's last token is copied when it is matched and nothing is recomputed there, the first
token of the response is fed and not scored, and the relocation, the runs of matched tokens, the chunks of 256
and 16, the float32 reader and its position scaling are the same. For REUSE two differences remain between
that record's run and this cell: the torch version this run is held to, Run A's 2.14.1, against 2.14.0, and
the card. RANDOM is drawn from another seed here, the run order after the first handoff differs, and the
prefix-copy control differs in its bound and length; none of these touches REUSE. The earlier passes keep
their arms, controls, output fields and summaries: on a small random model and three made-up handoffs, under
the code at the commit that carries 0007 and under this code, every array of every output file of the two-arm
run, the reduced-size pass and the repair pass, each handoff's control readings, the run order and the three
summaries were identical; and the six published summaries, recomputed under this code from the pulled output,
equal the published ones in every value.

**What is already known.** Nothing has run on a card under this entry. Neither pass has read the reader: the
code has run only on the small random model above. Nothing here is a blind prediction: both records' readings
under their own prompts, per handoff and per token, were known when the expectation was written.

**Timed first, a rule fixed now.** 0005's rule, per cell: the first handoff of the run order is read alone,
and the projected time for the cell is its wall time × (the sum of S + R tokens over the cell's included
handoffs) / (that handoff's S + R tokens). `long-raw`: at most 5 hours projected, the cell runs as registered;
above that and at most 7, REUSE is read alone; above that the cell does not start. `native-raw`: 3.5 and 5.
Keys and values in `long`: at most 6.5 hours projected, as registered; above that and at most 9, it is started
again under `config/run-a-halves-teacher-forced.toml`
(`a56bb1f0136b134619f334e795eee8667a4deb554cbf1dcea6536577ce998c45`), the same pass with no decode under the
two arms; above that it does not start. In `native`: 4 and 5.5. Each pair of thresholds is read on that cell's
one projection.

**Order and stop.** `long-raw`, then keys and values in `long`, then `native-raw`, then keys and values in
`native`. A cell that does not start or does not complete is reported as not run, and the others stand.
Otherwise as 0002, with 0005's reading of an out-of-memory error and of an allocator warning.

**Status.** `[STRETCH]` Designed, not run.

### 0009 — 2026-12-01 — Run A read with no chat wrapper, and the keys and the values of REUSE read apart: the outcome of 0008

prior-entries-sha256: 8244026f421011f73aee0b7c357eba4ffa1c5a12149e3a7c064eceae4c1ce47a

**What ran.** The code at `9733fcaa53ab`, the commit that carries 0008, on one NVIDIA H100 80GB HBM3 under
torch 2.14.1+cu130 and transformers 5.17.0. `long-raw` scored 35 of 35 handoffs as registered: its first
handoff took 309 seconds, which projects 1.79 hours against limits of 5 and 7, and the stages that read
handoffs took 1.23 hours. Keys and values in `long` scored 35 of 35 handoffs as registered: its first handoff
took 488 seconds, which projects 2.83 hours against limits of 6.5 and 9, and the stages that read handoffs
took 2.00 hours. `native-raw` scored 25 of 25 handoffs as registered: its first handoff took 129 seconds,
which projects 0.65 hours against limits of 3.5 and 5, and the stages that read handoffs took 0.36 hours. Keys
and values in `native` scored 25 of 25 handoffs as registered: its first handoff took 233 seconds, which
projects 1.17 hours against limits of 4 and 5.5, and the stages that read handoffs took 0.62 hours. The units
ran in 0008's order. Every reading here is from `run_a --summarize` over the pulled output (`SHA256SUMS`
`e275a5968f3b31e3`) and 0004's, recomputed on a second machine, with these exceptions. The timed-first
figures, the counts of allocator warnings and the hours taken are read from the logs as written on the card;
the status log, which gives the hours, is not under the pull's checksum list. The control readings per handoff
(the first-layer key maxima, RANDOM over REUSE on the key deviation, the exact readings of the two halves) are
read from the runs' reports as written on the card. The variance over twice the KL at the first scored token
and on the tokens after it is computed apart from the summarizer, from the same output arrays. Each recomputed
summary equals the card's own. The card's summaries are in this repository under
`summaries/run-a-raw-and-halves/` with the pull's `SHA256SUMS`, which also lists the raw output, and are
identified by the digests in it: `out-long-raw` `dcba77e431e6118e`, `out-long-halves` `4bbe466b97452803`,
`out-native-raw` `25e16ab62b804eed`, `out-native-halves` `55340e7a77f0a9ea`. The raw output is not in this
repository. Allocator warnings in the run logs: 25 in `out-long-raw`, 25 in `out-long-halves`, 0 in
`out-native-raw`, 0 in `out-native-halves`; every handoff was scored with its controls passing, so none is a
stop under 0005, which reads a warning that the allocator freed memory and retried as no stop.

**Controls.** None failed. `out-long-raw`: on the first handoff the fresh repeat 0 and the prefix copy 2.5e-4;
over its handoffs the first-layer key at most 2.4e-11 and RANDOM over REUSE on the key deviation within 2.0e-9
of 1. `out-long-halves`: on the first handoff the fresh repeat 0 with an identical decode and the prefix copy
1.5e-4; over its handoffs the first-layer key at most 2.4e-11; on every handoff KEYS read REUSE's key
deviation and a value deviation of 0, and VALUES the reverse, exactly. `out-native-raw`: on the first handoff
the fresh repeat 0 and the prefix copy 8.6e-5; over its handoffs the first-layer key at most 1.9e-11 and
RANDOM over REUSE on the key deviation within 2.0e-9 of 1. `out-native-halves`: on the first handoff the fresh
repeat 0 with an identical decode and the prefix copy 1.0e-4; over its handoffs the first-layer key at most
2.8e-11; on every handoff KEYS read REUSE's key deviation and a value deviation of 0, and VALUES the reverse,
exactly. The summarizer's checks of 0008 passed on every handoff.

**No wrapper, `long-raw`.** The prompt ends on a matched token on 32 of 35 handoffs. Median [p10, p90] over
handoffs of the mean key deviation over the matched tokens of the prompt (key) and, on tokens 2 to 256 of the
recorded response, of the mean KL per token (KL) and of top-token agreement (top). REUSE: key 0.11 [0.049,
0.20]; KL 0.14 [0.080, 0.19]; top 0.90 [0.85, 0.92]. RANDOM: key 0.11 [0.049, 0.20]; KL 11.40 [9.20, 13.19];
top 0.039 [0.020, 0.10]. FRESH, the mean over the scored tokens of its entropy and of its top-token
probability: 0.50 [0.40, 0.63] nats and 0.84 [0.80, 0.87]. Against the two-arm run of `long` on the same
tokens: REUSE's mean KL there 0.25 [0.17, 0.41]; this cell reads lower on 35 of 35 handoffs; the ratio per
handoff 0.53 [0.36, 0.67]. With w = 0.253031, r = 0.142436 and 0.1424 published, g = 0.9997: the wrapper
"accounts for the gap". The ratio to that record per handoff: median 1.000001, minimum 0.999991, maximum
1.000012; within 10% of 1 on 35 of 35.

**No wrapper, `native-raw`.** The prompt ends on a matched token on 25 of 25 handoffs. Median [p10, p90] over
handoffs of the mean key deviation over the matched tokens of the prompt (key) and, on tokens 2 to 256 of the
recorded response, of the mean KL per token (KL) and of top-token agreement (top). REUSE: key 0.068 [0.038,
0.16]; KL 0.11 [0.066, 0.15]; top 0.91 [0.87, 0.94]. RANDOM: key 0.068 [0.038, 0.16]; KL 9.67 [5.44, 12.16];
top 0.15 [0.098, 0.25]. FRESH, the mean over the scored tokens of its entropy and of its top-token
probability: 0.45 [0.36, 0.56] nats and 0.85 [0.82, 0.89]. Against the two-arm run of `native` on the same
tokens: REUSE's mean KL there 0.21 [0.14, 0.36]; this cell reads lower on 25 of 25 handoffs; the ratio per
handoff 0.45 [0.37, 0.80].

**Keys and values, `long`.** Median [p10, p90] over handoffs, each against FRESH. The key and value deviations
(key, value) are means over the matched tokens of the prompt; the KL, top, first, rest and over-REUSE readings
are over the scored tokens, the first 256 of the recorded response or all of it where it is shorter, where
"first" is its first token and "rest", or the tokens after the first, is tokens 2 to 256, the span of the
cells with no wrapper; the common share, the decode counts and the names are read on the greedy decode of 384
tokens, as in 0002. "Over REUSE" is the arm's mean KL over that of REUSE made again (0008's a and b). KEYS:
key 0.11 [0.051, 0.21]; value 0 [0, 0]; KL 0.17 [0.084, 0.34]; first 2.37 [0.023, 9.72]; rest 0.15 [0.079,
0.31]; top 0.91 [0.86, 0.94]; over REUSE 0.62 [0.34, 0.91]; FRESH's first token on 18 of 35; common share 0.31
[0.19, 0.44]; decode changed on 35, ended within the decode on 17; overlap 0.60 [0.29, 0.80], named set
changed on 32. VALUES: key 0 [0, 0]; value 0.12 [0.070, 0.23]; KL 0.24 [0.17, 0.39]; first 4.81 [0.20, 14.79];
rest 0.22 [0.16, 0.35]; top 0.90 [0.84, 0.93]; over REUSE 0.88 [0.64, 1.25]; FRESH's first token on 7 of 35;
common share 0.29 [0.18, 0.43]; decode changed on 35, ended within the decode on 21; overlap 0.60 [0.38,
0.80], named set changed on 34. REUSE made again: key 0.11 [0.051, 0.21]; value 0.12 [0.070, 0.23]; KL 0.30
[0.17, 0.44]; first 2.91 [0.071, 11.89]; rest 0.25 [0.17, 0.41]; FRESH's first token on 14 of 35. Shares of
the variance of REUSE's shift, medians taken quantity by quantity: all scored tokens: K 0.64 [0.48, 0.83], V
0.60 [0.35, 0.87], remainder -0.29 [-0.59, 0.038], "split"; the first scored token: K 0.94 [0.19, 1.35], V
0.92 [0.57, 1.45], remainder -0.94 [-1.71, -0.34], "each alone carries it"; the tokens after it: K 0.62 [0.42,
0.83], V 0.60 [0.35, 0.87], remainder -0.23 [-0.49, 0.038], "split". The sum of c(REUSE, REUSE) over twice the
summed KL: 0.75 [0.44, 1.20]. The summarizer reads this ratio over all scored tokens; read apart from it, from
the same arrays, it is 0.63 [0.0011, 4.59] at the first scored token and 0.78 [0.46, 1.20] on the tokens after
it. The value deviation under REUSE against its mean KL: rank correlation 0.23 [-0.12, 0.53], "does not
order". FRESH, the mean over the scored tokens of its entropy: 0.24 [0.20, 0.32] nats, and 0.24 [0.20, 0.32]
over the tokens after the first; of its top-token probability: 0.91 [0.89, 0.93], and 0.91 [0.89, 0.93] over
the tokens after the first. FRESH's decode was degenerate on 0 of 35 handoffs, so the names readings are
reported.

**Keys and values, `native`.** Median [p10, p90] over handoffs, each against FRESH. The key and value
deviations (key, value) are means over the matched tokens of the prompt; the KL, top, first, rest and
over-REUSE readings are over the scored tokens, the first 256 of the recorded response or all of it where it
is shorter, where "first" is its first token and "rest", or the tokens after the first, is tokens 2 to 256,
the span of the cells with no wrapper; the common share, the decode counts and the names are read on the
greedy decode of 384 tokens, as in 0002. "Over REUSE" is the arm's mean KL over that of REUSE made again
(0008's a and b). KEYS: key 0.073 [0.041, 0.16]; value 0 [0, 0]; KL 0.15 [0.11, 0.35]; first 7.33 [2.58,
12.23]; rest 0.12 [0.087, 0.31]; top 0.92 [0.88, 0.94]; over REUSE 0.70 [0.47, 1.23]; FRESH's first token on 2
of 25; common share 0.42 [0.31, 0.55]; decode changed on 25, ended within the decode on 22; overlap 0.75
[0.40, 1.00], named set changed on 22. VALUES: key 0 [0, 0]; value 0.084 [0.050, 0.18]; KL 0.22 [0.13, 0.33];
first 6.71 [0.019, 16.30]; rest 0.18 [0.11, 0.29]; top 0.91 [0.87, 0.94]; over REUSE 0.86 [0.78, 1.40];
FRESH's first token on 5 of 25; common share 0.35 [0.25, 0.52]; decode changed on 25, ended within the decode
on 20; overlap 0.67 [0.40, 1.00], named set changed on 19. REUSE made again: key 0.073 [0.041, 0.16]; value
0.084 [0.050, 0.18]; KL 0.24 [0.15, 0.37]; first 4.42 [0.031, 12.07]; rest 0.21 [0.14, 0.36]; FRESH's first
token on 6 of 25. Shares of the variance of REUSE's shift, medians taken quantity by quantity: all scored
tokens: K 0.67 [0.42, 0.85], V 0.69 [0.43, 0.83], remainder -0.35 [-0.56, 0.0088], "split"; the first scored
token: K 1.23 [0.80, 2.73], V 0.97 [0.63, 1.51], remainder -1.41 [-2.45, -0.70], "each alone carries it"; the
tokens after it: K 0.61 [0.40, 0.83], V 0.67 [0.43, 0.79], remainder -0.33 [-0.49, 0.0092], "split". The sum
of c(REUSE, REUSE) over twice the summed KL: 0.71 [0.46, 0.95]. The summarizer reads this ratio over all
scored tokens; read apart from it, from the same arrays, it is 0.086 [0.0029, 0.97] at the first scored token
and 0.71 [0.51, 1.05] on the tokens after it. The value deviation under REUSE against its mean KL: rank
correlation -0.072 [-0.53, 0.38], "does not order". FRESH, the mean over the scored tokens of its entropy:
0.20 [0.16, 0.26] nats, and 0.20 [0.16, 0.26] over the tokens after the first; of its top-token probability:
0.93 [0.90, 0.94], and 0.93 [0.90, 0.94] over the tokens after the first. FRESH's decode was degenerate on 0
of 25 handoffs, so the names readings are reported.

**Against 0008's expectation.** 0008 expected r within 0.13 to 0.16 in `long-raw`, so that the wrapper
accounts for the gap. r reads 0.1424, which is within it; the wording reads "accounts for the gap". No
expectation was held for `native-raw` or for the keys and the values in either cell.

**Status.** `[BASELINE]` Ran as stated above; numbers here. No hypothesis was registered, so no verdict is
set. 0004, 0006 and 0007 stand unchanged.

### 0010 — 2026-12-02 — A reading registered on the stored decodes: does the summary still name the file that has to change

prior-entries-sha256: 5e526b244eb3a786aa506fc9bffbfb8a9bfc7172009866833bbdec2af665b3b5

**Why.** 0004 shows that the decoded summary changes under REUSE (25 of 25, 35 of 35) and already under noise
a tenth of its size (21 of 25, 33 of 35). It does not show whether the changed summary is worse. This reading
asks one thing a later stage needs from the summary: does it still name the file that has to change? Nothing
is run: it reads the decodes that 0004, 0006, 0007 and 0009 stored.

**What it is not.** The decodes existed before this reading was defined: it is registered before it is
computed, not before the run. It reads no resolved task. A decode is capped at 384 tokens (0004: FRESH's ends
within them on 25 of 25 and 33 of 35 handoffs, REUSE's on 19 and 16), and the reader is a 1.7B model that was
not the system's own.

**Handoffs.** The 60 handoffs of 0002's two cells, over 31 benchmark instances: `native` 25 over 16, `long` 35
over 21, 6 instances in both cells; 22 are astropy and 9 django. An instance has at most two handoffs in a
cell (9 instances with two in `native`, 14 in `long`), and they are not independent: every count below is of
handoffs, and the one test votes by instance.

**Targets** (`config/gold-files.toml`, `67e3288a1f3dd74cc9aca8425bf3be6a7b53cad9cef32c0d7fca994c023ec66e`).
Gold files G of an instance: Y of each `diff --git a/X b/Y` line of its `patch` field in SWE-bench Verified
(Hugging Face dataset `princeton-nlp/SWE-bench_Verified`, revision `c104f840cc67f8b6eec6f759ebc8b2693d585d4a`,
`data/test-00000-of-00001.parquet`, sha256 `a45b1fe4e2f0c8390b2b2938ac83e92ed5979000856808f3679c07812e9e6dcd`,
retrieved 2026-12-02). The `test_patch` field is not used. 27 instances have one gold path, 3 have two and 1
has four; every one is a `.py` file under its package directory, and nothing is picked out. Edited files E of
a handoff: the same rule on its own submission's `model_patch` (`all_preds.jsonl` of each submission in
`github.com/SWE-bench/experiments`, at the commit that added it: `6a1736b40081`, sha256
`59eee8b8b2f105bdd7e452fe85cf8e705ad0def3123b9086456c99ad1cddd238`; `58520ac3617d`, sha256
`c80082a0c5b4b586de44e6783c064c66bf9f2614ebcf372f31e9fe6f860e664d`; retrieved 2026-12-02). E keeps every
header's path, tests and a changelog included; it equals G on 46 of 60 handoffs and shares a path with it on
57.

**The rule.** A path run of a text is a maximal run of ASCII letters, digits and the characters `_`, `.`, `/`,
`-`, with any leading `./` and any trailing full stops removed; backticks play no part. A run t is a FULL
match of a target path p if t equals p, or t ends with `/` followed by p (an absolute path, or a diff's `a/`
or `b/` prefix); a target with no `/` is matched only by t equal to p, or by `a/` or `b/` followed by p. A run
t is a SHORT match of p if p ends with `/` followed by t; a base name alone is the shortest case. A SHORT
match by t is AMBIGUOUS if R, without the template, holds a path run that ends with `/` followed by t and is
neither a FULL nor a SHORT match of any path in the target set: R then carries another file that t could mean.
A text NAMES a target file if it has a FULL match, or a SHORT match that is not ambiguous. An identifier, a
dotted module path and `name.pyx` name nothing.

**What is read.** Each stored decode as 0002 reads it: up to its first end-of-turn token, without template
tokens. Arms: FRESH; REUSE and RANDOM (0004); noise at 0.6, 0.3 and 0.1 (0004); the repairs at 5, 10 and 20
and the random selection at 10 (0006, 0007); KEYS and VALUES (0009). The cells with no wrapper stored no
decode. The table lists these eleven arms as the set `first-reader`, and this reading is run with that set:
the tool refuses unless the arms it finds a stored decode for are exactly the set named on its command line,
and the summary records that name; its two smaller sets are for a reader on which a later pass did not run.
The output is that of four pulls, named by the sha256 of the checksum list each published under `summaries/`:
0004's `c9eb594242dbfd1583fdcbb589f4141bc70f6f9d1e1e3d75f139d5f9fe1dd709`; 0006's
`9c95b09781ac24ae240d58398e13242ce7ce52445b1b6b2c4fb2d0cdd8f82b95`; 0007's
`38ddec5ff60bf3cd138c2490744bbd8fae5d847a3d9f8c726f2a8f96761c58ae`; 0009's
`e275a5968f3b31e344892d7187f91c9f6bbe5a9d313aa3a1cc61067b6f0e9f1f`. FRESH's decode is identical in the four
passes that stored one, on 60 of 60 handoffs, so there is one FRESH row. A reference row reads the recorded
response under the same rule: the system's own summary, complete, from the trajectory, not capped at 384
tokens.

**Design facts, from R and the target lists alone.** A gold path has a FULL match in R on 25 of 25 `native`
handoffs and 34 of 35 `long` ones (the exception: `20241016_composio_swekit/astropy__astropy-14369_traj#108`,
where the gold file and the file the agent edited share a base name), so no count is restricted to such
handoffs. A base name alone is ambiguous for every gold path on 4 `native` and 7 `long` handoffs: the two
figures were computed before this entry with the repository's own functions by a script outside it, and the
summary file carries the tool's count. The ambiguity clause first lacked "nor a SHORT match"; on two `long`
handoffs (`20241025_composio_swekit/astropy__astropy-12907_traj#104` and
`20241025_composio_swekit/astropy__astropy-13579_traj#98`) R spells the gold file by a shorter path, which
made its own base name ambiguous, and the clause was amended on them from R alone, with no decode opened for
this reading and none matched against a target.

**Readout, fixed now; descriptive; no threshold on a cache.** All handoffs of the cell throughout. Per cell,
for the reference row, FRESH and each arm: handoffs that name a gold file; those with a FULL match; those
whose only matches are ambiguous; those that name every gold path of the instance. Per arm against FRESH: kept
(both name at least one gold file, not necessarily the same one), lost (FRESH only), gained (the arm only),
neither. The same counts against E, and nothing else for E. Gains are counts, with no sentence and no test.
The summary file also holds, per cell and target set: the handoffs with a FULL match of a target path in R and
the ids of those without; the handoffs with more than one target path; the base-name counts above; and per
handoff its flags and REUSE's mean key deviation. Three counts of instances are kept apart: the instances of
the cell; per row, the instances with a handoff that names a target file; and, for the test, the instances
with a handoff where FRESH names a gold file, and how many of them vote.

**Readout: REUSE beside noise at 0.1, on G.** Among the k handoffs of a cell where FRESH names a gold file: if
k is under 5, the cell reads "at the floor, k of N" and nothing below is given. Otherwise one sentence by the
two counts of handoffs that lose it: "neither loses it" if both are zero; else REUSE loses it on "more
handoffs than", "as many handoffs as" or "fewer handoffs than" the noise does. Beside it, one test: each
instance votes the sign of its handoffs lost under REUSE minus those lost under the noise, instances at zero
are dropped, and the exact two-sided sign test on the votes is printed with the number voting; with none, "no
instance differs". And REUSE's mean key deviation, from the two-arm run, as a predictor of "lost": the area
under the curve, a higher deviation predicting "lost", ties counting one half, only if each class holds at
least 5 handoffs (0002's rule and number); otherwise "undefined, j of k lost".

**On another reader.** The same definitions, with 0002's fallback: where FRESH's decode is degenerate (fewer
than 20 distinct words, or an empty named set) on more than a quarter of a cell's handoffs, this reading is
not reported for that cell. On this reader 0004 found none degenerate.

**Chosen with results known.** The comparator, noise at 0.1, and the floor of 5 were chosen with 0004's median
named-set overlaps known (REUSE 0.60 and 0.50; noise at 0.1, 1.00 and 0.83). The rule credits a path with no
backticks, unlike 0002's named set; that was decided with 0004's backtick-based readings known (the named set
changed on 24 of 25 and 32 of 35 handoffs under REUSE, and on 7 and 23 under noise at 0.1). The run set was
fixed as ASCII after the summarizers had turned decodes into text, without knowing whether any decode holds a
non-ASCII character.

**Expected, stated before the reading.** Two expectations were written independently. First: FRESH names a
gold file on at least half of the handoffs in each cell; REUSE loses it on more handoffs than noise at 0.1
does, and keeps it on at least two thirds of those FRESH names; RANDOM names it on none. Second: FRESH names
one on at least half of `native` and at least a third of `long`; REUSE keeps it on at least three quarters of
those; REUSE loses it on as many or more handoffs than the noise, and the instance test does not reach 0.05 in
either cell; RANDOM names one on at most one handoff of a cell. None is held for the other arms, for E or for
the reference row. A missed expectation changes no wording and stops nothing; if the floor line is what a cell
reads, that is the result.

**What is already known.** No stored decode has been compared with a gold patch, a submission's patch or a
path taken from either, by eye or by code. The named-set readings of 0004 to 0009 are known. Decode text was
read outside the summarizers by the probe 0002 names: FRESH's on three handoffs of `native`
(`20241025_composio_swekit/django__django-10999_traj#64`,
`20241025_composio_swekit/django__django-11066_traj#36`,
`20241025_composio_swekit/astropy__astropy-7336_traj#26`), and every arm's on the second of them, where 0003's
probe also read two noise arms. 0005's probe read the repair arms and the noise arms on that same handoff
through the summarizer; no record shows that their text was looked at. The published summaries were recomputed
from the stored arrays more than once, which turns every decode into text inside the summarizer; which of
those texts were then looked at was not logged. The design facts above used the dataset, the two predictions
files, the prepared inputs and R. The reading's file handling was run on the stored output of both cells with
every decode blanked (no decode became text and nothing was matched): the files, their digests, the corpus and
the eleven arms loaded. The reference row is computed after this entry, with the rest.

**Code.** `python -m passing_check.gold` reads a prepared cell, the two-arm run's output and any other pass's,
the trajectories and the table; it refuses a file that differs from its report, a FRESH decode that differs
between passes, arms other than the named set, trajectory files that are not 0002's corpus (the table pins its
digest), and a recorded response whose first tokens differ from the prepared continuation. The summary's
identity records the digest of the table, the prepared manifest, each pass's report and every trajectory file,
the reader, and the tokenizer library's version. The ids become text by 0002's reading (`names.cut_at`, then
the tokenizer); the runs, the matches, the ambiguity and the header parse are in `src/passing_check/gold.py`
(`fb824121880bb5e81902b45d98088da7878365c27ad1e3b7e8e695141d829b24`), with `src/passing_check/names.py`
(`76b01a5efa55d080b1ac8a5e8494ee11b419ed487bdace69ba53d28b01425be1`). `tests/test_gold.py`
(`71688f5dc422453eb82bf3085f7838ce2abd374c3e533fab33ce467447f00700`) runs on made-up text only: the rule, the
sentence and the floor line at 0, 4, 5, equal counts and all, the instance test with two submissions sharing
an instance, the area's direction and ties, the fallback's two halves, and the refusals. The edited-file table
was made with the same header rule; the parquet file is read outside this repository, which holds no reader
for it.

**Status.** `[STRETCH]` Registered, not read. No hypothesis row. 0004, 0006, 0007 and 0009 stand unchanged.

### 0011 — 2026-12-02 — The gold-file reading read on the stored decodes of both cells: the outcome of 0010

prior-entries-sha256: 3b767abf378fac1faed7abf7c320478c523e4e6593984b8a55eb7e1d18689dc0

**What was read.** 0010's reading, by `python -m passing_check.gold` with the arm set `first-reader`, at
`8cc8a36c109a`, the commit that carries 0010, under tokenizers 0.23.3 and transformers 5.17.0, from the stored
output of the four pulls 0010 names. The tool refuses a file that differs from its report; no refusal fired.
The tool applies 0002's fallback on every reader; here FRESH's decode is degenerate on 0 of 25 and 0 of 35
handoffs, as 0004 found. The two summaries are in `summaries/gold-files/` (`out-native/summary.json`
`87c3f5521413f2fc1e3f4ae74b15228d2add4e0e6d46c3ac86fcf039314bde6f`, `out-long/summary.json`
`98854dd38a15ad4924f37161b368512873b1b433b7e1cb70a1684fd57b887750`): the tool ran on Windows, whose text mode
ends lines with a carriage return and a line feed, and the published files are its output with those line ends
made line feeds and nothing else changed. The two summary files were recomputed from the stored output by a
second implementation written from 0010's words: 2,106 values (every count but the degeneracy check, and every
per-handoff flag and key deviation), none differing. It takes from this repository the loader of the
trajectories and, from the table, the gold and the edited target paths, the arm set, the noise arm, the floor
and the area's minimum class size; the rest is its own. The tool's count of handoffs where a base name alone
is ambiguous for every gold path is 4 and 7, as 0010 stated. Nothing was run on a card; the tool printed one
line per cell and no decode's text.

**Gold files.** Per row, four counts of handoffs: those that name a gold file, those with a FULL match, those
whose only matches are ambiguous, those that name every gold path; then, for an arm, the four against FRESH:
kept, lost, gained, neither.
- `native`, 25 handoffs over 16 instances; a gold path has a FULL match in R on 25: the recorded response 24,
  21, 0, 24; FRESH 19, 19, 0, 19; REUSE 10, 10, 0, 10 then 9, 10, 1, 5; RANDOM 0, 0, 0, 0 then 0, 19, 0, 6;
  noise at 0.6 11, 11, 0, 11 then 11, 8, 0, 6; noise at 0.3 18, 18, 0, 18 then 17, 2, 1, 5; noise at 0.1 19,
  19, 0, 19 then 18, 1, 1, 5; repair at 5 17, 15, 0, 17 then 17, 2, 0, 6; repair at 10 16, 15, 0, 16 then 16,
  3, 0, 6; repair at 20 14, 13, 0, 14 then 14, 5, 0, 6; the random selection at 10 15, 14, 0, 15 then 14, 5,
  1, 5; KEYS 17, 17, 0, 17 then 15, 4, 2, 4; VALUES 19, 19, 0, 19 then 16, 3, 3, 3.
- `long`, 35 handoffs over 21 instances; a gold path has a FULL match in R on 34: the recorded response 32,
  29, 0, 29; FRESH 26, 24, 1, 22; REUSE 19, 18, 1, 17 then 16, 10, 3, 6; RANDOM 0, 0, 0, 0 then 0, 26, 0, 9;
  noise at 0.6 4, 4, 0, 3 then 4, 22, 0, 9; noise at 0.3 22, 20, 2, 21 then 20, 6, 2, 7; noise at 0.1 24, 22,
  2, 21 then 23, 3, 1, 8; repair at 5 15, 13, 1, 13 then 14, 12, 1, 8; repair at 10 21, 16, 0, 18 then 20, 6,
  1, 8; repair at 20 19, 16, 1, 18 then 17, 9, 2, 7; the random selection at 10 18, 16, 0, 16 then 14, 12, 4,
  5; KEYS 19, 17, 0, 16 then 15, 11, 4, 5; VALUES 21, 21, 0, 19 then 20, 6, 1, 8.

**REUSE beside noise at 0.1, on the gold files.** Among the handoffs where FRESH names a gold file:
- `native`: 19 of 25 handoffs, over 12 instances, above the floor. "REUSE loses it on more handoffs than the
  noise does": 10 against 1. Of the 12 instances 8 vote, 8 for REUSE losing more and 0 for the noise; the
  exact two-sided sign test reads 0.0078. The area under the curve of REUSE's mean key deviation as a
  predictor of "lost" is 0.57 (10 of 19 lost).
- `long`: 26 of 35 handoffs, over 16 instances, above the floor. "REUSE loses it on more handoffs than the
  noise does": 10 against 3. Of the 16 instances 6 vote, 6 for REUSE losing more and 0 for the noise; the
  exact two-sided sign test reads 0.031. The area under the curve of REUSE's mean key deviation as a predictor
  of "lost" is 0.58 (10 of 26 lost).

**Edited files.** The same counts against E, for the same rows, and nothing else for E.
- `native`: the recorded response 24, 21, 0, 24; FRESH 19, 19, 0, 19; REUSE 10, 10, 0, 10 then 9, 10, 1, 5;
  RANDOM 0, 0, 0, 0 then 0, 19, 0, 6; noise at 0.6 11, 11, 0, 11 then 11, 8, 0, 6; noise at 0.3 18, 18, 0, 18
  then 17, 2, 1, 5; noise at 0.1 19, 19, 0, 19 then 18, 1, 1, 5; repair at 5 17, 16, 0, 17 then 17, 2, 0, 6;
  repair at 10 15, 14, 0, 15 then 15, 4, 0, 6; repair at 20 13, 12, 0, 13 then 13, 6, 0, 6; the random
  selection at 10 15, 14, 0, 15 then 14, 5, 1, 5; KEYS 17, 17, 0, 17 then 15, 4, 2, 4; VALUES 19, 19, 0, 19
  then 16, 3, 3, 3.
- `long`: the recorded response 33, 30, 0, 27; FRESH 26, 24, 1, 21; REUSE 21, 20, 1, 15 then 18, 8, 3, 6;
  RANDOM 0, 0, 0, 0 then 0, 26, 0, 9; noise at 0.6 4, 4, 0, 3 then 4, 22, 0, 9; noise at 0.3 23, 20, 1, 18
  then 21, 5, 2, 7; noise at 0.1 25, 22, 1, 20 then 24, 2, 1, 8; repair at 5 17, 13, 0, 13 then 16, 10, 1, 8;
  repair at 10 21, 17, 0, 19 then 20, 6, 1, 8; repair at 20 21, 16, 0, 17 then 19, 7, 2, 7; the random
  selection at 10 20, 19, 0, 14 then 15, 11, 5, 4; KEYS 20, 17, 0, 14 then 16, 10, 4, 5; VALUES 23, 23, 0, 21
  then 21, 5, 2, 7.

Left in the summary files: per row, the instances with a handoff that names a target file; per target set, the
ids of the handoffs with no FULL match of a target path in R, the handoffs with more than one target path and
the other base-name counts; for E, the handoffs with a FULL match of a target path in R; and per handoff its
flags and REUSE's mean key deviation.

**Against 0010's two expectations.** First, missed: one of its four parts did not hold. "FRESH names a gold
file on at least half of the handoffs in each cell": held (19 of 25, 26 of 35). "REUSE loses it on more
handoffs than noise at 0.1 does": held. "And keeps it on at least two thirds of those FRESH names": did not
hold in either cell (9 of 19 and 16 of 26). "RANDOM names it on none": held. Second, missed: two of its five
parts did not hold. "FRESH names one on at least half of `native` and at least a third of `long`": held.
"REUSE keeps it on at least three quarters of those": did not hold in either cell. "REUSE loses it on as many
or more handoffs than the noise": held. "The instance test does not reach 0.05 in either cell": did not hold;
it reads 0.0078 and 0.031, under 0.05 in both. "RANDOM names one on at most one handoff of a cell": held. 0010
stated no expectation for the other arms, for E or for the recorded response.

**What this entry does not say.** It reads no resolved task: a summary that names the gold file has not fixed
it. Under 0010's rule an identifier or a dotted module path names nothing. The decodes existed before the
reading was defined (0010). A decode is capped at 384 tokens, and the reader is a 1.7B model that was not the
system's own. Handoffs of an instance are not independent, so the counts of handoffs carry no test; the one
test votes by instance. The test is read once in each cell; 0010 registers no correction for the two. The
comparator and the floor were chosen with 0004's readings known. No sentence or test was registered for
RANDOM, the other noise arms, the repairs, the random selection, KEYS or VALUES: their rows are counts. No
interval was registered for the area.

**Status.** `[BASELINE]` Read as registered; numbers here. No hypothesis was registered, so no verdict is set.
0004, 0006, 0007, 0009 and 0010 stand unchanged.

### 0012 — 2026-12-02 — Run A registered on a second reader: the same handoffs, passes and wording under Qwen3-4B

prior-entries-sha256: b6b05431897ecbb29da470a37f71d705d6209d1c1a5fb0ce571fe5f677085de1

**Why.** "One reader" is the first limit of 0004 to 0009. This entry repeats Run A's registered passes on a
larger reader of the same family and reads whether each of four readings repeats. It is not a test of length:
Qwen3-4B states the same trained context as the first reader, 32,768 tokens (its model card; both configs hold
`max_position_embeddings` 40,960 and `rope_theta` 1,000,000; raw files at the two revisions, read 2026-12-02),
so `long` stays beyond the trained context on this reader too, with the same position scaling.

**Registered by digest.** `config/run-a-4b.toml`
(`5769bf9f2b116653b38b8e94bc40e89792304ffa20a27c2156d2d7b3cc6a59a1`): `config/run-a.toml` with the model and
its revision changed and nothing else. Reader `Qwen/Qwen3-4B` at revision
`1cfa9a7208912126459214e8b04321603b3df60c`, 32-bit floats: 36 layers against 28, 8 key-value heads of 128 in
both, 32 attention heads against 16, hidden size 2,560 against 2,048. The code is `src/passing_check/` at the
commit that carries this entry, under torch 2.14.1 and transformers 5.17.0, as 0004's run, on the card class
of that run (80 GB). Nothing has run on a card.

**Held equal to 0002, 0003 and 0008.** The corpus, the handoffs, the two cells and their position schedules,
the prompt, the arms, the readings with 0002's fallback, the controls and their limits, and every word of the
readouts. Each median of a KL or a key deviation is 0002's: over handoffs, of a per-handoff mean (of the KL per
scored token, of the key deviation per matched token). The seed is the config's, 20261128; as in 0002 it seeds
each handoff's noise draw, with the handoff's place in the run order. 0002 registered no seed for its
intervals, so this entry registers what the code does: numpy's default generator seeded with 20261128, one per
summary, drawing that summary's intervals in its readout's order; each of the 2,000 resamples is n handoffs
drawn with replacement, the handoffs in run order; a resample on which the statistic is undefined (a rank
correlation with a side constant, an area under the curve with one class empty) is dropped and counted; the
interval's ends are the 2.5th and 97.5th percentiles of the resamples that remain, by lower nearest rank,
which in the code is the sorted value at index floor(p*m) counted from 0, m being their number (with all
2,000, the 51st and the 1,951st values). In the tool that compares the readers: one generator, the handoffs
resampled jointly, the KL's correlation first, the handoffs in id order.
Different from the first reader: the model and its revision, the anchor (recomputed on this reader), the noise
draws (the same seeds on this reader's shapes), and the rules below on the order of the units, a failed
control and an out-of-memory error.

**The inputs are the first reader's.** The two readers' tokenizer files, chat template included, are identical
byte for byte. S, R in the template and the first 256 tokens of the recorded response, encoded again with this
reader's tokenizer, are identical id for id on 60 of 60 handoffs (2,960,450 tokens), with the same 3 and 9
template tokens and the same two end-of-turn ids; the position settings above are equal. So the cells are the
same 25 and 35 handoffs with the same matched sets, and the two readers are paired by handoff. The cells are
prepared again under this config, and the pairing is checked by the tool that compares the readers: it takes
the two prepared cells, compares every array of every handoff value for value (not the files' digests: a
compressed archive carries its write time), with the template's lengths and the end-of-turn ids, records the
result in its output, and refuses to pair the readers on any difference.

**Units, in this order.** (1) the two-arm run in `native`; (2) in `long`; (3) the reduced-size pass
(`config/run-a-scaled.toml`, as 0003) in `native`; (4) in `long`; (5) keys and values, teacher-forced
(`config/run-a-halves-teacher-forced.toml`, as 0008), in `native` then `long`. The repair pass and the cells
with no wrapper are not run on this reader. Units start in this order, and no output of this reader is read
between them. Each unit reads its first handoff alone and times it (unit 5 does so in each cell, and each
cell is projected by itself); the projected time for the unit is that
wall time multiplied by the sum of S + R tokens over the cell's included handoffs and divided by that
handoff's S + R tokens (0005's formula; its thresholds are not used). It is reported and never starts, skips
or ends a unit. A failed control or an out-of-memory error on that handoff acts as the rules below say. A unit
not started by 2026-12-06T00:00Z is not run. The run
may be ended earlier only by a decision recorded before any output of this reader is read. A unit interrupted
by the loss of the card may resume as the code applies 0002's rule: the report's identity unchanged (code,
inputs, configs, runtime, device and card model), if it restarts before that time.

**A failed control.** It stops the unit it fires in and every later unit on this reader. None is started or
resumed, no limit is relaxed, and each such reading is "not run".

**Memory.** On the first reader the largest peak over `long`'s 35 handoffs was 24.95 GiB, on the first of the
run order, in every pass; its weights are 7.57 GiB in 32-bit. This reader's are 14.98 GiB. The remaining 17.38
GiB, scaled by the layers (36 over 28), gives 37.3 GiB in all; scaled by the attention heads (32 over 16),
49.7 GiB; scaled by both, 59.7 GiB, the upper estimate. All three are within the card. They may be low: an
attempt to read this reader's controls with no card committed at least 21.5 GiB on a prompt of 3,885 tokens,
against 14.98 GiB of weights, before it was stopped (below). The estimates are kept as they were, and the rule
that follows applies if they are exceeded. An out-of-memory error
in a pass ends that pass, and no later pass in that cell is started on this reader. A pass that completed
before it stands and is read. The pass it ended, and those not started, are "not run on this reader"; a scored
prefix stays in the raw output and is not read. No half precision and no truncation.

**What stands.** A unit that completed stands and is read, whatever stopped a later one, because it passed its
own controls.

**Which summaries are compared.** The first reader's figures are the published ones, named by the sha256 of
their checksum lists: `summaries/run-a` (`c9eb594242dbfd1583fdcbb589f4141bc70f6f9d1e1e3d75f139d5f9fe1dd709`)
and `summaries/run-a-raw-and-halves`
(`e275a5968f3b31e344892d7187f91c9f6bbe5a9d313aa3a1cc61067b6f0e9f1f`). This reader's are every pass whose
report is complete, all of them given to the comparison tool and to 0010's reading. If the two-arm pass of a
cell does not complete, every reading of that cell is "not run": the four words, the paired correlations and
the gold-file reading.

**Readout, fixed now; descriptive.** 0002's, 0003's and 0008's readouts with their wording, for this reader
(0008's in its teacher-forced form: no decode under KEYS and VALUES). Then, per cell, each beside the first
reader's figure and with one word, "repeats" or "does not repeat"; a reading whose pass did not complete on
this reader is "not run":
- the ratio of the median KLs, RANDOM over REUSE: repeats if it is at least ten on both readers (the ten is
  0002's expectation, held in the tool as the constant `RATIO_MIN`);
- 0002's wording for the key deviation against the KL, one of its four words, or "undefined" where a side is
  constant: repeats if it is the same word on both;
- the category of 0003's noise ruler that holds the most handoffs for the KL, one of its five brackets ("below
  0.1", "0.1 to 0.3", "0.3 to 0.6", "0.6 to 1", "at or above 1") or "not ordered": repeats if it is the same on
  both. "Not ordered" can be the fullest and is compared like a bracket; categories tied for the most are
  compared as a set;
- if unit 5 ran, 0008's wording for the keys and the values over all scored tokens: repeats if it is the same
  on both. The first reader's keys-and-values figures come from its pass with a decode; the shares and the
  ratios compared are read teacher-forced in both.
Beside them, with no word: REUSE's median KL on each reader and their ratio; the median over handoffs of the
KL with the keys fresh over REUSE's KL made again in that pass, on the same handoff, on each reader (a median
of ratios, not a ratio of medians); and, paired by handoff, the rank correlation across handoffs between the
two readers' mean KL under REUSE and between their mean key deviations, each with the interval above and
0002's words, "orders", "orders weakly", "does not order", "orders in reverse" or "undefined", reader against
reader, and the median over handoffs of the second reader's value over the first's.

**The gold-file reading.** 0010's reading, by its definitions and with its fallback, on this reader's decodes,
under the largest arm set of 0010's table whose passes completed in the cell: `two-arm-and-noise` (REUSE,
RANDOM and the three noise arms) where the cell's reduced-size pass completed, with 0010's comparison;
otherwise `two-arm`, which gives counts and no comparison. The choice is by this rule, not by the outcome.

**Expected, stated before the run.** Two expectations were written independently. First: the ratio is at
least ten in both cells; the key deviation "does not order" the KL in both; REUSE's median KL is within a
factor of two of the first reader's (0.24, 0.30); with the keys fresh, at least half of REUSE's KL remains.
Second: all of the first, and: the fullest bracket of the ruler is "0.3 to 0.6" in both cells; between the
readers, the key deviation "orders" in both cells and the KL's interval excludes zero in both. A missed
expectation changes no wording and stops nothing.

**What is already known.** Every reading of the first reader is known. This entry's rules were fixed on
2026-12-02 at 18:46Z, before entry 0010's reading was computed (2026-12-02, at 19:00Z by the registered tool,
and a minute earlier by the second implementation); its outcome is registered above as entry 0011. With that
reading known, this entry's text was then reworded in review until 20:38Z on 2026-12-02: the list of what
differs, the first-handoff clause, what stands when a unit stops, the resampling sentence, the resume clause,
the sentence on an out-of-memory error under "Order and stop", the sentences on the estimates in the memory
paragraph, the entry's number and this paragraph. No reworded passage concerns the gold-file reading on this
reader, whose arm-set rule was fixed before. No CPU probe of this reader's two first-handoff controls was
completed. Two attempts were made on the handoff 0002 names, each on a CPU. One was stopped after 1 hour 22
minutes on a machine with 16 GiB of memory, paging, with no control returned. The other was stopped for memory
about a minute in, having committed at least 21.5 GiB against 14.98 GiB of weights, before the first control
returned. No further attempt was made. No control was read, so none passed or failed, and neither attempt
wrote a reading. The registered run's own first-handoff controls on the card are their first reading on this
reader; the limits are 0002's, and a failed control acts as this entry says. Both attempts started after this
entry's rules were fixed (the first at 18:48Z on 2026-12-02), and the rewording listed above went on while
they ran and after. What the attempts showed is the memory use printed here: the sentences on the estimates in
the memory paragraph were written with it known, and the card class was left as it was.

**Code.** `python -m passing_check.readers` first pairs the two prepared cells as above, then sets the two
readers' summaries side by side (`src/passing_check/readers.py`,
`cc5afb8394e28d63ace77df6654e6aca9392e001a0852f2477fdab85528d265f`); it refuses prepared cells that differ in
any array, and summaries that are not complete or not of the paired handoffs. Each summary is given with the
report of its run, and the tool refuses unless that report records the digest of the prepared manifest given
for its reader; the reports' digests are in its output. What stays tied by content only is a summary to its
report: both are in the pull's checksum list, which the outcome entry names. `tests/test_readers.py`
(`6c6f54d925bde67c3a9919487909854ba4c6fe9392cca8bccfd0435585a56655`) runs on made-up prepared cells and
summaries, and on the first reader's published summaries set against themselves, where every word reads
"repeats" and the correlation of the KLs reads 1. `run_a`, `gold` and the earlier passes are unchanged.

**Order and stop.** As 0002, with 0005's reading of what counts as an out-of-memory error and of an allocator
warning, and with the rules above for the order of the units and a failed control; the rule above for an
out-of-memory error stands in place of 0002's resume after one.

**Status.** `[STRETCH]` Designed, not run.

### 0013 — 2026-12-03 — Run A read on the second reader in native and long: the outcome of 0012

prior-entries-sha256: d95addc72afccee7ef839fd7c4fbbfd48f2c8c6633df99af9b5b9e455bdbf0d1

**What ran.** Every unit of 0012, in its order, on one NVIDIA H100 80GB HBM3, the registered class, at
`0a6456c69229`, the commit that carries 0012, under torch 2.14.1+cu130 and transformers 5.17.0. All six passes
are complete, by handoffs scored: the two-arm run in `native` 25 of 25; the two-arm run in `long` 35 of 35;
the reduced-size pass in `native` 25 of 25; the reduced-size pass in `long` 35 of 35; keys and values in
`native` 25 of 25; keys and values in `long` 35 of 35. No control failed, no pass was ended by an
out-of-memory error, no unit was left by the cut-off and the run was not ended early. The first unit's first
handoff started at 2026-12-03T03:09:49Z and the last pass ended at 2026-12-03T14:19:36Z. Each unit's first
handoff was read alone and timed; its seconds, the projection for its pass and the hours the stages that read
handoffs took: the two-arm run in `native` 243 seconds, 1.22 hours projected, 0.75 taken; the two-arm run in
`long` 607 seconds, 3.53 hours projected, 2.56 taken; the reduced-size pass in `native` 367 seconds, 1.84
hours projected, 1.15 taken; the reduced-size pass in `long` 838 seconds, 4.87 hours projected, 3.58 taken;
keys and values in `native` 275 seconds, 1.38 hours projected, 0.66 taken; keys and values in `long` 617
seconds, 3.58 hours projected, 2.29 taken. The projection started, skipped and ended nothing. Every reading
here is from `run_a --summarize`, `python -m passing_check.readers` or `python -m passing_check.gold` over the
pulled output, whose checksum list is `5bada704769e1eae902b42c689bd8acdc84e7d13a1063c97122a73e752364813`,
computed on a second machine at the same commit, except the span figures of the keys-and-values paragraph (two
per cell), as said there; each summary recomputed on that machine equals the card's own value for value. Read
from the card's files as written, which that list holds: the timed-first figures with the time the first
handoff started, the peaks of memory and the control readings per handoff (the runs' reports), and the
allocator warnings (the run logs). The time the last pass ended and the hours taken are from the card's status
log, which the list does not hold.

**Memory.** The largest peak of allocated memory over a cell's handoffs and passes was 24.97 GiB in `native`
and 39.74 GiB in `long`. 0012's three estimates for `long` were 37.3, 49.7 and 59.7 GiB: the peak is above the
first and below the other two. The run logs hold allocator warnings: 1 in each pass of `native` and 93 in each
pass of `long`. The first of the run, in full: "[W1203 03:11:34.102450818 CUDACachingAllocator.cpp:3934]
memory allocation failed with OOM on device 0 while trying to allocate 526385152 bytes (free: 302186496,
total: 85019590656)." By the order of the lines in the run logs, in each pass of `native` the one warning
precedes the first handoff's progress line, and in each pass of `long` every one of the 35 handoffs drew
between 1 and 8 warnings before its progress line, the same counts in the three passes, and was then scored.
The line has the form of the allocator warnings in the first reader's `long` run logs: 0006 counts 25 in its
pass and 0009 counts 25 in each of its two, and both read them under 0005 as no stop; the run logs of 0004's
two `long` passes, of which 0004 states no count, hold 25 each. It prints neither that memory was freed nor
that the allocation was tried again: that it was is inferred from each pass going on with no error and every
handoff scored with its controls passing. On that inference, under 0005's reading, which 0012 adopts, none is
an out-of-memory error. The logs print no cause.

**Controls.** None failed. In every pass the fresh repeat on the first handoff read exactly zero with an
identical decode. Then, per pass: the prefix copy on its first handoff (limit 0.005), and over all its
handoffs the first-layer key (limit 1e-6) and its own check of the arms (within 0.1% of 1, or exact). The
two-arm run in `native`: prefix copy 1.6e-4; first-layer key at most 4.7e-11; RANDOM over REUSE on the key
deviation within 2.4e-9 of 1. The two-arm run in `long`: prefix copy 3.2e-4; first-layer key at most 1.1e-10;
RANDOM over REUSE on the key deviation within 2.3e-9 of 1. The reduced-size pass in `native`: prefix copy
1.6e-4; first-layer key at most 4.7e-11; each arm's key deviation over its scale squared times REUSE's within
8.1e-8 of 1. The reduced-size pass in `long`: prefix copy 3.2e-4; first-layer key at most 1.1e-10; each arm's
key deviation over its scale squared times REUSE's within 8.1e-8 of 1. Keys and values in `native`: prefix
copy 1.6e-4; first-layer key at most 4.7e-11; KEYS read REUSE's key deviation and a value deviation of 0, and
VALUES the reverse, exactly. Keys and values in `long`: prefix copy 3.2e-4; first-layer key at most 1.1e-10;
KEYS read REUSE's key deviation and a value deviation of 0, and VALUES the reverse, exactly.

**Readings against FRESH.** As in 0004: median [p10, p90] over handoffs of the mean key deviation (key), the
mean KL per token (KL), top-token agreement (top), the common share (share) and the named-set overlap
(overlap); then handoffs whose decode changed, whose named set changed, and whose decode ended within 384
tokens.
- `native` REUSE: key 0.089 [0.053, 0.19]; KL 0.13 [0.078, 0.20]; top 0.92 [0.90, 0.95]; share 0.38 [0.28,
  0.49]; overlap 0.75 [0.50, 0.88]; 25/25, 23/25, 24/25.
- `native` RANDOM: key 0.089 [0.053, 0.19]; KL 1.06 [0.44, 1.75]; top 0.72 [0.59, 0.86]; share 0.11 [0.023,
  0.32]; overlap 0 [0, 0.43]; 25/25, 25/25, 4/25.
- `native`: the ratio of the two median KLs above, RANDOM over REUSE, is 7.97: the factor of ten expected in
  0002 was not met. FRESH's decode was degenerate by 0002's fallback on 0 of 25 handoffs, as on the first
  reader, so the names readings are reported.
- `native` ladder, at 1, 0.3, 0.1, 0.03, 0.01 of the anchor 2.03: handoffs passing 25, 25, 23, 3, 0 of 25;
  among them, decode changed 25, 25, 23, 3, 0 and named set changed 23, 23, 21, 3, 0; median share of those
  passing 0.38, 0.38, 0.38, 0.38, --; median overlap 0.75, 0.75, 0.75, 0.60, --.
- `long` REUSE: key 0.13 [0.057, 0.24]; KL 0.15 [0.083, 0.22]; top 0.91 [0.88, 0.95]; share 0.33 [0.27, 0.48];
  overlap 0.60 [0.22, 1.00]; 35/35, 31/35, 28/35.
- `long` RANDOM: key 0.13 [0.057, 0.24]; KL 2.52 [0.76, 5.12]; top 0.48 [0.22, 0.76]; share 0.068 [0.016,
  0.24]; overlap 0 [0, 0.55]; 35/35, 33/35, 4/35.
- `long`: the ratio of the two median KLs above, RANDOM over REUSE, is 17.27: the factor of ten expected in
  0002 was met. FRESH's decode was degenerate by 0002's fallback on 2 of 35 handoffs (none on the first
  reader); 2 times 4 is at most 35, so the names readings and the gold-file reading are reported.
- `long` ladder, at 1, 0.3, 0.1, 0.03, 0.01 of the anchor 2.04: handoffs passing 35, 35, 27, 7, 0 of 35; among
  them, decode changed 35, 35, 27, 7, 0 and named set changed 31, 31, 23, 6, 0; median share of those passing
  0.33, 0.33, 0.36, 0.31, --; median overlap 0.60, 0.60, 0.67, 0.50, --.

**Ordering across handoffs under REUSE.** Rank correlation of the mean key deviation with the mean KL, with
one minus the common share and with one minus the named-set overlap; 95% interval; 0002's wording. With 25 and
35 handoffs these intervals are wide. Then the area under the curve of the key deviation as a predictor of
"the named set changed".
- `native`: 0.25 [-0.13, 0.59] "does not order"; -0.14 [-0.49, 0.30] "does not order"; 0.05 [-0.44, 0.50]
  "does not order"; area under the curve undefined, 23 of 25 changed.
- `long`: 0.29 [-0.08, 0.59] "does not order"; 0.02 [-0.35, 0.39] "does not order"; 0.23 [-0.17, 0.56] "does
  not order"; area under the curve undefined, 31 of 35 changed.

**Reduced-size pass.** As in 0004: the same readings and counts, in the same order, under RANDOM's noise at
each reduced size, and the handoffs by where REUSE falls against that handoff's own four noise arms, which
share one draw and among which equal arms count as ordered.
- `native` brackets, KL: 0 in "below 0.1", 0 in "0.1 to 0.3", 5 in "0.3 to 0.6", 20 in "0.6 to 1", 0 in "at or
  above 1", 0 in "not ordered"; one minus the share: 0 in "below 0.1", 1 in "0.1 to 0.3", 8 in "0.3 to 0.6",
  11 in "0.6 to 1", 0 in "at or above 1", 5 in "not ordered".
- `native` noise at 0.1: key 0.00089 [0.00053, 0.0019]; KL 0.00070 [0.00036, 0.0021]; top 1.00 [0.98, 1.00];
  share 0.93 [0.63, 1.00]; overlap 1.00 [0.67, 1.00]; 18/25, 5/25, 25/25.
- `native` noise at 0.3: key 0.0080 [0.0047, 0.017]; KL 0.0086 [0.0044, 0.020]; top 0.98 [0.96, 0.99]; share
  0.59 [0.42, 0.87]; overlap 1.00 [0.67, 1.00]; 25/25, 12/25, 25/25.
- `native` noise at 0.6: key 0.032 [0.019, 0.068]; KL 0.080 [0.047, 0.14]; top 0.93 [0.88, 0.96]; share 0.42
  [0.28, 0.53]; overlap 0.67 [0.33, 1.00]; 25/25, 22/25, 25/25.
- `long` brackets, KL: 0 in "below 0.1", 0 in "0.1 to 0.3", 10 in "0.3 to 0.6", 25 in "0.6 to 1", 0 in "at or
  above 1", 0 in "not ordered"; one minus the share: 0 in "below 0.1", 2 in "0.1 to 0.3", 5 in "0.3 to 0.6",
  15 in "0.6 to 1", 1 in "at or above 1", 12 in "not ordered".
- `long` noise at 0.1: key 0.0013 [0.00057, 0.0024]; KL 0.00090 [0.00047, 0.0017]; top 0.99 [0.98, 1.00];
  share 0.76 [0.53, 1.00]; overlap 1.00 [0.50, 1.00]; 30/35, 13/35, 33/35.
- `long` noise at 0.3: key 0.012 [0.0051, 0.022]; KL 0.014 [0.0061, 0.027]; top 0.97 [0.96, 0.99]; share 0.53
  [0.29, 0.75]; overlap 0.71 [0, 1.00]; 35/35, 24/35, 33/35.
- `long` noise at 0.6: key 0.046 [0.020, 0.087]; KL 0.15 [0.052, 0.22]; top 0.91 [0.88, 0.95]; share 0.39
  [0.26, 0.49]; overlap 0.60 [0.30, 0.86]; 35/35, 34/35, 33/35.

**Keys and values, teacher-forced.** As in 0009, with no decode under the two arms: median [p10, p90] over
handoffs, each against FRESH, of the key and value deviations over the matched tokens of the prompt (key,
value) and, over the scored tokens, of the mean KL (KL), the KL at the first token (first) and after it
(rest), top-token agreement (top) and the arm's mean KL over that of REUSE made again (over REUSE); then the
handoffs with FRESH's first token. The summarizer gives the sum of c(REUSE, REUSE) over twice the summed KL
over all scored tokens. At the first scored token and over the tokens after it that figure is computed apart
from the summarizer, from the pass's per-token arrays: per handoff, over the span's scored tokens, the sum of
c(REUSE, REUSE) over twice the summed KL; then the median and the 10th and 90th percentiles over handoffs by
the summarizer's rule. 0009 gives the same two figures for the first reader, by the same rule. They are held
in `summaries/run-a-4b/halves-spans.json`.
- `native` KEYS: key 0.089 [0.053, 0.19]; value 0 [0, 0]; KL 0.12 [0.052, 0.25]; first 0.00070 [1.9e-06,
  0.68]; rest 0.12 [0.048, 0.25]; top 0.93 [0.91, 0.97]; over REUSE 0.81 [0.45, 1.32]; 23 of 25.
- `native` VALUES: key 0 [0, 0]; value 0.11 [0.061, 0.23]; KL 0.16 [0.085, 0.21]; first 0.051 [8.0e-09,
  11.99]; rest 0.14 [0.079, 0.21]; top 0.92 [0.90, 0.95]; over REUSE 1.10 [0.73, 1.40]; 17 of 25.
- `native` REUSE made again: key 0.089 [0.053, 0.19]; value 0.11 [0.061, 0.23]; KL 0.13 [0.078, 0.20]; first
  0.015 [0.00013, 7.99]; rest 0.13 [0.078, 0.20]; 19 of 25. Shares of the variance of REUSE's shift, medians
  taken quantity by quantity: all scored tokens: K 0.67 [0.45, 0.83], V 0.77 [0.57, 1.03], remainder -0.48
  [-0.72, -0.047], "the values carry it"; the first scored token: K 0.82 [0.38, 1.17], V 1.26 [-0.047, 1.79],
  remainder -0.84 [-1.61, 0.15], "each alone carries it"; the tokens after it: K 0.67 [0.45, 0.83], V 0.77
  [0.57, 1.03], remainder -0.48 [-0.72, -0.047], "the values carry it". The sum of c(REUSE, REUSE) over twice
  the summed KL: 0.67 [0.48, 0.97] over all scored tokens; 2.9e-05 [4.4e-07, 0.015] at the first scored token
  and 0.70 [0.55, 0.97] over the tokens after it. The value deviation under REUSE against its mean KL: 0.27
  [-0.11, 0.59] "does not order". FRESH, the mean over the scored tokens of its entropy: 0.21 [0.16, 0.28]
  nats, 1.6e-07 [2.1e-09, 0.00021] at the first scored token and 0.21 [0.16, 0.28] over the tokens after it;
  of its top-token probability: 0.92 [0.90, 0.94], 1.00 [1.00, 1.00] and 0.92 [0.89, 0.94].
- `long` KEYS: key 0.13 [0.057, 0.24]; value 0 [0, 0]; KL 0.12 [0.050, 0.21]; first 0.14 [0.00019, 4.15]; rest
  0.10 [0.047, 0.21]; top 0.93 [0.89, 0.96]; over REUSE 0.75 [0.40, 1.14]; 21 of 35.
- `long` VALUES: key 0 [0, 0]; value 0.15 [0.074, 0.27]; KL 0.19 [0.090, 0.27]; first 11.23 [0.0061, 23.95];
  rest 0.13 [0.088, 0.18]; top 0.91 [0.89, 0.94]; over REUSE 1.10 [0.72, 1.70]; 12 of 35.
- `long` REUSE made again: key 0.13 [0.057, 0.24]; value 0.15 [0.074, 0.27]; KL 0.15 [0.083, 0.22]; first 1.40
  [0.0029, 14.33]; rest 0.14 [0.081, 0.21]; 14 of 35. Shares of the variance of REUSE's shift, medians taken
  quantity by quantity: all scored tokens: K 0.60 [0.44, 0.91], V 0.67 [0.52, 0.92], remainder -0.31 [-0.56,
  -0.21], "split"; the first scored token: K 0.71 [0.16, 2.50], V 1.41 [0.58, 3.61], remainder -1.14 [-4.59,
  -0.24], "each alone carries it"; the tokens after it: K 0.60 [0.44, 0.91], V 0.67 [0.52, 0.92], remainder
  -0.31 [-0.56, -0.20], "split". The sum of c(REUSE, REUSE) over twice the summed KL: 0.66 [0.43, 0.95] over
  all scored tokens; 0.00086 [1.7e-05, 0.12] at the first scored token and 0.74 [0.55, 0.98] over the tokens
  after it. The value deviation under REUSE against its mean KL: 0.25 [-0.11, 0.55] "does not order". FRESH,
  the mean over the scored tokens of its entropy: 0.25 [0.18, 0.34] nats, 0.00013 [3.4e-06, 0.055] at the
  first scored token and 0.25 [0.18, 0.35] over the tokens after it; of its top-token probability: 0.91 [0.87,
  0.93], 1.00 [0.99, 1.00] and 0.91 [0.87, 0.93].

**The two readers, side by side.** The first reader's figures are the published ones 0012 names; the cells are
its 25 and 35 handoffs, every array of the prepared cells equal value for value. Per cell, the first reader's
figure, the second's, and 0012's word. Then, with no word: REUSE's median KL on each and the second over the
first; with the keys fresh, the median over handoffs of the KL over REUSE's made again, on each; and between
the readers, paired by handoff, the rank correlation of the mean KL under REUSE and of the mean key deviation,
each with its interval, 0002's word and the median over handoffs of the second over the first. These intervals
are wide too.
- `native`, 25 handoffs paired, 1,062,519 values equal: the ratio of the median KLs 40.82 and 7.97, "does not
  repeat"; the key deviation against the KL "does not order" (-0.08) and "does not order" (0.25), "repeats";
  the fullest bracket of the noise ruler "0.3 to 0.6" (24 handoffs) and "0.6 to 1" (20), "does not repeat";
  the keys and the values over all scored tokens "split" and "the values carry it", "does not repeat". With no
  word: REUSE's median KL 0.24 and 0.13, the second over the first, of the unrounded medians, 0.5643; with the
  keys fresh 0.86 and 1.10; between the readers, the KL 0.41 [-0.02, 0.74] "does not order", median ratio
  0.66; the key deviation 0.99 [0.93, 1.00] "orders", median ratio 1.21.
- `long`, 35 handoffs paired, 2,983,461 values equal: the ratio of the median KLs 37.40 and 17.27, "repeats";
  the key deviation against the KL "does not order" (0.25) and "does not order" (0.29), "repeats"; the fullest
  bracket of the noise ruler "0.3 to 0.6" (31 handoffs) and "0.6 to 1" (25), "does not repeat"; the keys and
  the values over all scored tokens "split" and "split", "repeats". With no word: REUSE's median KL 0.30 and
  0.15, the second over the first, of the unrounded medians, 0.4917; with the keys fresh 0.88 and 1.10;
  between the readers, the KL 0.43 [0.08, 0.69] "orders weakly", median ratio 0.50; the key deviation 0.98
  [0.94, 0.99] "orders", median ratio 1.19.

**The gold-file reading.** 0010's reading on this reader's decodes, by `python -m passing_check.gold` under
tokenizers 0.23.3 and transformers 5.17.0, with the arm set `two-arm-and-noise` in both cells by 0012's rule,
both reduced-size passes having completed. Counts as in 0011: per row, the handoffs that name a gold file,
those with a FULL match, those whose only matches are ambiguous, those that name every gold path; then, for an
arm, the four against FRESH: kept, lost, gained, neither. The tool printed one line per cell and no decode's
text.
- `native`, 25 handoffs over 16 instances; a gold path has a FULL match in R on 25: the recorded response 24,
  21, 0, 24; FRESH 21, 20, 0, 21; REUSE 20, 19, 0, 20 then 19, 2, 1, 3; RANDOM 5, 5, 0, 5 then 4, 17, 1, 3;
  noise at 0.6 21, 20, 0, 21 then 20, 1, 1, 3; noise at 0.3 22, 22, 0, 22 then 21, 0, 1, 3; noise at 0.1 22,
  22, 0, 22 then 21, 0, 1, 3.
- `long`, 35 handoffs over 21 instances; a gold path has a FULL match in R on 34: the recorded response 32,
  29, 0, 29; FRESH 29, 21, 2, 26; REUSE 21, 19, 2, 18 then 20, 9, 1, 5; RANDOM 3, 3, 0, 3 then 3, 26, 0, 6;
  noise at 0.6 27, 21, 3, 25 then 26, 3, 1, 5; noise at 0.3 27, 21, 2, 25 then 26, 3, 1, 5; noise at 0.1 29,
  21, 1, 26 then 29, 0, 0, 6.
- `native`, REUSE beside noise at 0.1 where FRESH names a gold file: 21 of 25 handoffs, over 15 instances,
  above the floor. "REUSE loses it on more handoffs than the noise does": 2 against 0. Of the 15 instances 2
  vote, 2 for REUSE losing more and 0 for the noise; the exact two-sided sign test reads 0.50. The area under
  the curve of REUSE's mean key deviation as a predictor of "lost" is undefined, 2 of 21 lost.
- `long`, REUSE beside noise at 0.1 where FRESH names a gold file: 29 of 35 handoffs, over 19 instances, above
  the floor. "REUSE loses it on more handoffs than the noise does": 9 against 0. Of the 19 instances 9 vote, 9
  for REUSE losing more and 0 for the noise; the exact two-sided sign test reads 0.0039. The area under the
  curve of REUSE's mean key deviation as a predictor of "lost" is 0.59 (9 of 29 lost).
- `native`, the same counts against the edited files: the recorded response 24, 21, 0, 24; FRESH 22, 21, 0,
  21; REUSE 20, 19, 0, 20 then 19, 3, 1, 2; RANDOM 5, 5, 0, 5 then 4, 18, 1, 2; noise at 0.6 21, 20, 0, 21
  then 20, 2, 1, 2; noise at 0.3 22, 22, 0, 22 then 21, 1, 1, 2; noise at 0.1 23, 23, 0, 22 then 22, 0, 1, 2.
- `long`, the same counts against the edited files: the recorded response 33, 30, 0, 27; FRESH 30, 22, 1, 23;
  REUSE 22, 19, 1, 16 then 21, 9, 1, 4; RANDOM 3, 3, 0, 2 then 3, 27, 0, 5; noise at 0.6 29, 22, 1, 22 then
  28, 2, 1, 4; noise at 0.3 29, 22, 1, 23 then 28, 2, 1, 4; noise at 0.1 30, 22, 1, 23 then 30, 0, 0, 5.

**Against 0012's two expectations.** No wording was changed after the run. First, missed: two of its four
parts did not hold, each in one cell (the ratio in `native`, the factor of two in `long`). The ratio at least
ten in both cells: missed in `native` (7.97) and met in `long` (17.27). The key deviation "does not order" the
KL in both: met ("does not order" and "does not order"). REUSE's median KL within a factor of two of the first
reader's: missed in `long` (0.4917 of it) and met in `native` (0.5643 of it); against the first reader's
medians as 0012 printed them, 0.24 and 0.30, the outcome is the same. With the keys fresh, at least half of
REUSE's KL remains: met (1.10 and 1.10). Second, missed: four of its seven parts did not hold: those two, the
fullest bracket in both cells, and the KL's interval between the readers in `native`. Its further parts: the
fullest bracket of the ruler "0.3 to 0.6" in both cells: missed in both cells ("0.6 to 1" and "0.6 to 1");
between the readers the key deviation "orders" in both: met ("orders" and "orders"); the KL's interval
excludes zero in both: missed in `native` ([-0.02, 0.74]) and met in `long` ([0.08, 0.69]). Of 0012's eight
words, four read "repeats". 0012 stated no expectation for the gold-file reading on this reader.

**Done twice, or outside the letter.** The registered gold-file tool was run on `native` twice on the second
machine: the first run computed the reading and could not write its output to its place, and the second wrote
it. The two outputs are the same bytes (`98cef0eacfc7fb6b151131805f31bcdc4c0a3dcb49c40f74b61b682a2a41ccd8` as
written; the published file is that output with its line ends made line feeds). The reader comparison was run
twice there too: first on this reader's summaries made again on that machine, whose bytes are in no checksum
list, then on the card's own, the files the pull's list names. The two runs' outputs are equal in every value
but the digests of the summaries read: 118 of 124 fields, the other six being those digests. The published
files are the second run's. Seven copies of the output were taken off the card while the run went on: one
after each of the six passes, the last of them after the last pass ended and before the summaries were made,
and one while unit 4 ran; they are so placed by their folders' times on the second machine against the card's
status log, two clocks whose offset was not measured. That none was opened before the last pass ended is
stated here and cannot be shown by a file. Nothing else.

**What this entry does not say.** The second reader is of the first reader's family, with its tokenizer and
chat template, not another family; `long` is beyond the trained context on both. The readings are descriptive:
no hypothesis was registered, and "repeats" is a comparison of two readouts by 0012's rule, not a test. It
reads no resolved task: a summary that names the gold file has not fixed it. Handoffs of an instance are not
independent, so the counts of handoffs carry no test; the gold-file test votes by instance and is read once in
each cell, with no correction registered for the two cells or for the two readers. A decode is capped at 384
tokens, and neither reader was the system's own. The first reader's entries stand as they are.

**Published with this entry.** Under `summaries/run-a-4b/`: this reader's six summaries, the card's own files,
each the file the pull's checksum list names; the two gold-file summaries (`gold-files/`) and the two
reader-comparison files (`readers/`), which are the tools' output as written on the second machine with its
line ends made line feeds and nothing else changed; `halves-spans.json`, the two span figures per handoff;
`SHA256SUMS` (`e8ca2471f86818661bb7dbc3fe0a082d0c8f6542a615889383eba1fef9417534`), which lists those eleven
files; and `pull-SHA256SUMS`, the pull's checksum list named above, which also lists the raw output. The raw
output is not in this repository.

**Status.** `[BASELINE]` Ran as registered; numbers here. No hypothesis was registered, so no verdict is set.
0004, 0006, 0007, 0009, 0011 and 0012 stand unchanged.

### 0014 — 2026-12-23 — A read-out made after the outcomes were read: the keys and the values over REUSE on the tokens after the first

prior-entries-sha256: d7d063448ab718f3a1846072ea1042eca6885f170eec95105541e5fb2b19799b

**What this is.** A read-out on committed summaries, made on 2026-12-23 with every reading of 0004 to 0013
known. It registers nothing and attaches no wording to any figure. No model ran for it and no stored decode
was read: its figures come from the records of the runs 0009 and 0013 report. 0009 and 0013 give, for KEYS and
VALUES, the median over handoffs of the arm's mean KL over that of REUSE made again on all scored tokens
(0008's a and b). They give no such ratio on the tokens after the first scored one, which is the span of the
cells with no wrapper (0008). This entry gives it, in all four cells, never pooled.

**The rule.** Per handoff, from its row in the keys-and-values summary of its cell: the arm's mean KL per
token against FRESH over the scored tokens after the first (`rest_kl`), over the same for REUSE made again.
The scored tokens are the first 256 of the recorded response, or all of it where it is shorter, so the span
is tokens 2 to 256; one handoff of `long` has 239 scored tokens, on both readers. Per cell and arm, the median
with p10 and p90 over handoffs by 0002's rule (lower nearest rank), handoffs weighted equally. It is computed
apart from the summarizer, from the summaries' per-handoff rows.

**What was read.** Four summaries, each as committed. The first reader's, under
`summaries/run-a-raw-and-halves/`, by 0009's digests: `out-native-halves` `55340e7a77f0a9ea` and
`out-long-halves` `4bbe466b97452803`. The second reader's, under `summaries/run-a-4b/` and listed in its
`SHA256SUMS`: `out-native-halves-teacher-forced`
(`ed14ee02f40071c58432e7e57dfd9ca99c331a407aafdad59df42a8a611645d6`) and `out-long-halves-teacher-forced`
(`2354455a0fac9bcec6642cb7a95d35985f8775cb4c5cc2c81d2603e315d62b4c`). The first reader's pass also decoded
under its two arms and the second's did not (0012, 0013); the KL read here is over the recorded response's tokens
on both.

**Checked on each of the four.** Per handoff, the summary's own ratio over all scored tokens equals the arm's
mean KL over that of REUSE made again. Per cell and arm, the median, p10 and p90 of that ratio, made again
from the rows, equal the summary's. Per cell, the median, p10 and p90 of `rest_kl`, made again from the rows
for each arm and for REUSE made again, equal the summary's. None failed.

**The figures.** Median [p10, p90] over handoffs of the ratio on the tokens after the first scored one, for
VALUES and for KEYS; then, already in 0009 and 0013, REUSE made again's mean KL on those tokens and the two
ratios over all scored tokens.
- first reader, `native`, 25 handoffs: VALUES 0.85 [0.69, 1.35]; KEYS 0.64 [0.42, 1.18]. REUSE made again
  0.21 [0.14, 0.36]. Over all scored tokens: VALUES 0.86, KEYS 0.70.
- first reader, `long`, 35 handoffs: VALUES 0.84 [0.61, 1.23]; KEYS 0.62 [0.35, 1.02]. REUSE made again 0.25
  [0.17, 0.41]. Over all scored tokens: VALUES 0.88, KEYS 0.62.
- second reader, `native`, 25 handoffs: VALUES 1.05 [0.77, 1.40]; KEYS 0.83 [0.46, 1.49]. REUSE made again
  0.13 [0.078, 0.20]. Over all scored tokens: VALUES 1.10, KEYS 0.81.
- second reader, `long`, 35 handoffs: VALUES 0.98 [0.74, 1.41]; KEYS 0.77 [0.51, 1.15]. REUSE made again 0.14
  [0.081, 0.21]. Over all scored tokens: VALUES 1.10, KEYS 0.75.

**What this entry does not say.** The span was chosen after every figure above it was known, so this is a
read-out and not a registered reading. No hypothesis, test or expectation is attached. 0008's words are
defined on the shares K and V and are not read again here; these ratios carry no wording, as a and b carry
none. Each ratio is a median of per-handoff ratios, not a ratio of two medians, and the two arms' medians are
taken apart. The brackets are spreads over handoffs, not intervals on the median. The two readers are of one
family, and `long` is beyond the trained context of both (0013). The first pass of this read-out also counted,
per cell, the handoffs whose ratio is above one and those where VALUES reads above KEYS. Those counts are left
out of this entry; the published per-handoff file holds the ratios they are counted from.

**Published with this entry.** `summaries/run-a-halves-after-first/halves-rest-over-reuse.json`
(`e1114002492bdb88e33f234d131abc3bcb752ae1cf7c76ec4791a5a6c1965793`): the two ratios per handoff, the four
cells' figures unrounded, and the digest of each summary read; and its `SHA256SUMS`.

**Status.** `[BASELINE]` Read out as stated; numbers here. No hypothesis was registered, so no verdict is set.
0004 to 0013 stand unchanged.
