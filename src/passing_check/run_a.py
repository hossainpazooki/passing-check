"""Run A: at each handoff, read the reader under a fresh cache, a reused cache and a random cache of the
same size on the key deviation, all on the same prompt.

    python -m passing_check.run_a --prepare   --config C --cell NAME --traces DIR --inputs DIR
    python -m passing_check.run_a --run       --config C --cell NAME --inputs DIR --output DIR [--limit N] [--resume]
    python -m passing_check.run_a --summarize --config C --cell NAME --inputs DIR --output DIR
    python -m passing_check.run_a --run       ... --output DIR2 --scaled S       (the reduced-size pass)
    python -m passing_check.run_a --summarize ... --output DIR2 --main DIR
    python -m passing_check.run_a --run       ... --output DIR3 --repair R       (the repair pass)
    python -m passing_check.run_a --summarize ... --output DIR3 --main DIR --ruler DIR2
    python -m passing_check.run_a --prepare   --config C2 --cell NAME-raw --inputs DIR4 --wrapped INPUTS
    python -m passing_check.run_a --run       --config C2 --cell NAME-raw --inputs DIR4 --output DIR5 [--reuse-only]
    python -m passing_check.run_a --summarize --config C2 --cell NAME-raw --inputs DIR4 --output DIR5 --wrapped INPUTS --main DIR

`--prepare` is CPU only: it finds the handoffs, tokenizes them, aligns sender and receiver, and writes one
input file per handoff with a manifest of digests. `--run` reads nothing but those files. `--summarize`
recomputes every reported number from the files `--run` wrote; no number is carried from the run's own log.

Arms, per handoff, all against FRESH (the reader's own prefill of the receiver prompt R):
  REUSE   the reader's states for the matched tokens, taken from its prefill of the sender context S and
          moved to their positions in R; every other token of R computed against the cache so assembled.
  RANDOM  the fresh states of the matched tokens plus isotropic noise whose size per token, layer and head
          is REUSE's error. It reads the same as REUSE on the key deviation, by construction.
The reduced-size pass reads RANDOM again with its noise shrunk by each scale in S (the same draw, so the
same direction), against the same FRESH: what a small perturbation does to the same readings. It needs no
output of the two-arm run and changes none; its summary checks its fresh decode against that run's.
The repair pass reads REUSE again with a share of its matched tokens taken out of the matched set, so that
the reader computes them like any unmatched token, against the cache assembled so far: the tokens whose
keys deviate most under REUSE, or the same number drawn at random. Its summary places each arm against the
two earlier passes' arms.
A cell with no wrapper (`unwrapped = "NAME"` in its configuration) is the cell NAME read again with R itself as
the prompt: it is prepared from NAME's prepared inputs, so the handoffs, S, the matched tokens and the recorded
response are NAME's. Its prompt may end on a matched token, which is then copied like any other; the reader is
given the first token of the recorded response, the tokens after it are scored, and nothing is decoded. Its
summary sets REUSE's KL beside the two-arm run's on the same tokens.
Controls, on the first handoff of the run order (the largest sender): a second FRESH pass, which must
reproduce the first exactly, and a copy of the reader's own states for a prefix of R, their keys moved to
position 0 and back by the same relocation REUSE uses, which must stay within `control_max_logit_error`.

The receiver prompt is R wrapped in the reader's own chat template as one user message, with the reply
opened and thinking switched off, so the reader answers R's request. The template's tokens are never
matched, so every arm computes the end of the prompt itself and decodes from the bare prompt.

Readings under each arm: the key deviation of the matched tokens; on the recorded response, teacher-forced,
the per-token KL from FRESH and whether the top token agrees; and a greedy decode of a fixed length, which
the summary cuts at the first end-of-turn token and reads without template tokens.
"""
import argparse
import gc
import hashlib
import json
import os
import subprocess
import tomllib
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from passing_check import REPO_ROOT
from passing_check.cache import (compare_logits, construct, continuation_logits, greedy, kept_rows,
                                 key_deviation, matched, prefill, random_candidate, relocate,
                                 relocated_candidate, repair_rows, sharpness, shift_covariance, unrelated_candidate,
                                 validate_pairs, value_deviation)
from passing_check.names import (agreement, common_share, cut_at, distinct_words, first_difference,
                                 grounding, jaccard, named)
from passing_check.stats import make_rng, quantile, summary
from passing_check.traces import load_handoffs, matching_pairs

ARMS = ("reuse", "random")
HALVES = ("keys", "values")
SELECTION_SEED = 1000003     # added to the seed of a random selection, so it is not RANDOM's noise stream


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, body):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(body, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def git_commit():
    """The commit of the tree the run was started from; None outside a git checkout (an unpacked copy)."""
    done = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else None


def load_config(path, cell):
    cfg = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    if cell not in cfg["cells"]:
        raise ValueError(f"no cell {cell!r} in {path}")
    return cfg, cfg["cells"][cell]


def stem_of(handoff_id):
    return handoff_id.replace("/", "__").replace("#", "_sw")


def prepare_unwrapped(args, cfg, cell):
    """A cell with no wrapper, made from the wrapped cell's prepared inputs: the same handoffs, S, matched tokens
    and recorded response, and R without the template's tokens. No trace and no tokenizer is read."""
    if args.wrapped is None:
        raise ValueError("a cell with no wrapper is prepared from the wrapped cell's inputs: pass --wrapped")
    source = json.loads((args.wrapped / "manifest.json").read_text(encoding="utf-8"))
    if source["cell"] != cell["unwrapped"] or (source["model"], source["revision"]) != (cfg["model"], cfg["revision"]):
        raise ValueError(f"--wrapped holds cell {source['cell']!r} of {source['model']}, not the cell this one unwraps")
    head, tail = source["template_head"], source["template_tail"]
    args.inputs.mkdir(parents=True, exist_ok=True)
    if (args.inputs / "manifest.json").exists():
        raise ValueError("a prepared manifest already exists here; it is never overwritten")
    records = []
    for row in source["records"]:
        row = dict(row)
        if not row["excluded"]:
            if digest(args.wrapped / row["file"]) != row["sha256"]:
                raise ValueError(f"wrapped input file differs from its manifest: {row['file']}")
            with np.load(args.wrapped / row["file"], allow_pickle=False) as arrays:
                sender, receiver, pairs, continuation = (arrays[k] for k in ("sender", "receiver", "pairs", "continuation"))
            receiver = receiver[head:len(receiver) - tail]
            pairs = pairs - np.asarray([0, head], dtype=pairs.dtype)
            validate_pairs(sender, receiver, pairs)
            path = args.inputs / row["file"]
            np.savez_compressed(path, sender=sender, receiver=receiver, pairs=pairs, continuation=continuation)
            row.update(wrapped_sha256=row["sha256"], sha256=digest(path), receiver_tokens=int(len(receiver)),
                       ends_matched=bool(pairs[-1, 1] == len(receiver) - 1))
        records.append(row)
    manifest = {"config_sha256": digest(args.config), "cell": args.cell, "model": cfg["model"],
                "revision": cfg["revision"], "template_head": 0, "template_tail": 0,
                "unwrapped": {"cell": source["cell"], "manifest_sha256": digest(args.wrapped / "manifest.json"),
                              "template_head": head, "template_tail": tail},
                "stop_ids": source["stop_ids"], "observed": len(records),
                "included": sum(not r["excluded"] for r in records), "records": records}
    write(args.inputs / "manifest.json", manifest)
    print(f"prepared {manifest['included']} of {manifest['observed']} handoffs for cell {args.cell}, "
          f"{sum(r.get('ends_matched', False) for r in records)} ending on a matched token")


def prepare(args, cfg, cell):
    if "unwrapped" in cell:
        return prepare_unwrapped(args, cfg, cell)
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg["revision"])
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False)      # noqa: E731
    mark = "\x00RECEIVER\x00"
    before, after = tokenizer.apply_chat_template([{"role": "user", "content": mark}], tokenize=False,
                                                  add_generation_prompt=True, enable_thinking=False).split(mark)
    head, tail = encode(before), encode(after)
    if not tail:
        raise ValueError("the chat template adds nothing after the user message; the prompt's end would be copied")
    submissions = sorted(p for p in Path(args.traces).iterdir() if p.is_dir() and cfg["submission_match"] in p.name)
    if not submissions:
        raise ValueError(f"no submission folder matching {cfg['submission_match']!r} under {args.traces}")
    args.inputs.mkdir(parents=True, exist_ok=True)
    if (args.inputs / "manifest.json").exists():
        raise ValueError("a prepared manifest already exists here; it is never overwritten")
    records = []
    room = cfg["continuation_tokens"] + cfg["decode_tokens"]
    for h in load_handoffs(submissions):
        sender, body = encode(h.sender_text), encode(h.receiver_text)
        receiver = head + body + tail
        continuation = encode(h.response_text)[:cfg["continuation_tokens"]]
        row = {"handoff": h.handoff_id, "sender_model": h.sender_model, "receiver_model": h.receiver_model,
               "sender_tokens": len(sender), "receiver_tokens": len(receiver),
               "continuation_tokens": len(continuation), "excluded": True, "reason": None, "file": None}
        if not body:
            row["reason"] = "the receiver prompt is empty in the trace"
        elif len(sender) > cell["context_cap"] or len(receiver) + room > cell["context_cap"]:
            row["reason"] = f"sender, or receiver plus continuation, exceeds the cell's cap {cell['context_cap']}"
        elif max(len(sender), len(receiver)) <= cell.get("context_floor", 0):
            row["reason"] = f"sender and receiver both within the cell's floor {cell['context_floor']}"
        elif len(continuation) < 2:
            row["reason"] = "fewer than two tokens of recorded response"
        else:
            pairs = matching_pairs(sender, body)
            pairs[:, 1] += len(head)          # positions in the wrapped prompt; the template is never matched
            if len(pairs) < 2:
                row["reason"] = "fewer than two matched tokens"
            else:
                sender, receiver = np.asarray(sender, np.int64), np.asarray(receiver, np.int64)
                validate_pairs(sender, receiver, pairs)
                path = args.inputs / f"{stem_of(h.handoff_id)}.npz"
                np.savez_compressed(path, sender=sender, receiver=receiver, pairs=pairs,
                                    continuation=np.asarray(continuation, np.int64))
                row.update(excluded=False, file=path.name, sha256=digest(path), matched_tokens=int(len(pairs)))
        records.append(row)
    stop_ids = sorted(int(i) for i in tokenizer.convert_tokens_to_ids(cfg["stop_tokens"]))
    manifest = {"config_sha256": digest(args.config), "cell": args.cell, "model": cfg["model"],
                "revision": cfg["revision"], "template_head": len(head), "template_tail": len(tail),
                "stop_ids": stop_ids, "observed": len(records),
                "included": sum(not r["excluded"] for r in records), "records": records}
    write(args.inputs / "manifest.json", manifest)
    print(f"prepared {manifest['included']} of {manifest['observed']} handoffs for cell {args.cell}")


def checked_manifest(args):
    manifest = json.loads((args.inputs / "manifest.json").read_text(encoding="utf-8"))
    if manifest["config_sha256"] != digest(args.config) or manifest["cell"] != args.cell:
        raise ValueError("the configuration or the cell changed after preparation")
    for row in manifest["records"]:
        if not row["excluded"] and digest(args.inputs / row["file"]) != row["sha256"]:
            raise ValueError(f"input file differs from the manifest: {row['file']}")
    return manifest


def run_order(manifest):
    # The largest sender first, as the memory probe and the home of the controls; then by handoff id.
    rows = sorted((r for r in manifest["records"] if not r["excluded"]), key=lambda r: r["handoff"])
    if not rows:
        raise ValueError("the prepared cell holds no included handoff")
    largest = max(rows, key=lambda r: r["sender_tokens"])
    return [largest] + [r for r in rows if r is not largest]


def load_model(cfg, cell, device):
    model_cfg = AutoConfig.from_pretrained(cfg["model"], revision=cfg["revision"])
    if "rope" in cell:
        model_cfg.rope_parameters = {**model_cfg.rope_parameters, **cell["rope"]}
        model_cfg.max_position_embeddings = cell["context_cap"]
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], revision=cfg["revision"], config=model_cfg,
                                                 dtype=torch.float32, attn_implementation="sdpa")
    return model.eval().to(device)


def scaled_scales(args):
    """The noise scales of the reduced-size pass; () for the two-arm run."""
    if args.scaled is None:
        return ()
    scales = tuple(tomllib.loads(Path(args.scaled).read_text(encoding="utf-8"))["scales"])
    if not scales or any(not 0 < s < 1 for s in scales) or len(set(scales)) != len(scales):
        raise ValueError("scales must be distinct and lie strictly between 0 and 1")
    return scales


def repair_plan(args):
    """The arms of the repair pass as (name, percent of the matched set, drawn at random); () otherwise."""
    if args.repair is None:
        return ()
    if args.scaled is not None:
        raise ValueError("--scaled and --repair are two passes; give one")
    body = tomllib.loads(Path(args.repair).read_text(encoding="utf-8"))
    ranked, drawn = tuple(body["budgets_percent"]), tuple(body["random_budgets_percent"])
    for values in (ranked, drawn):
        if (any(isinstance(v, bool) or not isinstance(v, int) or not 0 < v < 100 for v in values)
                or len(set(values)) != len(values)):
            raise ValueError("budgets must be distinct whole percents strictly between 0 and 100")
    if not ranked or not set(drawn) <= set(ranked):
        raise ValueError("at least one ranked budget is needed, and a random selection only at a ranked budget")
    return (tuple((f"repair_{p}", p, False) for p in ranked)
            + tuple((f"select_random_{p}", p, True) for p in drawn))


def preserved(kept, of):
    """The registered wording for the number of handoffs whose decode is identical to FRESH's."""
    if 10 * kept >= 9 * of:
        return "preserved"
    return "not preserved" if 2 * kept <= of else "partly preserved"


def first_and_rest(kl, top1):
    """The first scored token, which is predicted from the prompt alone, apart from the tokens after it."""
    return {"mean_kl": float(kl.mean()), "first_kl": float(kl[0]), "rest_kl": float(kl[1:].mean()),
            "first_agrees": bool(top1[0])}


def bracket(value, references, scales):
    """Where REUSE's value falls against the same handoff's noise arms, given smallest noise first:
    "below 0.1", "0.1 to 0.3", "0.3 to 1" or "at or above 1" for scales (0.1, 0.3, 1). "not ordered" when
    an arm's own value is below a smaller arm's, so no bracket exists; equal arms count as ordered."""
    if any(later < earlier for earlier, later in zip(references, references[1:])):
        return "not ordered"
    place = sum(value >= reference for reference in references)
    if place == 0:
        return f"below {scales[0]:g}"
    if place == len(scales):
        return f"at or above {scales[-1]:g}"
    return f"{scales[place - 1]:g} to {scales[place]:g}"


def read_arm(model, cache, prompt_logits, continuation, cfg):
    """Teacher-forced logits for every token of the recorded response (the first from the logits after the
    prompt), then the cache cut back to the prompt and a greedy decode from the bare prompt. In a cell with no
    wrapper there are no logits after the prompt: the first token is given, the tokens after it are scored, and
    no decode is read (None)."""
    scored = continuation_logits(model, cache, continuation, cfg["continuation_chunk"])
    if prompt_logits is None:
        return scored, None
    logits = torch.cat((prompt_logits[None], scored))
    cache.crop(-(len(continuation) - 1))
    return logits, greedy(model, cache, prompt_logits, cfg["decode_tokens"])


def read_candidates(model, cfg, arms, scales, receiver, pairs, continuation, fresh_states, fresh_logits,
                    fresh_decode, reused, candidates, freq, controls, stop, raw=False):
    """The two-arm run and the reduced-size pass on one handoff: each arm is a full set of states for M. With
    `raw` (a cell with no wrapper) the prompt may end on a copied token and no decode is read or stored."""
    # The unrelated-token anchor: each matched token's fresh key against another matched token's.
    shifted = unrelated_candidate(fresh_states, pairs, freq)
    outputs = {"continuation": continuation,
               "unrelated_key": key_deviation(fresh_states, shifted, pairs, freq).mean((1, 2))}
    if raw:
        outputs |= {f"fresh_{name}": values for name, values in sharpness(fresh_logits).items()}
    else:
        outputs["fresh_decode"] = fresh_decode
    del shifted
    deviation = {arm: key_deviation(fresh_states, candidates[arm], pairs, freq) for arm in arms}
    reuse_deviation = deviation["reuse"] if "reuse" in deviation else key_deviation(fresh_states, reused, pairs, freq)
    # Two controls on every handoff, before any output is read under an arm. A first-layer key depends on
    # its token and its position only, so with position removed REUSE's must equal FRESH's; a wrong rotary
    # schedule shows here. And RANDOM must read as REUSE on the key deviation, or the contrast is void.
    controls["layer0_reuse_key"] = float(reuse_deviation[:, 0].max())
    if scales:
        # A scaled arm must read scale squared times REUSE on the key deviation: 1.0 here means it does.
        controls["scaled_key_ratio"] = {arm: float(deviation[arm].mean() / reuse_deviation.mean() / s ** 2)
                                        for arm, s in zip(arms, scales)}
        ratios = list(controls["scaled_key_ratio"].values())
    elif "random" in deviation:
        controls["random_key_ratio"] = float(deviation["random"].mean() / deviation["reuse"].mean())
        ratios = [controls["random_key_ratio"]]
    else:
        ratios = []                 # REUSE read alone: there is no random arm to match
    if controls["layer0_reuse_key"] > cfg["layer0_key_limit"]:
        stop(f"REUSE's first-layer keys differ from FRESH's after position is removed: {controls}")
    if any(abs(ratio - 1) > cfg["key_match_relative"] for ratio in ratios):
        stop(("the random arm does not match the reused cache on the key deviation" if not scales else
              "a scaled arm is not its scale squared of the reused cache on the key deviation") + f": {controls}")
    if scales:
        outputs["reuse_key"] = reuse_deviation.mean((1, 2))
    for arm in arms:
        outputs[f"{arm}_key"] = deviation[arm].mean((1, 2))
        cache, at_end = construct(model, receiver, pairs, candidates[arm], cfg["chunk_tokens"], end_logits=not raw)
        logits, decoded = read_arm(model, cache, at_end, continuation, cfg)
        compared = compare_logits(fresh_logits, logits)
        outputs.update({f"{arm}_kl": compared["kl"], f"{arm}_top1_agrees": compared["top1_agrees"]})
        if not raw:
            outputs[f"{arm}_decode"] = decoded
        del cache, logits
        gc.collect()
    return outputs


def read_repairs(model, cfg, plan, index, receiver, pairs, continuation, fresh_states, fresh_logits, fresh_decode,
                 reused, freq, controls, stop):
    """The repair pass on one handoff. An arm takes some matched tokens out of the matched set: the reader
    computes them in the order of the prompt against the cache assembled so far, as it computes every unmatched
    token, and the other matched tokens keep REUSE's states."""
    reuse_deviation = key_deviation(fresh_states, reused, pairs, freq)
    controls["layer0_reuse_key"] = float(reuse_deviation[:, 0].max())
    if controls["layer0_reuse_key"] > cfg["layer0_key_limit"]:
        stop(f"REUSE's first-layer keys differ from FRESH's after position is removed: {controls}")
    score = reuse_deviation.mean((1, 2))            # what the ranked selection ranks: it reads the fresh states
    outputs = {"continuation": continuation, "fresh_decode": fresh_decode, "reuse_key": score,
               "unrelated_key": key_deviation(fresh_states, unrelated_candidate(fresh_states, pairs, freq),
                                              pairs, freq).mean((1, 2))}

    def read(keep):
        cache, at_end = construct(model, receiver, pairs[keep], kept_rows(reused, keep), cfg["chunk_tokens"])
        # Every matched token's key as it stands in the assembled cache, the recomputed ones among them.
        key = key_deviation(fresh_states, matched(cache, pairs[:, 1]), pairs, freq).mean((1, 2))
        logits, decoded = read_arm(model, cache, at_end, continuation, cfg)
        return key, compare_logits(fresh_logits, logits), decoded
    if index == 0:
        # With every matched token taken out nothing is reused, so the arm must be FRESH again, exactly.
        key, compared, decoded = read(repair_rows(score, 100))
        controls["all_recomputed"] = {"max_logit_error": compared["max_logit_error"],
                                      "decode_identical": bool(np.array_equal(fresh_decode, decoded)),
                                      "key_max": float(key.max())}
        if compared["max_logit_error"] != 0 or not controls["all_recomputed"]["decode_identical"]:
            stop(f"a repair of every matched token is not the fresh pass: {controls}")
    for arm, percent, drawn in plan:
        keep = repair_rows(score, percent, make_rng(cfg["seed"] + index + SELECTION_SEED) if drawn else None)
        key, compared, decoded = read(keep)
        outputs.update({f"{arm}_key": key, f"{arm}_kl": compared["kl"], f"{arm}_top1_agrees": compared["top1_agrees"],
                        f"{arm}_decode": decoded, f"{arm}_recomputed": np.flatnonzero(~keep)})
        gc.collect()
    return outputs


def halves_plan(args):
    """Whether the keys-and-values pass decodes under its two arms (its file's `decode`); None for another pass."""
    if args.halves is None:
        return None
    if args.scaled is not None or args.repair is not None:
        raise ValueError("--scaled, --repair and --halves are three passes; give one")
    decode = tomllib.loads(Path(args.halves).read_text(encoding="utf-8"))["decode"]
    if not isinstance(decode, bool):
        raise ValueError("decode must be true or false")
    return decode


def read_halves(model, cfg, decode, receiver, pairs, continuation, fresh_states, fresh_logits, fresh_decode, reused,
                freq, controls, stop):
    """The keys-and-values pass on one handoff. KEYS: REUSE's keys for the matched tokens with FRESH's values;
    VALUES: FRESH's keys with REUSE's values. REUSE itself is assembled again and read teacher-forced, with no
    decode, so that its logits stand beside the two arms' and the shift under each can be set against its own."""
    candidates = {"keys": [(k, v) for (k, _), (_, v) in zip(reused, fresh_states, strict=True)],
                  "values": [(k, v) for (k, _), (_, v) in zip(fresh_states, reused, strict=True)],
                  "reuse": reused}
    key = {arm: key_deviation(fresh_states, states, pairs, freq) for arm, states in candidates.items()}
    value = {arm: value_deviation(fresh_states, states) for arm, states in candidates.items()}
    controls["layer0_reuse_key"] = float(key["reuse"][:, 0].max())
    # Each arm must be the half it is named for, exactly: KEYS reads REUSE's keys and FRESH's values, VALUES the
    # other way round.
    controls["halves"] = {"keys_key_is_reuse": bool(np.array_equal(key["keys"], key["reuse"])),
                          "keys_value_max": float(value["keys"].max()),
                          "values_key_max": float(key["values"].max()),
                          "values_value_is_reuse": bool(np.array_equal(value["values"], value["reuse"]))}
    if controls["layer0_reuse_key"] > cfg["layer0_key_limit"]:
        stop(f"REUSE's first-layer keys differ from FRESH's after position is removed: {controls}")
    if controls["halves"] != {"keys_key_is_reuse": True, "keys_value_max": 0.0, "values_key_max": 0.0,
                              "values_value_is_reuse": True}:
        stop(f"an arm is not the half it is named for: {controls}")
    outputs = {"continuation": continuation, "fresh_decode": fresh_decode,
               "unrelated_key": key_deviation(fresh_states, unrelated_candidate(fresh_states, pairs, freq),
                                              pairs, freq).mean((1, 2))}
    outputs |= {f"fresh_{name}": values for name, values in sharpness(fresh_logits).items()}
    logits = {}
    for arm, states in candidates.items():
        outputs[f"{arm}_key"], outputs[f"{arm}_value"] = key[arm].mean((1, 2)), value[arm].mean((1, 2))
        cache, at_end = construct(model, receiver, pairs, states, cfg["chunk_tokens"])
        if decode and arm != "reuse":
            logits[arm], outputs[f"{arm}_decode"] = read_arm(model, cache, at_end, continuation, cfg)
        else:
            logits[arm] = torch.cat((at_end[None], continuation_logits(model, cache, continuation, cfg["continuation_chunk"])))
        compared = compare_logits(fresh_logits, logits[arm])
        outputs.update({f"{arm}_kl": compared["kl"], f"{arm}_top1_agrees": compared["top1_agrees"]})
        del cache
        gc.collect()
    for arm in candidates:
        outputs[f"cov_{arm}_reuse"] = shift_covariance(fresh_logits, logits[arm], logits["reuse"])
    return outputs


def run(args, cfg, cell, manifest):
    device = torch.device(args.device)
    if device.type == "cuda":
        # Set before any CUDA tensor exists; deterministic cuBLAS refuses GEMMs otherwise.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True)
    scales = scaled_scales(args)
    arms = tuple(f"random_{s:g}" for s in scales) if scales else ARMS
    plan = repair_plan(args)
    if plan:
        arms = tuple(name for name, _, _ in plan)
    raw, halves = "unwrapped" in cell, halves_plan(args)
    if raw and (scales or plan or halves is not None):
        raise ValueError("a cell with no wrapper reads REUSE and RANDOM only; --scaled, --repair and --halves read a wrapped cell")
    if args.reuse_only and not raw:
        raise ValueError("--reuse-only is the reduced form of a cell with no wrapper")
    if raw:
        arms = ("reuse",) if args.reuse_only else ARMS
    if halves is not None:
        arms = HALVES
    model = load_model(cfg, cell, device)
    freq = model.model.rotary_emb.inv_freq.detach().cpu()
    args.output.mkdir(parents=True, exist_ok=True)
    report_path = args.output / "report.json"
    identity = {"config_sha256": digest(args.config), "manifest_sha256": digest(args.inputs / "manifest.json"),
                "code_sha256": {p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
                "scaled_sha256": digest(args.scaled) if scales else None,
                "transformers": transformers.__version__, "torch": torch.__version__, "device": str(device),
                "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None}
    if plan:
        identity["repair_sha256"] = digest(args.repair)
        identity["numpy"] = np.__version__      # a random selection is a draw from this numpy's stream
    if raw:
        identity["reuse_only"] = bool(args.reuse_only)
    if halves is not None:
        identity["halves_sha256"] = digest(args.halves)
    order = run_order(manifest)
    if report_path.exists():
        if not args.resume:
            raise ValueError("the output holds a run; pass --resume to verify and continue it")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report["identity"] != identity:
            raise ValueError("resume refused: code, inputs, configuration, runtime or device differ")
        if report.get("failed"):
            raise ValueError(f"resume refused: a control failed on {report['failed']['handoff']} and the run "
                             "stopped there; a failed control is not passed over")
    else:
        report = {"identity": identity, "cell": args.cell, "arms": list(arms),
                  "git_commit": git_commit(),
                  "inv_freq_sha256": hashlib.sha256(freq.numpy().tobytes()).hexdigest(),
                  "run_order": [r["handoff"] for r in order], "scores": {}, "complete": False}
        if plan or raw or halves is not None:
            report["pass"] = "repair" if plan else "raw" if raw else "halves"
        write(report_path, report)
    for index, record in enumerate(order[:args.limit] if args.limit else order):
        hid = record["handoff"]
        if hid in report["scores"]:
            continue
        with np.load(args.inputs / record["file"], allow_pickle=False) as arrays:
            sender, receiver, pairs, continuation = (arrays[k] for k in ("sender", "receiver", "pairs", "continuation"))
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        def fresh_pass():
            # With no wrapper the prompt's last token may be a copied one under an arm, so no arm reads the logits
            # after the prompt; FRESH does not either.
            if raw:
                return prefill(model, receiver, cfg["chunk_tokens"]), None
            return prefill(model, receiver, cfg["chunk_tokens"], last_logits=True)
        cache, at_end = fresh_pass()
        fresh_states = matched(cache, pairs[:, 1])
        fresh_logits, fresh_decode = read_arm(model, cache, at_end, continuation, cfg)
        del cache
        controls = {}

        def stop(message):
            # A failed control is written before the run stops; a resume refuses while it is recorded.
            report["failed"] = {"handoff": hid, "message": message, "controls": controls}
            write(report_path, report)
            raise ValueError(message)
        if index == 0:
            repeat_logits, repeat_decode = read_arm(model, *fresh_pass(), continuation, cfg)
            controls["fresh_repeat"] = {"max_logit_error": compare_logits(fresh_logits, repeat_logits)["max_logit_error"]}
            if not raw:
                controls["fresh_repeat"]["decode_identical"] = bool(np.array_equal(fresh_decode, repeat_decode))
            prefix_n = min(cfg["prefix_control_tokens"], len(receiver) - 1)
            prefix_pairs = np.column_stack((np.arange(prefix_n), np.arange(prefix_n)))
            prefix_states = matched(prefill(model, receiver[:prefix_n], cfg["chunk_tokens"]), np.arange(prefix_n))
            # Out to position 0 and back: the copy then also passes through the relocation arithmetic.
            there, zero = np.arange(prefix_n), np.zeros(prefix_n, dtype=np.int64)
            prefix_states = [(relocate(relocate(k, there, zero, freq), zero, there, freq), v) for k, v in prefix_states]
            copied = construct(model, receiver, prefix_pairs, prefix_states, cfg["chunk_tokens"], end_logits=not raw)
            copy_logits, _ = read_arm(model, *copied, continuation, cfg)
            controls["prefix_copy"] = {"max_logit_error": compare_logits(fresh_logits, copy_logits)["max_logit_error"],
                                       "tokens": int(prefix_n)}
            del copied, prefix_states
            if controls["fresh_repeat"]["max_logit_error"] != 0 or not controls["fresh_repeat"].get("decode_identical", True):
                stop(f"the fresh repeat is not exact: {controls}")
            if controls["prefix_copy"]["max_logit_error"] > cfg["control_max_logit_error"]:
                stop(f"the prefix copy moved the output: {controls}")
        source = matched(prefill(model, sender, cfg["chunk_tokens"]), pairs[:, 0])
        reused = relocated_candidate(source, pairs, freq)
        del source
        outputs = candidates = None
        if plan:
            outputs = read_repairs(model, cfg, plan, index, receiver, pairs, continuation, fresh_states, fresh_logits,
                                   fresh_decode, reused, freq, controls, stop)
        elif halves is not None:
            outputs = read_halves(model, cfg, halves, receiver, pairs, continuation, fresh_states, fresh_logits,
                                  fresh_decode, reused, freq, controls, stop)
        elif scales:
            # The two-arm run's own draw for this handoff, shrunk: each arm lies along RANDOM's direction.
            candidates = {arm: random_candidate(fresh_states, reused, make_rng(cfg["seed"] + index), s)
                          for arm, s in zip(arms, scales)}
        else:
            candidates = {"reuse": reused}
            if "random" in arms:
                candidates["random"] = random_candidate(fresh_states, reused, make_rng(cfg["seed"] + index))
        if candidates is not None:
            outputs = read_candidates(model, cfg, arms, scales, receiver, pairs, continuation, fresh_states,
                                      fresh_logits, fresh_decode, reused, candidates, freq, controls, stop, raw=raw)
        destination = args.output / record["file"]
        np.savez_compressed(destination, **outputs)
        report["scores"][hid] = {"file": destination.name, "sha256": digest(destination), "controls": controls,
                                 "peak_allocated_GiB": torch.cuda.max_memory_allocated(device) / 2**30
                                 if device.type == "cuda" else None}
        report["complete"] = len(report["scores"]) == len(order)
        write(report_path, report)
        print(f"{len(report['scores'])}/{len(order)} {hid}", flush=True)
        del candidates, reused, fresh_states, fresh_logits


def ranks(values):
    """Average ranks, 1-based, ties sharing the mean of their positions."""
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="stable")
    out = np.empty(len(values))
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and values[order[j + 1]] == values[order[i]]:
            j += 1
        out[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return out


def spearman(x, y):
    """Rank correlation; None when either side is constant."""
    rx, ry = ranks(x), ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def auc(score, positive):
    """Probability that a positive case outscores a negative one, ties counting half; None without both."""
    score, positive = np.asarray(score, dtype=np.float64), np.asarray(positive, dtype=bool)
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if not n_pos or not n_neg:
        return None
    return float((ranks(score)[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def bootstrap(fn, columns, rng, reps):
    """Percentile interval of fn over resampled rows; resamples where fn is undefined are dropped and counted."""
    n = len(columns[0])
    values = []
    for _ in range(reps):
        rows = rng.integers(0, n, n)
        value = fn(*(np.asarray(c)[rows] for c in columns))
        if value is not None:
            values.append(value)
    if not values:
        return {"low": None, "high": None, "defined": 0, "reps": reps}
    return {"low": quantile(values, 0.025), "high": quantile(values, 0.975), "defined": len(values), "reps": reps}


def ordering(rho, interval):
    """The registered wording for a rank correlation and its percentile interval."""
    if rho is None or interval["low"] is None:
        return "undefined"
    if interval["low"] <= 0 <= interval["high"]:
        return "does not order"
    if rho < 0:
        return "orders in reverse"
    return "orders" if rho >= 0.5 else "orders weakly"


def earlier_readings(folder, report, name, hid, fresh_decode, fresh_ids, stop_ids, label):
    """One handoff's readings under an earlier pass's arms, from that pass's output: refused unless the file is
    the one its report records and its FRESH decode is this pass's."""
    score = report["scores"].get(hid)
    if score is None or not (folder / name).exists() or digest(folder / name) != score["sha256"]:
        raise ValueError(f"the output for {hid} under {label} is missing or differs from that pass's report")
    with np.load(folder / name, allow_pickle=False) as out:
        if not np.array_equal(out["fresh_decode"], fresh_decode):
            raise ValueError(f"the fresh decode differs from the one under {label}: {hid}")
        read = {}
        for arm in report.get("arms", ARMS):
            ids = cut_at(out[f"{arm}_decode"], stop_ids)
            read[arm] = first_and_rest(out[f"{arm}_kl"], out[f"{arm}_top1_agrees"]) | {
                "key_mean": float(out[f"{arm}_key"].mean()), "common_share": common_share(fresh_ids, ids),
                "identical": fresh_ids == ids}
    return read


def place_repairs(row, out, arms, beside, cfg, hid, index):
    """Add to a handoff's row what only the repair pass reads: the first scored token apart from the rest, the
    number of tokens each arm recomputed, and where each arm falls against this handoff's own noise arms.
    `index` is the handoff's place in the run order, which seeds a random selection."""
    noise = sorted((a for a in beside if a.startswith("random_")), key=lambda a: float(a.removeprefix("random_")))
    if "reuse" not in beside or "random" not in beside or not noise:
        raise ValueError("the earlier passes must hold REUSE, RANDOM and at least one reduced-size arm")
    reuse_key = float(out["reuse_key"].mean())
    if abs(reuse_key - beside["reuse"]["key_mean"]) > cfg["key_match_relative"] * beside["reuse"]["key_mean"]:
        raise ValueError(f"REUSE's key deviation differs from the two-arm run's: {hid}")
    ruler, sizes = noise + ["random"], [float(a.removeprefix("random_")) for a in noise] + [1.0]
    row["reuse_key_mean"] = reuse_key
    row["beside"] = {arm: beside[arm] for arm in ["reuse", *ruler]}
    score = out["reuse_key"]
    if len(score) != row["matched"]:
        raise ValueError(f"REUSE's stored key deviation does not cover the matched tokens: {hid}")
    for arm in arms:
        percent, taken = int(arm.rsplit("_", 1)[1]), out[f"{arm}_recomputed"]
        count = len(taken)
        if count != -(-row["matched"] * percent // 100):
            raise ValueError(f"an arm did not recompute its budget of matched tokens: {hid} {arm}")
        # Which tokens, not only how many: the selection is made again here from what the run stored.
        drawn = arm.startswith("select_random_")
        again = np.flatnonzero(~repair_rows(score, percent, make_rng(cfg["seed"] + index + SELECTION_SEED) if drawn else None))
        same = bool(np.array_equal(np.sort(taken), again))
        if drawn:
            # A draw depends on the random stream of the numpy that made it, which the repository does not pin.
            # So the refusal rests only on what no stream can change; whether the stored set is the draw made
            # again here is recorded, not required.
            if len(np.unique(taken)) != count or (count and (taken.min() < 0 or taken.max() >= row["matched"])):
                raise ValueError(f"a random selection repeats a token or leaves the matched tokens: {hid} {arm}")
        elif not same:
            raise ValueError(f"an arm did not recompute the tokens its rule selects: {hid} {arm}")
        row[arm] |= first_and_rest(out[f"{arm}_kl"], out[f"{arm}_top1_agrees"]) | {"recomputed": count}
        if drawn:
            row[arm]["drawn_as_seeded"] = same
        row[arm]["bracket"] = {
            "mean_kl": bracket(row[arm]["mean_kl"], [beside[a]["mean_kl"] for a in ruler], sizes),
            "one_minus_common_share": bracket(1 - row[arm]["common_share"],
                                              [1 - beside[a]["common_share"] for a in ruler], sizes)}


def summarize_repairs(args, report, order, scored, rows, arms, table, fresh, names_reported, degenerate):
    """The repair pass's summary: each arm's readings, the earlier passes' arms beside them, where each arm
    falls against those, and the registered wording for its decode."""
    if not names_reported:
        for arm in arms:
            for field in ("overlap", "grounding", "names", "named_set_changed"):
                table[arm][field] = None
            for r in rows:
                for field in ("overlap", "grounding", "names", "set_changed"):
                    r[arm][field] = None
        fresh["names"] = fresh["grounding"] = None
        for r in rows:
            r["fresh"]["names"] = r["fresh"]["grounding"] = None
    for arm in arms:
        kept = sum(r[arm]["identical"] for r in rows)
        table[arm] |= {"first_kl": summary([r[arm]["first_kl"] for r in rows]),
                       "rest_kl": summary([r[arm]["rest_kl"] for r in rows]),
                       "first_token_agrees": sum(r[arm]["first_agrees"] for r in rows),
                       "recomputed": summary([r[arm]["recomputed"] for r in rows]),
                       "decode_kept": kept, "decode": preserved(kept, len(rows))}
        if arm.startswith("select_random_"):
            # The number of handoffs whose stored draw is the one this numpy makes again from the seed.
            table[arm]["drawn_as_seeded"] = sum(r[arm]["drawn_as_seeded"] for r in rows)
    beside = {arm: {field: summary([r["beside"][arm][field] for r in rows])
                    for field in ("key_mean", "mean_kl", "first_kl", "rest_kl", "common_share")}
              | {"first_token_agrees": sum(r["beside"][arm]["first_agrees"] for r in rows),
                 "decode_kept": sum(r["beside"][arm]["identical"] for r in rows)}
              for arm in rows[0]["beside"]}
    brackets = {arm: {reading: {label: sum(r[arm]["bracket"][reading] == label for r in rows)
                                for label in sorted({r[arm]["bracket"][reading] for r in rows})}
                      for reading in ("mean_kl", "one_minus_common_share")} for arm in arms}
    body = {"cell": report["cell"], "pass": "repair", "arms": list(arms), "complete": report["complete"],
            "failed": report.get("failed"), "scored": len(rows), "registered": len(order),
            "names_reported": names_reported, "fresh_degenerate": degenerate, "checked_against_main": True,
            "numpy": {"run": report["identity"].get("numpy"), "summary": np.__version__},
            "controls": report["scores"][scored[0]]["controls"],
            "reuse_key_mean": summary([r["reuse_key_mean"] for r in rows]),
            "fresh": fresh, "table": table, "beside": beside, "brackets": brackets, "handoffs": rows}
    write(args.output / "summary.json", body)
    return body


def gap_wording(closed):
    """The registered wording for the share of the gap to the outside figure that taking the wrapper off closes."""
    if closed >= 0.8:
        return "accounts for the gap"
    return "accounts for part of the gap" if closed >= 0.2 else "does not account for the gap"


def carry_wording(keys, values):
    """The registered wording for the two shares of the variance of REUSE's shift, with 0.7 as the cut on each.
    With both at least 0.7 the remainder is negative: either half alone gives most of the shift."""
    if keys >= 0.7 and values >= 0.7:
        return "each alone carries it"
    if keys >= 0.7:
        return "the keys carry it"
    return "the values carry it" if values >= 0.7 else "split"


def summarize_unwrapped(args, cfg, manifest, report, order, scored):
    """A cell with no wrapper: REUSE and RANDOM on the tokens after the first of the recorded response, FRESH's
    entropy and top-token probability, and REUSE's KL beside the wrapped cell's two-arm run on the same tokens.
    Refused unless each handoff's sender, matched tokens and recorded response are the wrapped cell's and its
    prompt is that cell's prompt without the template."""
    cell = cfg["cells"][args.cell]
    if args.wrapped is None or args.main is None:
        raise ValueError("a cell with no wrapper is summarized against the wrapped cell: pass --wrapped (its prepared "
                         "inputs) and --main (its two-arm run's output)")
    source = manifest["unwrapped"]
    if digest(args.wrapped / "manifest.json") != source["manifest_sha256"]:
        raise ValueError("--wrapped is not the prepared input this cell was made from")
    main_report = json.loads((args.main / "report.json").read_text(encoding="utf-8"))
    if (tuple(main_report.get("arms", ARMS)) != ARMS or "pass" in main_report
            or main_report["identity"]["manifest_sha256"] != source["manifest_sha256"]):
        raise ValueError("--main must be the two-arm run's output on the wrapped cell's prepared inputs")
    head, tail = source["template_head"], source["template_tail"]
    arms, outside = tuple(report["arms"]), cell.get("outside_mean_kl")
    rows = []
    for hid in scored:
        result, main_score = report["scores"][hid], main_report["scores"].get(hid)
        if digest(args.output / result["file"]) != result["sha256"]:
            raise ValueError(f"output file differs from the report: {result['file']}")
        if main_score is None or digest(args.main / result["file"]) != main_score["sha256"]:
            raise ValueError(f"the two-arm run's output for {hid} is missing or differs from that run's report")
        with np.load(args.output / result["file"], allow_pickle=False) as out, \
                np.load(args.inputs / result["file"], allow_pickle=False) as inp, \
                np.load(args.wrapped / result["file"], allow_pickle=False) as wrapped, \
                np.load(args.main / result["file"], allow_pickle=False) as main_out:
            if not (np.array_equal(inp["sender"], wrapped["sender"])
                    and np.array_equal(inp["continuation"], wrapped["continuation"])
                    and np.array_equal(inp["pairs"] + np.asarray([0, head]), wrapped["pairs"])
                    and np.array_equal(inp["receiver"], wrapped["receiver"][head:len(wrapped["receiver"]) - tail])
                    and np.array_equal(out["continuation"], inp["continuation"])
                    and np.array_equal(out["continuation"], main_out["continuation"])):
                raise ValueError("the sender, the matched tokens, the recorded response or the prompt without its "
                                 f"template differ from the wrapped cell's: {hid}")
            n = len(out["continuation"]) - 1
            row = {"handoff": hid, "matched": int(len(inp["pairs"])), "scored_tokens": n,
                   "ends_matched": bool(inp["pairs"][-1, 1] == len(inp["receiver"]) - 1),
                   "unrelated_key_mean": float(out["unrelated_key"].mean()),
                   "fresh": {"entropy": float(out["fresh_entropy"].mean()), "top_prob": float(out["fresh_top_prob"].mean())},
                   # REUSE in the wrapped cell's two-arm run over the same tokens: its first scored token left out.
                   "wrapped_kl": float(main_out["reuse_kl"][1:].mean())}
            for arm in arms:
                kl, top1, key = out[f"{arm}_kl"], out[f"{arm}_top1_agrees"], out[f"{arm}_key"]
                if kl.shape != (n,) or top1.shape != (n,) or not np.isfinite(kl).all() or np.any(kl < 0):
                    raise ValueError(f"invalid per-token readings: {hid} {arm}")
                row[arm] = {"key_mean": float(key.mean()), "key_p90": quantile(key.tolist(), 0.9),
                            "key_max": float(key.max()), "mean_kl": float(kl.mean()), "top1_agreement": float(top1.mean())}
        if "random" in arms and abs(row["random"]["key_mean"] - row["reuse"]["key_mean"]) > cfg["key_match_relative"] * row["reuse"]["key_mean"]:
            raise ValueError(f"the random arm does not match the reused cache on the key deviation: {hid}")
        row["ratio_to_wrapped"] = row["reuse"]["mean_kl"] / row["wrapped_kl"]
        if outside is not None:
            if hid not in outside:
                raise ValueError(f"the configuration holds no outside mean KL for {hid}")
            row["outside_kl"] = float(outside[hid])
            row["ratio_to_outside"] = row["reuse"]["mean_kl"] / row["outside_kl"]
        rows.append(row)
    table = {arm: {field: summary([r[arm][field] for r in rows]) for field in
                   ("key_mean", "key_p90", "key_max", "mean_kl", "top1_agreement")} for arm in arms}
    against = {"wrapped_kl": summary([r["wrapped_kl"] for r in rows]),
               "ratio": summary([r["ratio_to_wrapped"] for r in rows]),
               "lower_than_wrapped": sum(r["reuse"]["mean_kl"] < r["wrapped_kl"] for r in rows)}
    if "outside_median_kl" in cell:
        there, here, published = against["wrapped_kl"]["median"], table["reuse"]["mean_kl"]["median"], cell["outside_median_kl"]
        if there <= published:
            raise ValueError("the wrapped cell does not read above the outside figure, so there is no gap to account for")
        against |= {"outside_median_kl": published, "gap_closed": (there - here) / (there - published)}
        against["wording"] = gap_wording(against["gap_closed"])
    if outside is not None:
        ratios = [r["ratio_to_outside"] for r in rows]
        against["outside"] = {"ratio": summary(ratios), "min": min(ratios), "max": max(ratios),
                              "within_10_percent": sum(abs(x - 1) <= 0.1 for x in ratios)}
    body = {"cell": report["cell"], "pass": "raw", "arms": list(arms), "complete": report["complete"],
            "failed": report.get("failed"), "scored": len(rows), "registered": len(order), "unwrapped": source,
            "ends_matched": sum(r["ends_matched"] for r in rows), "checked_against_main": True,
            "controls": report["scores"][scored[0]]["controls"],
            "fresh": {field: summary([r["fresh"][field] for r in rows]) for field in ("entropy", "top_prob")},
            "table": table, "against_wrapped": against, "handoffs": rows}
    write(args.output / "summary.json", body)
    return body


def place_halves(row, out, main_path, cfg, hid):
    """Add to a handoff's row what only the keys-and-values pass reads: REUSE made again and checked against the
    two-arm run, the value deviation, each arm's KL over REUSE's, FRESH's entropy and top-token probability, and
    the shares of the variance of REUSE's shift, over all scored tokens, the first one and the ones after it."""
    with np.load(main_path, allow_pickle=False) as main_out:
        there = {"key deviation": float(main_out["reuse_key"].mean()), "mean KL": float(main_out["reuse_kl"].mean())}
    again = first_and_rest(out["reuse_kl"], out["reuse_top1_agrees"]) | {
        "key_mean": float(out["reuse_key"].mean()), "value_mean": float(out["reuse_value"].mean())}
    for name, here in (("key deviation", again["key_mean"]), ("mean KL", again["mean_kl"])):
        if abs(here - there[name]) > cfg["key_match_relative"] * there[name]:
            raise ValueError(f"REUSE's {name}, made again, differs from the two-arm run's: {hid}")
    row["reuse_again"] = again
    for name in ("entropy", "top_prob"):
        values = out[f"fresh_{name}"]
        row["fresh"] |= {name: float(values.mean()), f"first_{name}": float(values[0]), f"rest_{name}": float(values[1:].mean())}
    for arm in HALVES:
        row[arm] |= first_and_rest(out[f"{arm}_kl"], out[f"{arm}_top1_agrees"]) | {
            "value_mean": float(out[f"{arm}_value"].mean()), "kl_over_reuse": float(out[f"{arm}_kl"].mean()) / again["mean_kl"]}
    row["shares"] = {}
    for span, tokens in (("all", slice(None)), ("first", slice(0, 1)), ("rest", slice(1, None))):
        total = float(out["cov_reuse_reuse"][tokens].sum())
        if not total > 0:
            raise ValueError(f"REUSE does not shift the prediction on these tokens, so no share exists: {hid} {span}")
        keys, values = (float(out[f"cov_{arm}_reuse"][tokens].sum()) / total for arm in HALVES)
        row["shares"][span] = {"keys": keys, "values": values, "together": 1 - keys - values}
    row["variance_over_twice_kl"] = float(out["cov_reuse_reuse"].sum() / (2 * out["reuse_kl"].sum()))


def summarize_halves(args, cfg, report, order, scored, rows, degenerate, names_reported):
    """The keys-and-values pass's summary: each arm's readings, REUSE made again beside them, the shares of the
    variance of REUSE's shift with their registered wording, and the value deviation's ordering of REUSE's KL."""
    decoded = "common_share" in rows[0][HALVES[0]]
    fields = ["key_mean", "key_p90", "key_max", "value_mean", "mean_kl", "first_kl", "rest_kl", "top1_agreement", "kl_over_reuse"]
    named_fields = ("overlap", "grounding", "names")
    if decoded:
        fields += ["agreement_32", "common_share", *named_fields]

    def column(arm, field):
        values = [r[arm][field] for r in rows if r[arm][field] is not None]
        return summary(values) if values else None
    table = {}
    for arm in HALVES:
        table[arm] = {field: column(arm, field) for field in fields} | {"first_token_agrees": sum(r[arm]["first_agrees"] for r in rows)}
        if decoded:
            table[arm] |= {"decode_changed": sum(not r[arm]["identical"] for r in rows),
                           "ended_within_decode": sum(r[arm]["ended"] for r in rows),
                           "named_set_changed": sum(r[arm]["set_changed"] for r in rows)}
            if not names_reported:
                for field in (*named_fields, "named_set_changed"):
                    table[arm][field] = None
                for r in rows:
                    for field in (*named_fields, "set_changed"):
                        r[arm][field] = None
    fresh = {field: summary([r["fresh"][field] for r in rows]) for field in
             ("entropy", "first_entropy", "rest_entropy", "top_prob", "first_top_prob", "rest_top_prob")}
    fresh["ended_within_decode"] = sum(r["fresh"]["ended"] for r in rows)
    if not names_reported:
        for r in rows:
            r["fresh"]["names"] = r["fresh"]["grounding"] = None
    shares = {span: {part: summary([r["shares"][span][part] for r in rows]) for part in ("keys", "values", "together")}
              for span in ("all", "first", "rest")}
    for span in shares:
        shares[span]["wording"] = carry_wording(shares[span]["keys"]["median"], shares[span]["values"]["median"])
    value, kl = [r["reuse_again"]["value_mean"] for r in rows], [r["reuse_again"]["mean_kl"] for r in rows]
    rho, interval = spearman(value, kl), bootstrap(spearman, (value, kl), make_rng(cfg["seed"]), cfg["bootstrap_reps"])
    body = {"cell": report["cell"], "pass": "halves", "arms": list(HALVES), "decoded": decoded,
            "complete": report["complete"], "failed": report.get("failed"), "scored": len(rows),
            "registered": len(order), "names_reported": names_reported, "fresh_degenerate": degenerate,
            "checked_against_main": True, "controls": report["scores"][scored[0]]["controls"], "fresh": fresh,
            "reuse_again": {field: summary([r["reuse_again"][field] for r in rows]) for field in
                            ("key_mean", "value_mean", "mean_kl", "first_kl", "rest_kl")}
            | {"first_token_agrees": sum(r["reuse_again"]["first_agrees"] for r in rows)},
            "table": table, "shares": shares,
            "variance_over_twice_kl": summary([r["variance_over_twice_kl"] for r in rows]),
            "value_deviation_orders_kl": {"spearman": rho, "interval": interval, "reading": ordering(rho, interval)},
            "handoffs": rows}
    write(args.output / "summary.json", body)
    return body


def summarize(args, cfg, manifest):
    report = json.loads((args.output / "report.json").read_text(encoding="utf-8"))
    if report["identity"]["manifest_sha256"] != digest(args.inputs / "manifest.json"):
        raise ValueError("the report was run on a different prepared manifest")
    order = [r["handoff"] for r in run_order(manifest)]
    scored = list(report["scores"])
    if report.get("failed") and not scored:
        # Nothing was scored, so there is no prefix to read; say why before refusing.
        raise ValueError(f"a control failed on {report['failed']['handoff']} before any handoff was scored: "
                         f"{report['failed']['message']}")
    if report["run_order"] != order or scored != order[:len(scored)] or not scored:
        raise ValueError("the scored handoffs must be a non-empty prefix of the prepared run order")
    if report.get("pass") == "raw":
        return summarize_unwrapped(args, cfg, manifest, report, order, scored)
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg["revision"])
    stop_ids = set(manifest["stop_ids"])
    arms = tuple(report.get("arms", ARMS))
    repair, halves = report.get("pass") == "repair", report.get("pass") == "halves"
    if halves and args.main is None:
        raise ValueError("the keys-and-values pass is summarized against the two-arm run's output: pass --main")
    earlier = {}
    if repair:
        if args.main is None or args.ruler is None:
            raise ValueError("a repair pass is summarized against both earlier passes: pass --main and --ruler")
        for label, folder in (("--main", args.main), ("--ruler", args.ruler)):
            if not (folder / "report.json").exists():
                raise ValueError(f"no report under {label}")
            earlier[label] = (folder, json.loads((folder / "report.json").read_text(encoding="utf-8")))
        main_arms, ruler_arms = (tuple(earlier[label][1].get("arms", ARMS)) for label in ("--main", "--ruler"))
        if main_arms != ARMS or not ruler_arms or not all(a.startswith("random_") for a in ruler_arms):
            raise ValueError("--main must be the two-arm run's output and --ruler the reduced-size pass's; "
                             f"they hold {list(main_arms)} and {list(ruler_arms)}")
    if "reuse" not in arms and args.main is None:
        raise ValueError("a reduced-size pass is summarized against the two-arm run's output: pass --main")
    rows = []
    for hid in scored:
        result = report["scores"][hid]
        if digest(args.output / result["file"]) != result["sha256"]:
            raise ValueError(f"output file differs from the report: {result['file']}")
        with np.load(args.output / result["file"], allow_pickle=False) as out, \
                np.load(args.inputs / result["file"], allow_pickle=False) as inp:
            # R itself, without the chat template around it: a name is grounded in the text summarised.
            body = inp["receiver"][manifest["template_head"]:len(inp["receiver"]) - manifest["template_tail"]]
            prompt = tokenizer.decode(body, skip_special_tokens=True)
            n = len(out["continuation"])
            if args.main is not None:
                # The reduced-size pass is read against the same fresh decode as the two-arm run, or not at all.
                if not (args.main / result["file"]).exists():
                    raise ValueError(f"the two-arm run's output for {hid} is missing under --main")
                with np.load(args.main / result["file"], allow_pickle=False) as main_out:
                    if not np.array_equal(main_out["fresh_decode"], out["fresh_decode"]):
                        raise ValueError(f"the fresh decode differs from the two-arm run's: {hid}")
                    main_read = {arm: (float(main_out[f"{arm}_kl"].mean()), cut_at(main_out[f"{arm}_decode"], stop_ids))
                                 for arm in ARMS}
            # Every decode is read up to its first end-of-turn token.
            fresh_ids = cut_at(out["fresh_decode"], stop_ids)
            fresh_text = tokenizer.decode(fresh_ids, skip_special_tokens=True)
            fresh_names = named(fresh_text)
            row = {"handoff": hid, "matched": int(len(inp["pairs"])), "scored_tokens": n,
                   "unrelated_key_mean": float(out["unrelated_key"].mean()),
                   "fresh": {"decode_tokens": len(fresh_ids), "ended": len(fresh_ids) < len(out["fresh_decode"]),
                             "distinct_words": distinct_words(fresh_text),
                             "names": len(fresh_names), "grounding": grounding(fresh_names, prompt)}}
            for arm in arms:
                kl, top1, key = out[f"{arm}_kl"], out[f"{arm}_top1_agrees"], out[f"{arm}_key"]
                if kl.shape != (n,) or top1.shape != (n,) or not np.isfinite(kl).all() or np.any(kl < 0):
                    raise ValueError(f"invalid per-token readings: {hid} {arm}")
                if halves and f"{arm}_decode" not in out.files:
                    # The pass's reduced form: teacher-forced readings only.
                    row[arm] = {"key_mean": float(key.mean()), "key_p90": quantile(key.tolist(), 0.9),
                                "key_max": float(key.max()), "mean_kl": float(kl.mean()),
                                "top1_agreement": float(top1.mean())}
                    continue
                ids = cut_at(out[f"{arm}_decode"], stop_ids)
                names = named(tokenizer.decode(ids, skip_special_tokens=True))
                row[arm] = {"key_mean": float(key.mean()), "key_p90": quantile(key.tolist(), 0.9),
                            "key_max": float(key.max()), "mean_kl": float(kl.mean()),
                            "top1_agreement": float(top1.mean()),
                            "first_difference": first_difference(fresh_ids, ids),
                            "agreement_32": agreement(fresh_ids, ids, min(32, cfg["decode_tokens"])),
                            "common_share": common_share(fresh_ids, ids),
                            "identical": fresh_ids == ids, "decode_tokens": len(ids),
                            "ended": len(ids) < len(out[f"{arm}_decode"]), "names": len(names),
                            "overlap": jaccard(fresh_names, names), "set_changed": names != fresh_names,
                            "grounding": grounding(names, prompt)}
            if repair:
                beside = {}
                for label, (folder, earlier_report) in earlier.items():
                    beside |= earlier_readings(folder, earlier_report, result["file"], hid, out["fresh_decode"],
                                               fresh_ids, stop_ids, label)
                place_repairs(row, out, arms, beside, cfg, hid, order.index(hid))
            elif halves:
                place_halves(row, out, args.main / result["file"], cfg, hid)
            # Checked by the run before any output was read; checked again here from the stored readings.
            elif "reuse" in arms:
                if abs(row["random"]["key_mean"] - row["reuse"]["key_mean"]) > cfg["key_match_relative"] * row["reuse"]["key_mean"]:
                    raise ValueError(f"the random arm does not match the reused cache on the key deviation: {hid}")
            else:
                row["reuse_key_mean"] = float(out["reuse_key"].mean())
                for arm in arms:
                    expected = float(arm.removeprefix("random_")) ** 2 * row["reuse_key_mean"]
                    if abs(row[arm]["key_mean"] - expected) > cfg["key_match_relative"] * expected:
                        raise ValueError(f"a scaled arm is not its scale squared of REUSE on the key deviation: {hid} {arm}")
                if args.main is not None:
                    # REUSE against this handoff's own noise arms, smallest first, RANDOM (scale 1) last.
                    by_scale = sorted(arms, key=lambda a: float(a.removeprefix("random_")))
                    sizes = [float(a.removeprefix("random_")) for a in by_scale] + [1.0]
                    row["reuse"] = {"mean_kl": main_read["reuse"][0],
                                    "common_share": common_share(fresh_ids, main_read["reuse"][1])}
                    row["random"] = {"mean_kl": main_read["random"][0],
                                     "common_share": common_share(fresh_ids, main_read["random"][1])}
                    row["bracket"] = {
                        "mean_kl": bracket(row["reuse"]["mean_kl"],
                                           [row[a]["mean_kl"] for a in by_scale] + [row["random"]["mean_kl"]], sizes),
                        "one_minus_common_share": bracket(
                            1 - row["reuse"]["common_share"],
                            [1 - row[a]["common_share"] for a in by_scale] + [1 - row["random"]["common_share"]], sizes)}
            rows.append(row)
    # The fallback: where FRESH itself writes too little to name anything, the names readings are not reported.
    degenerate = [r["handoff"] for r in rows if r["fresh"]["distinct_words"] < cfg["fallback_min_distinct_words"]
                  or not r["fresh"]["names"]]
    names_reported = len(degenerate) * 4 <= len(rows)
    if halves:
        return summarize_halves(args, cfg, report, order, scored, rows, degenerate, names_reported)

    def column(arm, field):
        values = [r[arm][field] for r in rows if r[arm][field] is not None]
        return summary(values) if values else None
    table = {arm: {field: column(arm, field) for field in
                   ("key_mean", "key_p90", "key_max", "mean_kl", "top1_agreement", "agreement_32", "common_share",
                    "overlap", "grounding", "names")}
             | {"decode_changed": sum(not r[arm]["identical"] for r in rows),
                "ended_within_decode": sum(r[arm]["ended"] for r in rows),
                "named_set_changed": sum(r[arm]["set_changed"] for r in rows),
                "first_difference_where_changed": summary([r[arm]["first_difference"] for r in rows
                                                           if not r[arm]["identical"]])
                if any(not r[arm]["identical"] for r in rows) else None}
             for arm in arms}
    fresh = {"grounding": summary([r["fresh"]["grounding"] for r in rows if r["fresh"]["grounding"] is not None])
             if any(r["fresh"]["grounding"] is not None for r in rows) else None,
             "names": summary([r["fresh"]["names"] for r in rows]),
             "ended_within_decode": sum(r["fresh"]["ended"] for r in rows)}
    if repair:
        return summarize_repairs(args, report, order, scored, rows, arms, table, fresh, names_reported, degenerate)
    if "reuse" not in arms:
        # The reduced-size pass: the same readings under smaller noise, and nothing that needs REUSE's outputs.
        if not names_reported:
            for arm in arms:
                for field in ("overlap", "grounding", "names", "named_set_changed"):
                    table[arm][field] = None
                for r in rows:
                    for field in ("overlap", "grounding", "names", "set_changed"):
                        r[arm][field] = None
            fresh["names"] = fresh["grounding"] = None
            for r in rows:
                r["fresh"]["names"] = r["fresh"]["grounding"] = None
        body = {"cell": report["cell"], "pass": "scaled", "arms": list(arms), "complete": report["complete"],
                "failed": report.get("failed"),
                "scored": len(rows), "registered": len(order), "names_reported": names_reported,
                "fresh_degenerate": degenerate, "checked_against_main": args.main is not None,
                "controls": report["scores"][scored[0]]["controls"],
                "reuse_key_mean": summary([r["reuse_key_mean"] for r in rows]),
                # Per reading, the number of handoffs in each bracket; None without the two-arm run's output.
                "brackets": {reading: {label: sum(r["bracket"][reading] == label for r in rows)
                                       for label in sorted({r["bracket"][reading] for r in rows})}
                             for reading in ("mean_kl", "one_minus_common_share")} if args.main is not None else None,
                "fresh": fresh, "table": table, "handoffs": rows}
        write(args.output / "summary.json", body)
        return body
    anchor = float(np.median([r["unrelated_key_mean"] for r in rows]))

    def passing(f):
        return [r for r in rows if r["reuse"]["key_mean"] <= f * anchor]
    ladder = [{"fraction_of_anchor": f, "tolerance": f * anchor,
               "passing": sum(r["reuse"]["key_mean"] <= f * anchor for r in rows),
               "common_share_among_passing": summary([r["reuse"]["common_share"] for r in passing(f)])
               if passing(f) else None,
               "overlap_among_passing": summary([r["reuse"]["overlap"] for r in passing(f)]) if passing(f) else None,
               "passing_with_named_set_changed": sum(r["reuse"]["key_mean"] <= f * anchor and r["reuse"]["set_changed"]
                                                     for r in rows),
               "passing_with_decode_changed": sum(r["reuse"]["key_mean"] <= f * anchor and not r["reuse"]["identical"]
                                                  for r in rows)}
              for f in cfg["ladder_fractions"]]
    rng = make_rng(cfg["seed"])
    key = [r["reuse"]["key_mean"] for r in rows]
    figure = {}
    for name, outcome in (("mean_kl", [r["reuse"]["mean_kl"] for r in rows]),
                          ("one_minus_common_share", [1 - r["reuse"]["common_share"] for r in rows]),
                          ("one_minus_overlap", [1 - r["reuse"]["overlap"] for r in rows])):
        rho, interval = spearman(key, outcome), bootstrap(spearman, (key, outcome), rng, cfg["bootstrap_reps"])
        figure[name] = {"spearman": rho, "interval": interval, "reading": ordering(rho, interval)}
    for name, positive in (("named_set_changed", [r["reuse"]["set_changed"] for r in rows]),
                           ("decode_changed", [not r["reuse"]["identical"] for r in rows])):
        changed, least = sum(positive), cfg["auc_min_class"]
        if min(changed, len(rows) - changed) < least:
            # Too few handoffs on one side for the number to mean anything; say how many changed instead.
            figure[f"auc_{name}"] = {"auc": None, "changed": changed, "of": len(rows),
                                     "reason": f"fewer than {least} handoffs in one class"}
        else:
            figure[f"auc_{name}"] = {"auc": auc(key, positive), "changed": changed, "of": len(rows),
                                     "interval": bootstrap(auc, (key, positive), rng, cfg["bootstrap_reps"])}

    if not names_reported:
        for arm in ARMS:
            for field in ("overlap", "grounding", "names", "named_set_changed"):
                table[arm][field] = None
        for step in ladder:
            step["overlap_among_passing"] = step["passing_with_named_set_changed"] = None
        figure["one_minus_overlap"] = figure["auc_named_set_changed"] = None
        # FRESH's own names are withheld with the arms': the fallback says the names readings are not reported.
        fresh["names"] = fresh["grounding"] = None
        for r in rows:
            r["fresh"]["names"] = r["fresh"]["grounding"] = None
        for r in rows:
            for arm in ARMS:
                for field in ("overlap", "grounding", "names", "set_changed"):
                    r[arm][field] = None
    body = {"cell": report["cell"], "complete": report["complete"], "failed": report.get("failed"),
            "scored": len(rows), "registered": len(order),
            "names_reported": names_reported, "fresh_degenerate": degenerate,
            "observed": manifest["observed"], "excluded": [r for r in manifest["records"] if r["excluded"]],
            "controls": report["scores"][scored[0]]["controls"], "unrelated_key_anchor": anchor,
            "fresh": fresh, "table": table, "ladder": ladder, "figure": figure, "handoffs": rows}
    write(args.output / "summary.json", body)
    return body


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m passing_check.run_a")
    action = parser.add_mutually_exclusive_group(required=True)
    for name in ("prepare", "run", "summarize"):
        action.add_argument(f"--{name}", action="store_true")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cell", required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--traces", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=0, help="score only the first N handoffs of the run order")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--scaled", type=Path, help="with --run: read the reduced-size RANDOM arms this file lists")
    parser.add_argument("--main", type=Path, help="with --summarize of a scaled pass: the two-arm run's output")
    parser.add_argument("--repair", type=Path, help="with --run: read the repair arms this file lists")
    parser.add_argument("--ruler", type=Path, help="with --summarize of a repair pass: the scaled pass's output")
    parser.add_argument("--halves", type=Path, help="with --run: read REUSE's keys and its values apart, as this file says")
    parser.add_argument("--wrapped", type=Path, help="for a cell with no wrapper: the wrapped cell's prepared inputs")
    parser.add_argument("--reuse-only", action="store_true", help="with --run in a cell with no wrapper: read REUSE alone")
    args = parser.parse_args(argv)
    cfg, cell = load_config(args.config, args.cell)
    if args.prepare:
        if args.traces is None and "unwrapped" not in cell:
            parser.error("--prepare requires --traces")
        prepare(args, cfg, cell)
        return 0
    if args.output is None:
        parser.error("--run and --summarize require --output")
    manifest = checked_manifest(args)
    if args.run:
        run(args, cfg, cell, manifest)
    else:
        body = summarize(args, cfg, manifest)
        print(json.dumps({k: body[k] for k in ("cell", "scored", "registered", "failed", "controls", "table", "ladder",
                                               "figure", "beside", "brackets", "against_wrapped", "shares") if k in body},
                         indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
