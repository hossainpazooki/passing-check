"""Whether a decoded summary names the file that has to change. CPU only; reads stored output, runs no model.

    python -m passing_check.gold --config config/gold-files.toml --cell native --inputs <prepared cell>
        --main <two-arm output> [--pass <another pass's output> ...] --arms <a set of the table>
        --traces <trajectories> --output <file>

Two target sets per handoff, both from the config: the gold paths of its benchmark instance and the paths its
own submission's patch edits. The rule reads PATH RUNS and no backticks:

- a path run of a text is a maximal run of ASCII letters, digits and the characters "_", ".", "/", "-", with
  any leading "./" and any trailing full stops removed;
- a run t is a FULL match of a target path p if t equals p, or p holds a "/" and t ends with "/" + p; a target
  with no "/" is matched only by t equal to p, or by "a/" or "b/" followed by p;
- a run t is a SHORT match of p if p ends with "/" + t (a base name alone is the shortest case);
- a SHORT match by t is AMBIGUOUS if the receiver prompt holds a path run that ends with "/" + t and is neither
  a FULL match nor a SHORT match of any path in the target set (such a run is another file t could mean; a
  shorter spelling of a target is not);
- a text NAMES a target file if it has a FULL match, or a SHORT match that is not ambiguous.

Every stored decode is read as the summarizer reads it: up to its first end-of-turn token, without template
tokens. The reference row reads the complete recorded response from the trajectory, under the same rule.
The tool refuses unless the arms it finds a stored decode for are exactly the named set of the table, and
unless the trajectory files are the corpus the table pins.
"""
import argparse
import hashlib
import json
import math
import re
import tomllib
from importlib.metadata import version
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from passing_check.names import cut_at, distinct_words, named
from passing_check.run_a import auc, digest, write
from passing_check.traces import load_handoffs

HEADER = re.compile(r"^diff --git a/(\S+) b/(\S+)$", re.M)
RUN = re.compile(r"[A-Za-z0-9_./-]+")      # ASCII only: a non-ASCII character beside a path ends the run
OUTCOMES = ("kept", "lost", "gained", "neither")
FLAGS = ("names", "full", "every", "ambiguous")


def diff_paths(patch: str) -> list[str]:
    """Y of each "diff --git a/X b/Y" line, in order, each once."""
    out = []
    for _, path in HEADER.findall(patch):
        if path not in out:
            out.append(path)
    return out


def path_runs(text: str) -> frozenset[str]:
    out = set()
    for run in RUN.findall(text):
        while run.startswith("./"):
            run = run[2:]
        run = run.rstrip(".")
        if run:
            out.add(run)
    return frozenset(out)


def full(run: str, path: str) -> bool:
    if "/" in path:
        return run == path or run.endswith("/" + path)
    return run in (path, "a/" + path, "b/" + path)


def short(run: str, path: str) -> bool:
    return path.endswith("/" + run)


def ambiguous(run: str, paths: list[str], prompt_runs: frozenset[str]) -> bool:
    """The prompt holds another file that `run` could mean."""
    return any(r.endswith("/" + run) and not any(full(r, p) or short(r, p) for p in paths) for r in prompt_runs)


def reading(text: str, paths: list[str], prompt_runs: frozenset[str]) -> dict:
    """`names`: a FULL match, or a SHORT match that is not ambiguous, of at least one path; `full`: a FULL match
    of at least one; `every`: each path is named so; `ambiguous`: it has a match and every match is ambiguous."""
    runs = path_runs(text)
    fully = {p for p in paths if any(full(t, p) for t in runs)}
    shortly = {(t, p) for t in runs for p in paths if short(t, p)}
    clear = {p for t, p in shortly if not ambiguous(t, paths, prompt_runs)}
    return {"names": bool(fully or clear), "full": bool(fully),
            "every": bool(paths) and all(p in fully or p in clear for p in paths),
            "ambiguous": bool(shortly) and not fully and not clear}


def against(fresh: bool, arm: bool) -> str:
    return OUTCOMES[(0 if arm else 1) if fresh else (2 if arm else 3)]


def sign_test(a: int, b: int) -> float | None:
    """Exact two-sided sign test on a split of a + b votes; None when there is none."""
    n = a + b
    if not n:
        return None
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a, b) + 1)) / 2 ** n)


def comparison_wording(lost_reuse: int, lost_noise: int, fresh_names: int) -> str:
    """The registered sentence, among the handoffs where FRESH names a gold file."""
    if not lost_reuse and not lost_noise:
        return f"neither loses it (0 and 0 of {fresh_names})"
    how = ("more handoffs than" if lost_reuse > lost_noise else
           "fewer handoffs than" if lost_reuse < lost_noise else "as many handoffs as")
    return f"REUSE loses it on {how} the noise does ({lost_reuse} and {lost_noise} of {fresh_names})"


def instance_test(votes: list[int]) -> dict:
    """One vote per instance: the sign of REUSE's losses minus the noise's; instances at zero are dropped."""
    more, fewer = sum(1 for v in votes if v > 0), sum(1 for v in votes if v < 0)
    if not more + fewer:
        return {"voting": 0, "reuse_loses_more": 0, "noise_loses_more": 0, "p": None, "wording": "no instance differs"}
    return {"voting": more + fewer, "reuse_loses_more": more, "noise_loses_more": fewer,
            "p": sign_test(more, fewer), "wording": None}


def auc_wording(scores, lost, min_class: int) -> dict:
    """REUSE's mean key deviation as a predictor of "lost": the probability that a handoff that lost it has the
    higher deviation, ties counting one half; undefined unless each class holds `min_class` handoffs."""
    k, n = int(sum(lost)), len(lost)
    if min(k, n - k) < min_class:
        return {"auc": None, "wording": f"undefined, {k} of {n} lost", "lost": k, "of": n}
    return {"auc": auc(scores, lost), "wording": None, "lost": k, "of": n}


def degenerate(text: str, min_words: int) -> bool:
    """The two-arm run's fallback: fewer than `min_words` distinct words, or an empty named set."""
    return distinct_words(text) < min_words or not named(text)


def corpus(submissions: list[Path]) -> dict:
    """The sha256 of every trajectory file read, and of their list: one line per file (its sha256, a space, an
    asterisk, its path from the submissions' parent folder), in byte order of the paths."""
    files = {f"{sub.name}/{f.name}": digest(f) for sub in submissions for f in sorted(sub.glob("*.json"))}
    listing = "".join(f"{files[name]} *{name}" + chr(10) for name in sorted(files))
    return {"list_sha256": hashlib.sha256(listing.encode("utf-8")).hexdigest(), "files": files}


def instance_of(handoff_id: str) -> tuple[str, str]:
    submission, rest = handoff_id.split("/", 1)
    return submission, rest.split("_traj#", 1)[0]


def load_pass(folder: Path, manifest_sha256: str, order: list[str]) -> dict:
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    if report["identity"]["manifest_sha256"] != manifest_sha256:
        raise ValueError(f"{folder.name} was run on a different prepared manifest")
    if not report.get("complete") or sorted(report["scores"]) != sorted(order):
        raise ValueError(f"{folder.name} does not hold every handoff of the cell")
    for result in report["scores"].values():
        if digest(folder / result["file"]) != result["sha256"]:
            raise ValueError(f"output file differs from the report: {folder.name}/{result['file']}")
    return {"folder": folder, "report": report, "report_sha256": digest(folder / "report.json")}


def read_cell(args, cfg) -> dict:
    manifest = json.loads((args.inputs / "manifest.json").read_text(encoding="utf-8"))
    if manifest["cell"] != args.cell:
        raise ValueError("the prepared inputs are another cell's")
    records = {r["handoff"]: r for r in manifest["records"] if not r["excluded"]}
    for row in records.values():
        if digest(args.inputs / row["file"]) != row["sha256"]:
            raise ValueError(f"input file differs from the manifest: {row['file']}")
    order = sorted(records)
    manifest_sha256 = digest(args.inputs / "manifest.json")
    passes = [load_pass(folder, manifest_sha256, order) for folder in [args.main, *args.passes]]
    if tuple(passes[0]["report"]["arms"]) != ("reuse", "random"):
        raise ValueError("--main must be the two-arm run's output")
    tokenizer = AutoTokenizer.from_pretrained(manifest["model"], revision=manifest["revision"])
    stop_ids = set(manifest["stop_ids"])
    submissions = sorted(p for p in Path(args.traces).iterdir() if p.is_dir()
                         and p.name in {instance_of(h)[0] for h in order})
    traces = corpus(submissions)
    if traces["list_sha256"] != cfg["trajectories"]["list_sha256"]:
        raise ValueError("the trajectory files are not the corpus the table pins")
    responses = {h.handoff_id: h.response_text for h in load_handoffs(submissions)}
    arms, rows = [], []
    for hid in order:
        submission, instance = instance_of(hid)
        targets = {"gold": cfg["gold"][instance], "edited": cfg["edited"][submission][instance]}
        if not targets["gold"] or not targets["edited"]:
            raise ValueError(f"no target path for {hid}")
        name = records[hid]["file"]
        with np.load(args.inputs / name, allow_pickle=False) as inp:
            body = inp["receiver"][manifest["template_head"]:len(inp["receiver"]) - manifest["template_tail"]]
            prompt_runs = path_runs(tokenizer.decode(body, skip_special_tokens=True))
            start = tokenizer.encode(responses[hid], add_special_tokens=False)[:len(inp["continuation"])]
            if list(start) != inp["continuation"].tolist():
                raise ValueError(f"the recorded response's first tokens differ from the prepared continuation: {hid}")
        texts, fresh_ids = {"reference": responses[hid]}, None
        for p in passes:
            with np.load(p["folder"] / name, allow_pickle=False) as out:
                if fresh_ids is None:
                    fresh_ids = out["fresh_decode"].copy()
                    texts["fresh"] = tokenizer.decode(cut_at(fresh_ids, stop_ids), skip_special_tokens=True)
                    reuse_key = float(out["reuse_key"].mean())
                elif not np.array_equal(out["fresh_decode"], fresh_ids):
                    raise ValueError(f"the fresh decode differs from the two-arm run's: {p['folder'].name} {hid}")
                for arm in p["report"]["arms"]:
                    if f"{arm}_decode" not in out.files:
                        continue            # a pass's reduced form stores no decode under its arms
                    if arm in texts:
                        raise ValueError(f"arm {arm} is stored by two passes")
                    texts[arm] = tokenizer.decode(cut_at(out[f"{arm}_decode"], stop_ids), skip_special_tokens=True)
        if not arms:
            arms = [a for a in texts if a not in ("reference", "fresh")]
        elif arms != [a for a in texts if a not in ("reference", "fresh")]:
            raise ValueError(f"the arms with a stored decode differ between handoffs: {hid}")
        row = {"handoff": hid, "instance": instance, "reuse_key_mean": reuse_key,
               "degenerate": degenerate(texts["fresh"], cfg["degenerate_min_distinct_words"])}
        for target, paths in targets.items():
            bases = sorted({p.rsplit("/", 1)[-1] for p in paths if "/" in p})
            row[target] = {"paths": len(paths), "answerable": any(full(r, p) for r in prompt_runs for p in paths),
                           "base_names": len(bases),
                           "base_names_ambiguous": sum(1 for b in bases if ambiguous(b, paths, prompt_runs)),
                           **{who: reading(text, paths, prompt_runs) for who, text in texts.items()}}
        rows.append(row)
    wanted = cfg["arm_sets"][args.arms]
    if sorted(arms) != sorted(wanted):
        raise ValueError(f"the arms with a stored decode are {sorted(arms)}, not the set {args.arms!r} of the table")
    return {"manifest_sha256": manifest_sha256, "passes": passes, "arms": list(wanted), "rows": rows, "traces": traces,
            "reader": {"model": manifest["model"], "revision": manifest["revision"]}}


def summarize(cell: str, rows: list, arms: list, cfg: dict) -> dict:
    n, noise = len(rows), cfg["noise_arm"]
    degenerate = [r["handoff"] for r in rows if r["degenerate"]]
    out = {"cell": cell, "handoffs": n, "instances": len({r["instance"] for r in rows}), "arms": arms,
           "fresh_degenerate": degenerate, "reported": len(degenerate) * 4 <= n}
    if not out["reported"]:
        return out          # the fallback of the two-arm run: the reading is not reported for this cell
    for target in ("gold", "edited"):
        block = {"answerable": sum(1 for r in rows if r[target]["answerable"]),
                 "not_answerable": [r["handoff"] for r in rows if not r[target]["answerable"]],
                 "more_than_one_path": sum(1 for r in rows if r[target]["paths"] > 1),
                 # from R and the table alone: handoffs where a base name by itself is ambiguous
                 "every_base_name_ambiguous": sum(1 for r in rows
                                                  if r[target]["base_names_ambiguous"] == r[target]["base_names"]),
                 "some_base_name_ambiguous": sum(1 for r in rows
                                                 if 0 < r[target]["base_names_ambiguous"] < r[target]["base_names"]),
                 "rows": {}}
        for who in ("reference", "fresh", *arms):
            line = {flag: sum(1 for r in rows if r[target][who][flag]) for flag in FLAGS}
            line["instances_naming"] = len({r["instance"] for r in rows if r[target][who]["names"]})
            if who in arms:
                outcomes = [against(r[target]["fresh"]["names"], r[target][who]["names"]) for r in rows]
                line.update({o: outcomes.count(o) for o in OUTCOMES})
            block["rows"][who] = line
        out[target] = block
    # The sentence, the test and the area read the gold files only, among the handoffs where FRESH names one.
    fresh = [r for r in rows if r["gold"]["fresh"]["names"]]
    comparison = {"fresh_names": len(fresh), "of": n, "floor": len(fresh) < cfg["floor_min"]}
    if comparison["floor"]:
        comparison["wording"] = f"at the floor, {len(fresh)} of {n}"
    elif "reuse" in arms and noise in arms:
        lost = {arm: [r for r in fresh if not r["gold"][arm]["names"]] for arm in ("reuse", noise)}
        votes = [sum(1 for r in lost["reuse"] if r["instance"] == i) - sum(1 for r in lost[noise] if r["instance"] == i)
                 for i in sorted({r["instance"] for r in fresh})]
        comparison.update({
            "lost_reuse": len(lost["reuse"]), "lost_noise": len(lost[noise]),
            "wording": comparison_wording(len(lost["reuse"]), len(lost[noise]), len(fresh)),
            "fresh_instances": len(votes), "instance_test": instance_test(votes),
            "key_deviation_predicts_lost": auc_wording([r["reuse_key_mean"] for r in fresh],
                                                       [not r["gold"]["reuse"]["names"] for r in fresh],
                                                       cfg["auc_min_class"])})
    else:
        comparison["wording"] = None        # an arm set without the noise arm: nothing to set REUSE beside
    out["comparison"] = comparison
    out["per_handoff_key"] = "n names, f full match, e every path, a only ambiguous matches, - none"
    out["per_handoff"] = [{"handoff": r["handoff"], "instance": r["instance"], "reuse_key_mean": r["reuse_key_mean"],
                           **{t: {who: ("".join(k[0] for k in FLAGS if v[k]) or "-") if isinstance(v, dict) else v
                                  for who, v in r[t].items()} for t in ("gold", "edited")}} for r in rows]
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(prog="passing_check.gold")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cell", required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--main", type=Path, required=True, help="the two-arm run's output")
    parser.add_argument("--pass", dest="passes", type=Path, action="append", default=[],
                        help="another pass's output on the same cell; may be given more than once")
    parser.add_argument("--arms", required=True, help="the set of the table the stored decodes must be exactly")
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    cell = read_cell(args, cfg)
    summary = summarize(args.cell, cell["rows"], cell["arms"], cfg)
    summary["arm_set"] = args.arms
    summary["identity"] = {"config_sha256": digest(args.config), "manifest_sha256": cell["manifest_sha256"],
                           "reports_sha256": {p["folder"].name: p["report_sha256"] for p in cell["passes"]},
                           "reader": cell["reader"], "trajectories": cell["traces"],
                           "tokenizers": version("tokenizers"), "transformers": version("transformers")}
    write(args.output, summary)
    if not summary["reported"]:
        print(f"{args.cell}: not reported, FRESH is degenerate on {len(summary['fresh_degenerate'])} of {summary['handoffs']}")
    else:
        print(f"{args.cell}: FRESH names a gold file on {summary['comparison']['fresh_names']} of {summary['handoffs']}; "
              f"{summary['comparison']['wording'] or 'no comparison in this arm set'}; a base name alone is ambiguous "
              f"for every gold path on {summary['gold']['every_base_name_ambiguous']} handoffs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
