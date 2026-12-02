"""Two readers side by side on the same handoffs: does each reading of Run A repeat on the second? CPU only;
reads prepared inputs and summaries, runs no model.

    python -m passing_check.readers --config <the second reader's run config> --cell native
        --first-inputs <prepared cell, first reader> --second-inputs <prepared cell, second reader>
        --first <two-arm summary, first reader> --first-report <the report of that run>
        --second <two-arm summary, second reader> --second-report <the report of that run>
        [--first-scaled F --first-scaled-report F --second-scaled F --second-scaled-report F]
        [--first-halves F --first-halves-report F --second-halves F --second-halves-report F] --output <file>

The two readers are paired by handoff, and the pairing is checked here before anything is compared: every array
of every handoff of the two prepared cells is compared value for value (not by file digest: a compressed
archive carries its write time), with the template's lengths and the end-of-turn ids; any difference refuses.
Each summary comes with the report of its run, which must record the digest of the prepared manifest given for
its reader. A summary is tied to its report by content only: both are listed in their pull's checksum file.

Per cell, each reading beside the first reader's, and one word for it, "repeats" or "does not repeat":
- ratio: the median KL under RANDOM over the median under REUSE is at least RATIO_MIN on both readers (the
  two-arm run's registered expectation of at least ten);
- ordering: the registered wording for the key deviation against the KL is the same on both;
- ruler: the category of the noise ruler that holds the most handoffs for the KL is the same: one of the five
  brackets or "not ordered", which is compared like a bracket; categories tied for the most are compared as a
  set;
- halves: the registered wording for the keys and the values over all scored tokens is the same.
A reading whose pass is missing on either reader is "not run". Beside them: the rank correlation across
handoffs between the readers' mean KLs under REUSE, and between their mean key deviations, each with the
two-arm run's interval (handoffs resampled jointly, the config's seed and count) and its wording.
"""
import argparse
import json
import statistics
import tomllib
from pathlib import Path

import numpy as np

from passing_check.run_a import bootstrap, digest, ordering, spearman, write
from passing_check.stats import make_rng

RATIO_MIN = 10.0
ARRAYS = ("sender", "receiver", "pairs", "continuation")
SAME_FIELDS = ("template_head", "template_tail", "stop_ids")


def load(path):
    return None if path is None else json.loads(Path(path).read_text(encoding="utf-8"))


def pairing(first: Path, second: Path, cell: str) -> dict:
    """The two prepared cells hold the same handoffs with identical arrays, or the readers are not paired."""
    manifests, rows = [], []
    for folder, label in ((first, "--first-inputs"), (second, "--second-inputs")):
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        if manifest["cell"] != cell:
            raise ValueError(f"{label}: the prepared inputs are another cell's")
        included = {r["handoff"]: r for r in manifest["records"] if not r["excluded"]}
        for row in included.values():
            if digest(folder / row["file"]) != row["sha256"]:
                raise ValueError(f"{label}: input file differs from its manifest: {row['file']}")
        manifests.append(manifest)
        rows.append(included)
    if sorted(rows[0]) != sorted(rows[1]):
        raise ValueError("the two prepared cells do not hold the same handoffs; the readers cannot be paired")
    for field in SAME_FIELDS:
        if manifests[0][field] != manifests[1][field]:
            raise ValueError(f"the two prepared cells differ in {field}; the readers cannot be paired")
    values = 0
    for hid in sorted(rows[0]):
        with np.load(first / rows[0][hid]["file"], allow_pickle=False) as x, \
                np.load(second / rows[1][hid]["file"], allow_pickle=False) as y:
            if sorted(x.files) != sorted(ARRAYS) or sorted(y.files) != sorted(ARRAYS):
                raise ValueError(f"a prepared file does not hold exactly the four arrays: {hid}")
            for name in ARRAYS:
                if x[name].shape != y[name].shape or not np.array_equal(x[name], y[name]):
                    raise ValueError(f"the prepared {name} differs between the readers on {hid}; they cannot be paired")
                values += int(x[name].size)
    return {"identical": True, "handoffs": sorted(rows[0]), "arrays": list(ARRAYS), "values_compared": values,
            "also_equal": list(SAME_FIELDS),
            "readers": [{"model": m["model"], "revision": m["revision"]} for m in manifests],
            "manifests_sha256": [digest(folder / "manifest.json") for folder in (first, second)]}


def whole(summary, cell, label):
    if summary["cell"] != cell or not summary["complete"] or summary["failed"] or summary["scored"] != summary["registered"]:
        raise ValueError(f"{label}: not a complete summary of cell {cell}")
    return {row["handoff"]: row for row in summary["handoffs"]}


def ratio(summary) -> float:
    return summary["table"]["random"]["mean_kl"]["median"] / summary["table"]["reuse"]["mean_kl"]["median"]


def most(brackets: dict) -> list[str]:
    """The category holding the most handoffs; every category tied for the most, in name order."""
    top = max(brackets.values())
    return sorted(label for label, count in brackets.items() if count == top)


def word(same) -> str:
    return "not run" if same is None else "repeats" if same else "does not repeat"


def compare(cell, cfg, paired, first, second, first_scaled=None, second_scaled=None, first_halves=None,
            second_halves=None) -> dict:
    a, b = whole(first, cell, "--first"), whole(second, cell, "--second")
    order = sorted(paired["handoffs"])
    if not paired["identical"] or sorted(a) != order or sorted(b) != order:
        raise ValueError("a summary does not hold the handoffs of the paired prepared cells")
    out = {"cell": cell, "handoffs": len(order), "pairing": {k: v for k, v in paired.items() if k != "handoffs"},
           "readings": {}}
    ratios = (ratio(first), ratio(second))
    out["readings"]["ratio"] = {"first": ratios[0], "second": ratios[1], "at_least": RATIO_MIN,
                                "word": word(min(ratios) >= RATIO_MIN)}
    wordings = tuple(s["figure"]["mean_kl"]["reading"] for s in (first, second))
    out["readings"]["ordering"] = {"first": wordings[0], "second": wordings[1], "word": word(wordings[0] == wordings[1])}
    for name, one, two, read in (
            ("ruler", first_scaled, second_scaled, lambda s: most(s["brackets"]["mean_kl"])),
            ("halves", first_halves, second_halves, lambda s: s["shares"]["all"]["wording"])):
        if one is None or two is None:
            out["readings"][name] = {"first": None if one is None else read(one), "second": None if two is None else read(two),
                                     "word": word(None)}
            continue
        if sorted(whole(one, cell, name)) != order or sorted(whole(two, cell, name)) != order:
            raise ValueError(f"{name}: a pass did not read the two-arm run's handoffs")
        out["readings"][name] = {"first": read(one), "second": read(two), "word": word(read(one) == read(two))}
    medians = tuple(s["table"]["reuse"]["mean_kl"]["median"] for s in (first, second))
    out["reuse_median_kl"] = {"first": medians[0], "second": medians[1], "second_over_first": medians[1] / medians[0]}
    if first_halves is not None and second_halves is not None:
        # the median over handoffs of the KL with the keys fresh over REUSE's on the same handoff
        out["values_kl_over_reuse"] = {name: s["table"]["values"]["kl_over_reuse"]["median"]
                                       for name, s in (("first", first_halves), ("second", second_halves))}
    rng = make_rng(cfg["seed"])
    out["paired"] = {}
    for name, field in (("reuse_mean_kl", "mean_kl"), ("reuse_key_mean", "key_mean")):
        x, y = [a[h]["reuse"][field] for h in order], [b[h]["reuse"][field] for h in order]
        rho, interval = spearman(x, y), bootstrap(spearman, (x, y), rng, cfg["bootstrap_reps"])
        out["paired"][name] = {"spearman": rho, "interval": interval, "reading": ordering(rho, interval),
                               "median_ratio_second_over_first": statistics.median(q / p for p, q in zip(x, y))}
    return out


def reports_of(paths: dict, reports: dict, manifests: dict) -> dict:
    """Each summary comes with the report of its run, and each report was run on the prepared cell given for its
    reader: the report records that manifest's digest. Returns the reports' digests."""
    out = {}
    for name, path in paths.items():
        report = reports[name]
        if (path is None) != (report is None):
            raise ValueError(f"--{name.replace('_', '-')}: a summary and the report of its run are given together")
        if path is None:
            continue
        ran_on = json.loads(Path(report).read_text(encoding="utf-8"))["identity"]["manifest_sha256"]
        if ran_on != manifests[name.split("_")[0]]:
            raise ValueError(f"--{name.replace('_', '-')}-report: that run was not made on the prepared cell given for "
                             "its reader")
        out[name] = digest(report)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(prog="passing_check.readers")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cell", required=True)
    names = ("first", "second", "first_scaled", "second_scaled", "first_halves", "second_halves")
    for name in ("first", "second"):
        parser.add_argument(f"--{name}-inputs", type=Path, required=True)
    for name in names:
        flag = "--" + name.replace("_", "-")
        parser.add_argument(flag, type=Path, required="_" not in name, help="a pass's summary")
        parser.add_argument(flag + "-report", type=Path, required="_" not in name, help="the report of that run")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    paired = pairing(args.first_inputs, args.second_inputs, args.cell)
    paths = {name: getattr(args, name) for name in names}
    reports = reports_of(paths, {name: getattr(args, name + "_report") for name in names},
                         dict(zip(("first", "second"), paired["manifests_sha256"])))
    out = compare(args.cell, cfg, paired, *(load(paths[name]) for name in paths))
    out["identity"] = {"config_sha256": digest(args.config),
                       "summaries_sha256": {name: digest(path) for name, path in paths.items() if path is not None},
                       "reports_sha256": reports}
    write(args.output, out)
    print(f"{args.cell}: paired on {out['handoffs']} handoffs ({paired['values_compared']} values identical); "
          + "; ".join(f"{name} {r['word']}" for name, r in out["readings"].items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
