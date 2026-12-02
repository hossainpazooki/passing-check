"""Two readers side by side, on made-up prepared cells and summaries, and on the first reader's published
summaries set against themselves. Proves the pairing, the words and the refusals, not a claim."""
import copy
import json
import tomllib

import numpy as np
import pytest

from passing_check import REPO_ROOT, readers, run_a

CFG = {"seed": 7, "bootstrap_reps": 200}
KL = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
KEY = [0.07, 0.01, 0.05, 0.03, 0.06, 0.02, 0.04]
IDS = [f"s/i{i}_traj#1" for i in range(len(KL))]
PAIRED = {"identical": True, "handoffs": IDS}


def summary(kl, key, random_kl=50.0, reading="does not order", cell="native"):
    rows = [{"handoff": f"s/i{i}_traj#1", "reuse": {"mean_kl": k, "key_mean": d}} for i, (k, d) in enumerate(zip(kl, key))]
    return {"cell": cell, "complete": True, "failed": None, "scored": len(rows), "registered": len(rows), "handoffs": rows,
            "table": {"reuse": {"mean_kl": {"median": sorted(kl)[len(kl) // 2]}}, "random": {"mean_kl": {"median": random_kl}}},
            "figure": {"mean_kl": {"reading": reading}}}


def passes(base, brackets=None, wording=None, over=0.9):
    extra = copy.deepcopy(base)
    if brackets is not None:
        extra["brackets"] = {"mean_kl": brackets}
    if wording is not None:
        extra["shares"] = {"all": {"wording": wording}}
        extra["table"]["values"] = {"kl_over_reuse": {"median": over}}
    return extra


def prepared(folder, model, change=None, ids=IDS, cell="native", stop_ids=(1, 2)):
    """A prepared cell written by hand: four arrays per handoff and a manifest that records each file's digest."""
    folder.mkdir()
    records = []
    for k, hid in enumerate(ids):
        arrays = {"sender": np.arange(5 + k), "receiver": np.arange(3 + k) + 7, "pairs": np.asarray([[0, 1], [2, 3 + k]]),
                  "continuation": np.arange(4)}
        if change and change[0] == hid:
            arrays[change[1]] = change[2](arrays[change[1]])
        name = run_a.stem_of(hid) + ".npz"
        np.savez_compressed(folder / name, **arrays)
        records.append({"handoff": hid, "excluded": False, "file": name, "sha256": run_a.digest(folder / name)})
    records.append({"handoff": "s/left-out_traj#1", "excluded": True, "file": None})
    run_a.write(folder / "manifest.json", {"cell": cell, "model": model, "revision": "r-" + model, "template_head": 3,
                                           "template_tail": 9, "stop_ids": list(stop_ids), "records": records})
    return folder


def test_two_prepared_cells_pair_only_when_every_array_is_identical(tmp_path):
    first = prepared(tmp_path / "a", "one")
    paired = readers.pairing(first, prepared(tmp_path / "b", "two"), "native")
    assert paired["identical"] and paired["handoffs"] == IDS and paired["arrays"] == list(readers.ARRAYS)
    assert paired["values_compared"] == sum((5 + k) + (3 + k) + 4 + 4 for k in range(len(IDS)))
    assert paired["readers"] == [{"model": "one", "revision": "r-one"}, {"model": "two", "revision": "r-two"}]
    for n, (field, change) in enumerate((("receiver", lambda x: x + (x == 8)), ("pairs", lambda x: x[:1]),
                                         ("continuation", lambda x: x[::-1]), ("sender", lambda x: x.astype(np.int32) * 2))):
        with pytest.raises(ValueError, match=f"the prepared {field} differs between the readers on {IDS[2]}"):
            readers.pairing(first, prepared(tmp_path / f"c{n}", "two", change=(IDS[2], field, change)), "native")
    with pytest.raises(ValueError, match="do not hold the same handoffs"):
        readers.pairing(first, prepared(tmp_path / "d", "two", ids=IDS[:-1]), "native")
    with pytest.raises(ValueError, match="differ in stop_ids"):
        readers.pairing(first, prepared(tmp_path / "e", "two", stop_ids=(1, 3)), "native")
    with pytest.raises(ValueError, match="--second-inputs: the prepared inputs are another cell's"):
        readers.pairing(first, prepared(tmp_path / "f", "two", cell="long"), "native")
    spoiled = prepared(tmp_path / "g", "two")
    np.savez_compressed(spoiled / (run_a.stem_of(IDS[0]) + ".npz"), sender=np.arange(2))
    with pytest.raises(ValueError, match="--second-inputs: input file differs from its manifest"):
        readers.pairing(first, spoiled, "native")


def test_each_reading_gets_its_word_and_a_missing_pass_is_not_run():
    first, second = summary(KL, KEY), summary([2 * k for k in KL], [0.08 - d for d in KEY], random_kl=7.9, reading="orders")
    out = readers.compare("native", CFG, PAIRED, first, second)
    r = out["readings"]
    assert r["ratio"]["first"] == pytest.approx(125.0) and r["ratio"]["second"] == pytest.approx(9.875)
    assert (r["ratio"]["word"], r["ordering"]["word"], r["ratio"]["at_least"]) == ("does not repeat", "does not repeat", 10.0)
    assert r["ruler"] == {"first": None, "second": None, "word": "not run"} and r["halves"]["word"] == "not run"
    assert out["reuse_median_kl"]["second_over_first"] == pytest.approx(2.0) and "values_kl_over_reuse" not in out
    assert out["pairing"] == {"identical": True}
    paired = out["paired"]
    assert paired["reuse_mean_kl"]["spearman"] == pytest.approx(1.0) and paired["reuse_mean_kl"]["reading"] == "orders"
    assert paired["reuse_mean_kl"]["median_ratio_second_over_first"] == pytest.approx(2.0)
    assert paired["reuse_key_mean"]["spearman"] == pytest.approx(-1.0) and paired["reuse_key_mean"]["interval"]["reps"] == 200
    assert paired["reuse_key_mean"]["reading"] == "orders in reverse"
    exactly = readers.compare("native", CFG, PAIRED, first, summary(KL, KEY, random_kl=4.0))      # ten times its own median
    assert exactly["readings"]["ratio"]["second"] == pytest.approx(10.0) and exactly["readings"]["ratio"]["word"] == "repeats"
    assert exactly["readings"]["ordering"]["word"] == "repeats"


def test_the_ruler_compares_the_fullest_categories_as_a_set_and_the_halves_their_wording():
    first, second = summary(KL, KEY), summary(KL, KEY)
    assert readers.most({"0.3 to 0.6": 3, "0.1 to 0.3": 3, "0.6 to 1": 1}) == ["0.1 to 0.3", "0.3 to 0.6"]
    args = dict(first_scaled=passes(first, {"0.3 to 0.6": 6, "0.6 to 1": 1}), first_halves=passes(first, wording="split", over=0.86))
    same = readers.compare("native", CFG, PAIRED, first, second, second_scaled=passes(second, {"0.3 to 0.6": 4, "0.1 to 0.3": 3}),
                           second_halves=passes(second, wording="split", over=0.7), **args)
    assert same["readings"]["ruler"] == {"first": ["0.3 to 0.6"], "second": ["0.3 to 0.6"], "word": "repeats"}
    assert same["readings"]["halves"]["word"] == "repeats" and same["values_kl_over_reuse"] == {"first": 0.86, "second": 0.7}
    tied = readers.compare("native", CFG, PAIRED, first, second,
                           second_scaled=passes(second, {"0.3 to 0.6": 3, "0.1 to 0.3": 3, "0.6 to 1": 1}),
                           second_halves=passes(second, wording="the values carry it"), **args)
    assert (tied["readings"]["ruler"]["word"], tied["readings"]["halves"]["word"]) == ("does not repeat", "does not repeat")
    # "not ordered" can hold the most handoffs, and is compared like a bracket.
    unordered = passes(first, {"not ordered": 4, "0.3 to 0.6": 3})
    both = readers.compare("native", CFG, PAIRED, first, second, first_scaled=unordered, second_scaled=copy.deepcopy(unordered))
    assert both["readings"]["ruler"] == {"first": ["not ordered"], "second": ["not ordered"], "word": "repeats"}
    one = readers.compare("native", CFG, PAIRED, first, second, first_scaled=unordered, second_scaled=args["first_scaled"])
    assert one["readings"]["ruler"]["word"] == "does not repeat"
    one_side = readers.compare("native", CFG, PAIRED, first, second, **args)
    assert one_side["readings"]["ruler"] == {"first": ["0.3 to 0.6"], "second": None, "word": "not run"}


def test_summaries_that_are_not_of_the_paired_cells_are_refused():
    first = summary(KL, KEY)
    with pytest.raises(ValueError, match="does not hold the handoffs of the paired prepared cells"):
        readers.compare("native", CFG, PAIRED, first, summary(KL[:-1], KEY[:-1]))
    with pytest.raises(ValueError, match="does not hold the handoffs of the paired prepared cells"):
        readers.compare("native", CFG, {"identical": True, "handoffs": IDS[:-1]}, first, first)
    with pytest.raises(ValueError, match="not a complete summary of cell long"):
        readers.compare("long", CFG, PAIRED, first, first)
    partial = summary(KL, KEY)
    partial["scored"] -= 1
    with pytest.raises(ValueError, match="--second"):
        readers.compare("native", CFG, PAIRED, first, partial)
    with pytest.raises(ValueError, match="ruler"):
        readers.compare("native", CFG, PAIRED, first, first, first_scaled=passes(summary(KL[:-1], KEY[:-1]), {"a": 1}),
                        second_scaled=passes(first, {"a": 1}))


def test_the_tool_end_to_end_pairs_before_it_compares(tmp_path):
    config = tmp_path / "run.toml"
    config.write_text("seed = 7\nbootstrap_reps = 50\n", encoding="utf-8")
    files = {}
    for name, body in (("first", summary(KL, KEY)), ("second", summary([k / 2 for k in KL], KEY))):
        files[name] = tmp_path / f"{name}.json"
        files[name].write_text(json.dumps(body), encoding="utf-8")
    a, b, out = prepared(tmp_path / "a", "one"), prepared(tmp_path / "b", "two"), tmp_path / "readers.json"

    def report(name, folder):
        path = tmp_path / f"report-{name}.json"
        run_a.write(path, {"identity": {"manifest_sha256": run_a.digest(folder / "manifest.json")}})
        return str(path)

    summaries = ["--config", str(config), "--cell", "native", "--first", str(files["first"]), "--second", str(files["second"]),
                 "--output", str(out), "--first-inputs", str(a), "--first-report", report("first", a)]
    base = [*summaries, "--second-report", report("second", b)]
    assert readers.main([*base, "--second-inputs", str(b)]) == 0
    got = json.loads(out.read_text())
    assert got["pairing"]["identical"] and got["pairing"]["readers"][1] == {"model": "two", "revision": "r-two"}
    assert len(got["pairing"]["manifests_sha256"]) == 2 and "handoffs" not in got["pairing"] and got["handoffs"] == 7
    assert got["reuse_median_kl"]["second_over_first"] == pytest.approx(0.5)
    assert set(got["identity"]["summaries_sha256"]) == set(got["identity"]["reports_sha256"]) == {"first", "second"}
    out.unlink()
    changed = prepared(tmp_path / "c", "two", change=(IDS[4], "receiver", lambda x: x + 1))
    with pytest.raises(ValueError, match="they cannot be paired"):
        readers.main([*base, "--second-inputs", str(changed)])
    # A report of a run made on another prepared cell: the summary beside it is not that reader's.
    with pytest.raises(ValueError, match="--second-report: that run was not made on the prepared cell given"):
        readers.main([*summaries, "--second-report", report("other", a), "--second-inputs", str(b)])
    # A later pass's summary comes with its report, and that report is held to the same manifest.
    scaled = tmp_path / "scaled.json"
    scaled.write_text(json.dumps(passes(summary(KL, KEY), {"0.3 to 0.6": 7})), encoding="utf-8")
    both = ["--first-scaled", str(scaled), "--second-scaled", str(scaled), "--first-scaled-report", report("fs", a)]
    with pytest.raises(ValueError, match="--second-scaled: a summary and the report of its run are given together"):
        readers.main([*base, "--second-inputs", str(b), *both])
    with pytest.raises(ValueError, match="--second-scaled-report: that run was not made"):
        readers.main([*base, "--second-inputs", str(b), *both, "--second-scaled-report", report("ss", a)])
    assert not out.exists()                                    # nothing is written when a refusal fires
    assert readers.main([*base, "--second-inputs", str(b), *both, "--second-scaled-report", report("ss", b)]) == 0
    got = json.loads(out.read_text())
    assert got["readings"]["ruler"]["word"] == "repeats" and len(got["identity"]["reports_sha256"]) == 4


def test_the_paired_intervals_come_from_one_generator_the_kl_first_handoffs_in_id_order():
    kl = ([0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00, 1.10, 1.20],
          [0.25, 0.15, 0.45, 0.35, 0.90, 0.55, 0.20, 0.95, 0.60, 1.30, 0.70, 1.05])
    key = ([0.07, 0.01, 0.05, 0.03, 0.06, 0.02, 0.04, 0.09, 0.08, 0.12, 0.10, 0.11],
           [0.03, 0.06, 0.01, 0.09, 0.02, 0.11, 0.05, 0.04, 0.12, 0.07, 0.10, 0.08])
    ids = [f"s/i{i:02d}_traj#1" for i in range(12)]

    def reader(which, order):
        body = summary(kl[which], key[which])
        rows = [{"handoff": ids[i], "reuse": {"mean_kl": kl[which][i], "key_mean": key[which][i]}} for i in order]
        return {**body, "handoffs": rows}

    paired = {"identical": True, "handoffs": ids}
    got = readers.compare("native", CFG, paired, reader(0, range(12)), reader(1, range(12)))["paired"]
    # A fresh generator for the second correlation, or the two drawn in the other order, gives other endpoints.
    assert got["reuse_mean_kl"]["spearman"] == pytest.approx(0.7482517482517484)
    assert (got["reuse_mean_kl"]["interval"]["low"], got["reuse_mean_kl"]["interval"]["high"]) == pytest.approx(
        (0.3429602888086643, 0.950354609929078))
    assert got["reuse_key_mean"]["spearman"] == pytest.approx(0.06993006993006995)
    assert (got["reuse_key_mean"]["interval"]["low"], got["reuse_key_mean"]["interval"]["high"]) == pytest.approx(
        (-0.46619217081850534, 0.6028880866425993))
    assert (got["reuse_mean_kl"]["reading"], got["reuse_key_mean"]["reading"]) == ("orders", "does not order")
    # The handoffs are taken in id order whatever order a summary lists them in.
    shuffled = [7, 2, 11, 0, 5, 9, 1, 4, 10, 3, 8, 6]
    assert readers.compare("native", CFG, paired, reader(0, shuffled), reader(1, shuffled[::-1]))["paired"] == got


def test_a_summary_marked_incomplete_or_failed_is_refused():
    first = summary(KL, KEY)
    for change in ({"complete": False}, {"failed": {"handoff": IDS[0], "message": "a control"}}):
        with pytest.raises(ValueError, match="--second: not a complete summary of cell native"):
            readers.compare("native", CFG, PAIRED, first, {**summary(KL, KEY), **change})
        with pytest.raises(ValueError, match="--first: not a complete summary of cell native"):
            readers.compare("native", CFG, PAIRED, {**summary(KL, KEY), **change}, first)
        with pytest.raises(ValueError, match="halves: not a complete summary"):
            readers.compare("native", CFG, PAIRED, first, first, first_halves={**passes(first, wording="split"), **change},
                            second_halves=passes(first, wording="split"))


def test_the_published_summaries_against_themselves_repeat_everything():
    root = REPO_ROOT / "summaries"
    cfg = tomllib.loads((REPO_ROOT / "config" / "run-a-4b.toml").read_text(encoding="utf-8"))
    for cell in ("native", "long"):
        two, scaled, halves = (json.loads((root / folder / f"out-{cell}{tail}" / "summary.json").read_text(encoding="utf-8"))
                               for folder, tail in (("run-a", ""), ("run-a", "-scaled"), ("run-a-raw-and-halves", "-halves")))
        paired = {"identical": True, "handoffs": [row["handoff"] for row in two["handoffs"]]}
        got = readers.compare(cell, cfg, paired, two, two, scaled, scaled, halves, halves)
        assert [r["word"] for r in got["readings"].values()] == ["repeats"] * 4 and got["handoffs"] in (25, 35)
        assert got["paired"]["reuse_mean_kl"]["spearman"] == pytest.approx(1.0)
        assert got["paired"]["reuse_key_mean"]["reading"] == "orders" and got["reuse_median_kl"]["second_over_first"] == 1.0
        assert got["paired"]["reuse_mean_kl"]["interval"]["reps"] == 2000


def test_the_second_readers_config_is_the_first_with_the_model_and_revision_changed():
    first = tomllib.loads((REPO_ROOT / "config" / "run-a.toml").read_text(encoding="utf-8"))
    second = tomllib.loads((REPO_ROOT / "config" / "run-a-4b.toml").read_text(encoding="utf-8"))
    assert {k for k in first if first[k] != second[k]} == {"model", "revision"} and set(first) == set(second)
    assert (second["model"], len(second["revision"])) == ("Qwen/Qwen3-4B", 40)
