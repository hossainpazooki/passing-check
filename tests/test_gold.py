"""The gold-file reading on made-up text and hand-written output files, on CPU. No real decode is read here.
Proves the rule, the wording at its edges and the refusals, not a claim."""
import json
import tomllib

import numpy as np
import pytest

from passing_check import REPO_ROOT, gold, run_a
from tests.test_run_a import CONFIG, _msg, _result

PROMPT = gold.path_runs("the tree holds pkg/core.py, lib/a/util.py and lib/b/util.py; see /repo/pkg/core.py.")


class PlainTokenizer:
    """One id per character, so a decode can be written by hand; id 1 ends a turn."""

    def encode(self, text, add_special_tokens=False):
        return [ord(c) + 2 for c in text]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(int(i) - 2) for i in ids if int(i) > 1)

    def convert_tokens_to_ids(self, tokens):
        return [1 for _ in tokens]

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return "<user>" + messages[0]["content"] + "<end><assistant>"


def test_diff_paths_reads_the_header_lines_and_nothing_else():
    patch = ("diff --git a/pkg/core.py b/pkg/core.py\n--- a/pkg/core.py\n+++ b/pkg/core.py\n@@ -1 +1 @@\n"
             "-diff --git a/x.py b/x.py\n+ok\ndiff --git a/old/name.py b/new/name.py\nrename from old/name.py\n"
             "diff --git a/pkg/core.py b/pkg/core.py\n")
    assert gold.diff_paths(patch) == ["pkg/core.py", "new/name.py"]
    assert gold.diff_paths("no header here") == []


def test_path_runs_drop_a_leading_dot_slash_and_trailing_full_stops():
    runs = gold.path_runs("See `./pkg/core.py`, core.py:245 and core.py... not core.pyx or core.py.orig; e.g. a-b_c/d.")
    assert {"pkg/core.py", "core.py", "245", "core.pyx", "core.py.orig", "e.g", "a-b_c/d"} <= runs
    assert "./pkg/core.py" not in runs and "core.py:245" not in runs and gold.path_runs("... ./ .") == frozenset()
    # A run is ASCII: a non-ASCII letter directly against a path ends it and does not glue two paths into one.
    glued = "other/__init__.pyα/testbed/pkg/core.py文件 café/pkg/core.py"
    assert gold.path_runs(glued) == {"other/__init__.py", "/testbed/pkg/core.py", "caf", "/pkg/core.py"}
    got = gold.reading(glued, ["pkg/core.py"], PROMPT)
    assert got["names"] and got["full"] and gold.reading("文pkg/core.py件", ["pkg/core.py"], PROMPT)["full"]


@pytest.mark.parametrize("text, expected", [
    ("it edited pkg/core.py today", "nfe"),                    # a FULL match; no backticks needed
    ("see /repo/pkg/core.py:120.", "nfe"),                     # an absolute path with a line number
    ("--- a/pkg/core.py", "nfe"),                              # a diff's prefix
    ("it edited core.py, line 3", "ne"),                       # a SHORT match: a base name alone, in prose
    ("it edited `core.py`.", "ne"),
    ("see pkg.core and core and xpkg/core.py", ""),            # a dotted module, an identifier, another directory
    ("see kg/core.py and core.pyx", ""),                       # not a trailing part after a slash
    ("nothing", ""),
])
def test_what_names_a_path(text, expected):
    got = gold.reading(text, ["pkg/core.py"], PROMPT)
    assert "".join(k[0] for k in ("names", "full", "every") if got[k]) == expected and not got["ambiguous"]


def test_a_short_match_the_prompt_holds_under_another_path_is_ambiguous_and_does_not_count():
    paths = ["lib/a/util.py"]
    assert gold.reading("fixed util.py", paths, PROMPT) == {"names": False, "full": False, "every": False,
                                                             "ambiguous": True}
    assert gold.reading("fixed a/util.py", paths, PROMPT)["names"]                    # no other file ends so
    both = gold.reading("fixed util.py in lib/a/util.py", paths, PROMPT)
    assert both["names"] and both["full"] and not both["ambiguous"]                  # a FULL match beside it
    alone = gold.path_runs("only /abs/lib/a/util.py, b/lib/a/util.py, a/util.py and util.py.")
    assert gold.reading("fixed util.py", paths, alone)["names"]      # every run is the target, whole or spelled shorter
    assert not gold.ambiguous("util.py", paths, alone) and gold.ambiguous("util.py", paths, alone | {"x/a/util.py"})
    # With both files in the target set, the base name is no longer ambiguous: neither run is another file.
    assert gold.reading("fixed util.py", ["lib/a/util.py", "lib/b/util.py"], PROMPT) == {
        "names": True, "full": False, "every": True, "ambiguous": False}
    two = gold.reading("core.py only", ["pkg/core.py", "pkg/other.py"], PROMPT)
    assert two["names"] and not two["every"] and not gold.reading("x", [], PROMPT)["every"]


def test_a_target_with_no_slash_is_matched_only_whole():
    assert gold.full("CHANGES.rst", "CHANGES.rst") and gold.full("b/CHANGES.rst", "CHANGES.rst")
    assert not gold.full("docs/CHANGES.rst", "CHANGES.rst") and not gold.short("CHANGES.rst", "CHANGES.rst")
    assert gold.reading("see docs/CHANGES.rst", ["CHANGES.rst"], PROMPT)["names"] is False


def test_the_sign_test_is_exact_and_two_sided():
    assert gold.sign_test(0, 0) is None
    assert gold.sign_test(1, 0) == 1.0 and gold.sign_test(3, 3) == 1.0
    assert gold.sign_test(5, 0) == gold.sign_test(0, 5) == pytest.approx(2 / 32)
    assert gold.sign_test(6, 1) == pytest.approx(2 * (1 + 7) / 128)


@pytest.mark.parametrize("lost_reuse, lost_noise, fresh, sentence", [
    (0, 0, 5, "neither loses it (0 and 0 of 5)"),
    (5, 5, 5, "REUSE loses it on as many handoffs as the noise does (5 and 5 of 5)"),
    (25, 0, 25, "REUSE loses it on more handoffs than the noise does (25 and 0 of 25)"),
    (0, 25, 25, "REUSE loses it on fewer handoffs than the noise does (0 and 25 of 25)"),
    (4, 3, 12, "REUSE loses it on more handoffs than the noise does (4 and 3 of 12)"),
])
def test_the_comparison_sentence_is_true_at_its_edges(lost_reuse, lost_noise, fresh, sentence):
    assert gold.comparison_wording(lost_reuse, lost_noise, fresh) == sentence


def test_one_vote_per_instance_and_none_when_no_instance_differs():
    assert gold.instance_test([]) == gold.instance_test([0, 0]) == {
        "voting": 0, "reuse_loses_more": 0, "noise_loses_more": 0, "p": None, "wording": "no instance differs"}
    assert gold.instance_test([2, 1, 0, -1, 1, 1, 1]) == {"voting": 6, "reuse_loses_more": 5, "noise_loses_more": 1,
                                                          "p": pytest.approx(2 * (1 + 6) / 64), "wording": None}
    assert gold.instance_test([1])["p"] == 1.0 and gold.instance_test([-1] * 6)["p"] == pytest.approx(2 / 64)


def test_the_key_deviation_is_read_as_a_predictor_only_with_five_in_each_class():
    scores = list(range(10))
    few = gold.auc_wording(scores, [True] * 4 + [False] * 6, 5)
    assert few == {"auc": None, "wording": "undefined, 4 of 10 lost", "lost": 4, "of": 10}
    assert gold.auc_wording([], [], 5)["wording"] == "undefined, 0 of 0 lost"
    assert gold.auc_wording(scores[:9], [True] * 5 + [False] * 4, 5)["auc"] is None       # under ten: always undefined
    # A higher key deviation among the lost reads above one half; ties count one half.
    assert gold.auc_wording(scores, [False] * 5 + [True] * 5, 5) == {"auc": 1.0, "wording": None, "lost": 5, "of": 10}
    assert gold.auc_wording(scores, [True] * 5 + [False] * 5, 5)["auc"] == 0.0
    assert gold.auc_wording([1.0] * 10, [True] * 5 + [False] * 5, 5)["auc"] == 0.5
    assert [gold.against(f, a) for f in (True, False) for a in (True, False)] == list(gold.OUTCOMES)


def test_the_fallback_reads_too_few_words_or_no_name_as_degenerate():
    assert not gold.degenerate("one two three `name_x`", 3)
    assert gold.degenerate("one two three four five", 3)             # names nothing: no backticked name
    assert gold.degenerate("`name_x`", 3) and not gold.degenerate("`name_x`", 1)      # too few distinct words


def _row(instance, fresh, reuse, noise, key=0.1):
    flags = lambda names: {"names": names, "full": names, "every": names, "ambiguous": False}   # noqa: E731
    block = {"paths": 1, "answerable": True, "base_names": 1, "base_names_ambiguous": 0, "reference": flags(True),
             "fresh": flags(fresh), "reuse": flags(reuse), "random_0.1": flags(noise)}
    return {"handoff": f"s/{instance}_traj#{key}", "instance": instance, "reuse_key_mean": key, "degenerate": False,
            "gold": block, "edited": block}


SETTINGS = {"floor_min": 5, "auc_min_class": 5, "noise_arm": "random_0.1", "degenerate_min_distinct_words": 20}


@pytest.mark.parametrize("fresh_names, wording", [(0, "at the floor, 0 of 12"), (4, "at the floor, 4 of 12")])
def test_at_the_floor_there_is_the_floor_line_and_nothing_else(fresh_names, wording):
    rows = [_row(f"i{k}", k < fresh_names, False, True, key=k) for k in range(12)]
    s = gold.summarize("native", rows, ["reuse", "random_0.1"], SETTINGS)
    assert s["comparison"] == {"fresh_names": fresh_names, "of": 12, "floor": True, "wording": wording}
    assert s["gold"]["rows"]["random_0.1"]["gained"] == 12 - fresh_names          # gains are counts, with no sentence


def test_the_comparison_counts_fresh_positive_handoffs_and_votes_by_instance():
    # Five instances, two handoffs each where FRESH names a gold file; one more handoff where it does not.
    rows = []
    for k in range(5):
        rows += [_row(f"i{k}", True, reuse=k >= 3, noise=True, key=2 * k), _row(f"i{k}", True, reuse=k >= 4, noise=k != 0, key=2 * k + 1)]
    rows.append(_row("i9", False, True, False, key=99))
    s = gold.summarize("native", rows, ["reuse", "random_0.1"], SETTINGS)
    c = s["comparison"]
    assert (c["fresh_names"], c["of"], c["floor"], c["lost_reuse"], c["lost_noise"]) == (10, 11, False, 7, 1)
    assert c["wording"] == "REUSE loses it on more handoffs than the noise does (7 and 1 of 10)"
    # i0: 2 against 1; i1, i2: 2 against 0; i3: 1 against 0; i4: 0 against 0, dropped.
    assert c["fresh_instances"] == 5 and c["instance_test"] == {"voting": 4, "reuse_loses_more": 4, "noise_loses_more": 0,
                                                                "p": pytest.approx(2 / 16), "wording": None}
    assert c["key_deviation_predicts_lost"]["wording"] == "undefined, 7 of 10 lost"
    assert s["gold"]["rows"]["reuse"] == {"names": 4, "full": 4, "every": 4, "ambiguous": 0, "instances_naming": 3,
                                          "kept": 3, "lost": 7, "gained": 1, "neither": 0}
    assert (s["instances"], s["gold"]["every_base_name_ambiguous"], s["gold"]["some_base_name_ambiguous"]) == (6, 0, 0)
    assert "comparison" not in s["edited"] and s["reported"] and s["per_handoff"][0]["reuse_key_mean"] == 0
    same = [_row(f"i{k}", True, True, True, key=k) for k in range(6)]
    c = gold.summarize("native", same, ["reuse", "random_0.1"], SETTINGS)["comparison"]
    assert c["wording"] == "neither loses it (0 and 0 of 6)" and c["instance_test"]["wording"] == "no instance differs"
    assert gold.summarize("native", same, ["reuse"], SETTINGS)["comparison"]["wording"] is None
    for row in same[:2]:
        row["degenerate"] = True
    held = gold.summarize("native", same, ["reuse", "random_0.1"], SETTINGS)
    assert held["reported"] is False and "gold" not in held and len(held["fresh_degenerate"]) == 2
    # Exactly a quarter is not "more than a quarter": 2 of 8 is reported.
    assert gold.summarize("native", same + same[2:4], ["reuse", "random_0.1"], SETTINGS)["reported"]


# Two submissions that share one instance (task-0): four handoffs over three instances.
HANDOFFS = {"20990101_demo": (0, 1, 2), "20990102_demo": (0,)}
BODIES = ("the agent edited pkg/core.py and ran the tests", "it changed lib/a/util.py and lib/b/util.py",
          "nothing much happened here at all")
DECODES = {     # per handoff: fresh, reuse, random, random_0.1; every FRESH carries a backticked name
    "20990101_demo/task-0": ("edited `core.py` here", "it is nothing", "zzz", "edited core.py"),
    "20990101_demo/task-1": ("fixed util.py `zeta`", "nothing named", "zzz", "fixed lib/a/util.py."),
    "20990101_demo/task-2": ("no file `zeta`", "none.py", "zzz", "no file"),
    "20990102_demo/task-0": ("see pkg/core.py `zeta`", "gone", "zzz", "pkg/core.py"),
}
TARGETS = ('floor_min = 2\nauc_min_class = 5\nnoise_arm = "random_0.1"\ndegenerate_min_distinct_words = 3\n'
           '[arm_sets]\nprobe = ["reuse", "random", "random_0.1"]\ntwo-arm = ["reuse", "random"]\n'
           '[trajectories]\nlist_sha256 = "@@LIST@@"\n[gold]\n'
           '"task-0" = ["pkg/core.py"]\n"task-1" = ["lib/a/util.py"]\n"task-2" = ["zzz/none.py"]\n'
           '[edited.20990101_demo]\n"task-0" = ["pkg/core.py", "pkg/extra.py"]\n'
           '"task-1" = ["lib/a/util.py", "lib/b/util.py"]\n"task-2" = ["zzz/none.py"]\n'
           '[edited.20990102_demo]\n"task-0" = ["pkg/other.py"]\n')
A0, A1, A2, B0 = (f"{s}/task-{i}_traj#1" for s, tasks in HANDOFFS.items() for i in tasks)


def _trajectory(body, response):
    return json.dumps([[_msg("HumanMessage", "task " + body), _result("working on " + body, "model-a")],
                       [[_msg("HumanMessage", "history: working on " + body + ". summarise in points")],
                        _result(response, "model-b")]])


@pytest.fixture
def cell(tmp_path, monkeypatch):
    for module in (run_a, gold):
        monkeypatch.setattr(module.AutoTokenizer, "from_pretrained", lambda *a, **k: PlainTokenizer())
    traces = tmp_path / "traces"
    for submission, tasks in HANDOFFS.items():
        (traces / submission).mkdir(parents=True)
        for i in tasks:
            (traces / submission / f"task-{i}_traj.json").write_text(
                _trajectory(BODIES[i], "1. " + BODIES[i] + " and core.py was read"), encoding="utf-8")
    config = tmp_path / "run-a.toml"
    config.write_text(CONFIG, encoding="utf-8")
    inputs = tmp_path / "in"
    run_a.main(["--prepare", "--traces", str(traces), "--config", str(config), "--cell", "native", "--inputs", str(inputs)])
    manifest = json.loads((inputs / "manifest.json").read_text())
    assert sorted(r["handoff"] for r in manifest["records"]) == [A0, A1, A2, B0]
    tok, sha = PlainTokenizer(), run_a.digest(inputs / "manifest.json")

    def ids(text):
        return np.asarray(tok.encode(text) + [1, 5, 5], np.int64)      # an end of turn, then tokens never read

    def write_pass(name, arms, column):
        folder = tmp_path / name
        folder.mkdir()
        scores = {}
        for k, row in enumerate(sorted(manifest["records"], key=lambda r: r["handoff"])):
            texts = DECODES[row["handoff"].split("_traj#")[0]]
            arrays = {"fresh_decode": ids(texts[0]), "reuse_key": np.asarray([0.1 * (k + 1)])}
            arrays.update({f"{arm}_decode": ids(texts[column[arm]]) for arm in arms})
            np.savez_compressed(folder / row["file"], **arrays)
            scores[row["handoff"]] = {"file": row["file"], "sha256": run_a.digest(folder / row["file"])}
        run_a.write(folder / "report.json", {"identity": {"manifest_sha256": sha}, "arms": arms, "complete": True,
                                             "scores": scores})
        return folder

    main = write_pass("out", ["reuse", "random"], {"reuse": 1, "random": 2})
    scaled = write_pass("out-scaled", ["random_0.1"], {"random_0.1": 3})
    targets = tmp_path / "gold-files.toml"

    def table(text=TARGETS):
        listing = gold.corpus(sorted(p for p in traces.iterdir()))["list_sha256"]
        targets.write_text(text.replace("@@LIST@@", listing), encoding="utf-8")

    table()
    base = ["--config", str(targets), "--cell", "native", "--inputs", str(inputs), "--traces", str(traces),
            "--main", str(main)]
    return tmp_path, base, scaled, table


def test_the_reading_end_to_end_on_made_up_decodes(cell):
    tmp_path, base, scaled, table = cell
    out = tmp_path / "gold.json"
    probe = [*base, "--pass", str(scaled), "--arms", "probe", "--output", str(out)]
    assert gold.main(probe) == 0
    s = json.loads(out.read_text())
    # An instance is counted once however many submissions hold it: four handoffs, three instances.
    assert (s["handoffs"], s["instances"], s["arms"], s["arm_set"]) == (4, 3, ["reuse", "random", "random_0.1"], "probe")
    g = s["gold"]
    assert g["answerable"] == 3 and g["not_answerable"] == [A2] and g["more_than_one_path"] == 0
    assert (g["every_base_name_ambiguous"], g["some_base_name_ambiguous"]) == (1, 0)     # util.py, from R and the table
    assert g["rows"]["reference"]["names"] == 3 and g["rows"]["reference"]["full"] == 3      # the complete response
    # FRESH: `core.py` and pkg/core.py name the gold file; util.py is ambiguous where R holds lib/b/util.py too.
    assert g["rows"]["fresh"] == {"names": 2, "full": 1, "every": 2, "ambiguous": 1, "instances_naming": 1}
    assert {k: g["rows"]["reuse"][k] for k in gold.OUTCOMES} == {"kept": 0, "lost": 2, "gained": 1, "neither": 1}
    assert {k: g["rows"]["random"][k] for k in gold.OUTCOMES} == {"kept": 0, "lost": 2, "gained": 0, "neither": 2}
    assert {k: g["rows"]["random_0.1"][k] for k in ("full", *gold.OUTCOMES)} == {"full": 2, "kept": 2, "lost": 0,
                                                                                "gained": 1, "neither": 1}
    # Both handoffs FRESH names one on are the same instance: one instance votes, not two.
    assert s["comparison"] == {
        "fresh_names": 2, "of": 4, "floor": False, "lost_reuse": 2, "lost_noise": 0, "fresh_instances": 1,
        "wording": "REUSE loses it on more handoffs than the noise does (2 and 0 of 2)",
        "instance_test": {"voting": 1, "reuse_loses_more": 1, "noise_loses_more": 0, "p": 1.0, "wording": None},
        "key_deviation_predicts_lost": {"auc": None, "wording": "undefined, 2 of 2 lost", "lost": 2, "of": 2}}
    e = s["edited"]
    # The edited files are the submission's own: the second submission edited another file of the same instance.
    assert e["more_than_one_path"] == 2 and e["every_base_name_ambiguous"] == 0
    assert e["rows"]["fresh"] == {"names": 2, "full": 0, "every": 1, "ambiguous": 0, "instances_naming": 2}
    rows = {r["handoff"]: r for r in s["per_handoff"]}
    assert [rows[h]["gold"]["fresh"] for h in (A0, A1, A2, B0)] == ["ne", "a", "-", "nfe"]
    assert rows[B0]["edited"]["fresh"] == "-" and rows[B0]["instance"] == rows[A0]["instance"] == "task-0"
    assert rows[A1]["reuse_key_mean"] == pytest.approx(0.2) and rows[A1]["gold"]["base_names_ambiguous"] == 1
    identity = s["identity"]
    assert set(identity["reports_sha256"]) == {"out", "out-scaled"} and identity["reader"] == {"model": "tiny", "revision": "none"}
    assert sorted(identity["trajectories"]["files"]) == [h.split("#")[0] + ".json" for h in (A0, A1, A2, B0)]
    assert identity["tokenizers"] and identity["transformers"]
    # The floor, and the fallback: under five distinct words three of the four FRESH decodes are degenerate.
    table(TARGETS.replace("floor_min = 2", "floor_min = 3"))
    assert gold.main(probe) == 0
    assert json.loads(out.read_text())["comparison"] == {"fresh_names": 2, "of": 4, "floor": True,
                                                         "wording": "at the floor, 2 of 4"}
    table(TARGETS.replace("degenerate_min_distinct_words = 3", "degenerate_min_distinct_words = 5"))
    assert gold.main(probe) == 0
    held = json.loads(out.read_text())
    assert held["reported"] is False and held["fresh_degenerate"] == [A0, A1, A2] and "gold" not in held


def test_the_arms_read_must_be_exactly_a_set_of_the_table(cell):
    tmp_path, base, scaled, table = cell
    out = ["--output", str(tmp_path / "gold.json")]
    with pytest.raises(ValueError, match="not the set 'probe'"):       # the comparator is missing: a refusal
        gold.main([*base, "--arms", "probe", *out])
    with pytest.raises(ValueError, match="not the set 'two-arm'"):
        gold.main([*base, "--pass", str(scaled), "--arms", "two-arm", *out])
    with pytest.raises(ValueError, match="arm random_0.1 is stored by two passes"):
        gold.main([*base, "--pass", str(scaled), "--pass", str(scaled), "--arms", "probe", *out])
    assert gold.main([*base, "--arms", "two-arm", *out]) == 0           # a set with no noise arm: counts only
    counts = json.loads((tmp_path / "gold.json").read_text())
    assert counts["comparison"] == {"fresh_names": 2, "of": 4, "floor": False, "wording": None}
    assert counts["gold"]["rows"]["reuse"]["lost"] == 2


def test_a_changed_file_response_fresh_decode_or_cell_is_refused(cell):
    tmp_path, base, scaled, table = cell
    out = ["--arms", "probe", "--output", str(tmp_path / "gold.json")]
    with pytest.raises(ValueError, match="another cell"):
        gold.main([*[a if a != "native" else "long" for a in base], "--pass", str(scaled), *out])
    with pytest.raises(ValueError, match="two-arm run"):
        gold.main([*base[:-1], str(scaled), *out])
    # A trajectory whose recorded response changed: first not the pinned corpus, then, with the pin moved, a
    # response whose first tokens are not the prepared continuation.
    trajectory = tmp_path / "traces" / "20990101_demo" / "task-2_traj.json"
    original = trajectory.read_text(encoding="utf-8")
    trajectory.write_text(_trajectory(BODIES[2], "9. another answer entirely"), encoding="utf-8")
    with pytest.raises(ValueError, match="not the corpus the table pins"):
        gold.main([*base, "--pass", str(scaled), *out])
    table()
    with pytest.raises(ValueError, match="first tokens differ from the prepared continuation"):
        gold.main([*base, "--pass", str(scaled), *out])
    trajectory.write_text(original, encoding="utf-8")
    table()
    assert gold.main([*base, "--pass", str(scaled), *out]) == 0
    report = json.loads((scaled / "report.json").read_text())
    name = next(iter(report["scores"].values()))["file"]
    with np.load(scaled / name) as arrays:
        changed = dict(arrays)
    changed["fresh_decode"] = changed["fresh_decode"] + 1
    np.savez_compressed(scaled / name, **changed)
    with pytest.raises(ValueError, match="differs from the report"):
        gold.main([*base, "--pass", str(scaled), *out])
    for result in report["scores"].values():
        result["sha256"] = run_a.digest(scaled / result["file"])
    run_a.write(scaled / "report.json", report)
    with pytest.raises(ValueError, match="fresh decode differs"):
        gold.main([*base, "--pass", str(scaled), *out])


def test_the_committed_table_holds_a_target_for_every_instance_it_lists():
    cfg = tomllib.loads((REPO_ROOT / "config" / "gold-files.toml").read_text(encoding="utf-8"))
    assert (cfg["floor_min"], cfg["auc_min_class"], cfg["noise_arm"], cfg["degenerate_min_distinct_words"]) == (
        5, 5, "random_0.1", 20)
    assert len(cfg["arm_sets"]["first-reader"]) == 11 == len(set(cfg["arm_sets"]["first-reader"]))
    assert cfg["arm_sets"]["two-arm-and-noise"] == cfg["arm_sets"]["first-reader"][:5]
    assert cfg["arm_sets"]["two-arm"] == ["reuse", "random"] and cfg["noise_arm"] in cfg["arm_sets"]["two-arm-and-noise"]
    assert len(cfg["trajectories"]["list_sha256"]) == 64
    assert len(cfg["gold"]) == 31 and all(paths and len(set(paths)) == len(paths) for paths in cfg["gold"].values())
    assert all("/" in p and p.endswith(".py") for paths in cfg["gold"].values() for p in paths)
    assert set(cfg["edited"]) == set(cfg["predictions"]) and len(cfg["dataset"]["sha256"]) == 64
    for submission, table in cfg["edited"].items():
        assert len(table) == 30 and set(table) <= set(cfg["gold"]) and all(table.values())
        assert len(cfg["predictions"][submission]["commit"]) == 40
    assert set().union(*map(set, cfg["edited"].values())) == set(cfg["gold"])
