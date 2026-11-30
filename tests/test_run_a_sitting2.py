"""The two later passes of Run A on the synthetic trajectory and the tiny random model of test_run_a, on CPU:
a cell with no chat wrapper, and REUSE's keys and values read apart. Proves the plumbing, not a claim."""
import json
import tomllib

import numpy as np
import pytest

from passing_check import REPO_ROOT, run_a
from tests.test_run_a import CONFIG, setup  # noqa: F401  (the fixture)

CPU = ["--device", "cpu"]


def _two_arm(tmp_path, traces, base):
    run_a.main(["--prepare", "--traces", str(traces), *base])
    run_a.main(["--run", *base, "--output", str(tmp_path / "out"), *CPU])
    return json.loads((tmp_path / "in" / "manifest.json").read_text())


def test_a_cell_with_no_wrapper_is_the_wrapped_cell_without_its_template(setup):  # noqa: F811
    tmp_path, traces, base = setup
    wrapped = _two_arm(tmp_path, traces, base)
    ids = [r["handoff"] for r in wrapped["records"]]
    config = tmp_path / "run-a-raw.toml"
    config.write_text(CONFIG.replace("[cells.native]\ncontext_cap = 400\n", "")
                      + '[cells.native-raw]\nunwrapped = "native"\ncontext_cap = 400\noutside_median_kl = 1e-9\n'
                      + "[cells.native-raw.outside_mean_kl]\n" + "".join(f'"{i}" = 0.5\n' for i in ids), encoding="utf-8")
    raw = ["--config", str(config), "--cell", "native-raw", "--inputs", str(tmp_path / "in-raw")]
    with pytest.raises(ValueError, match="pass --wrapped"):
        run_a.main(["--prepare", *raw])
    assert run_a.main(["--prepare", *raw, "--wrapped", str(tmp_path / "in")]) == 0
    with pytest.raises(ValueError, match="never overwritten"):
        run_a.main(["--prepare", *raw, "--wrapped", str(tmp_path / "in")])
    manifest = json.loads((tmp_path / "in-raw" / "manifest.json").read_text())
    head, tail = wrapped["template_head"], wrapped["template_tail"]
    assert (manifest["template_head"], manifest["template_tail"], manifest["included"]) == (0, 0, 3)
    assert manifest["unwrapped"] == {"cell": "native", "manifest_sha256": run_a.digest(tmp_path / "in" / "manifest.json"),
                                     "template_head": head, "template_tail": tail} and head == 6 and tail > 0
    for row in manifest["records"]:
        with np.load(tmp_path / "in-raw" / row["file"]) as ours, np.load(tmp_path / "in" / row["file"]) as theirs:
            assert np.array_equal(ours["receiver"], theirs["receiver"][head:-tail])
            assert np.array_equal(ours["pairs"] + [0, head], theirs["pairs"])
            assert np.array_equal(ours["sender"], theirs["sender"]) and np.array_equal(ours["continuation"], theirs["continuation"])
            assert row["ends_matched"] == bool(ours["pairs"][-1, 1] == len(ours["receiver"]) - 1)
    out, alone = tmp_path / "out-raw", tmp_path / "out-raw-reuse-only"
    # The other passes read a wrapped cell, and the reduced form belongs to a cell with no wrapper.
    scaled = tmp_path / "scaled.toml"
    scaled.write_text("scales = [0.3]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no wrapper reads REUSE and RANDOM only"):
        run_a.main(["--run", *raw, "--output", str(out), *CPU, "--scaled", str(scaled)])
    with pytest.raises(ValueError, match="reduced form of a cell with no wrapper"):
        run_a.main(["--run", *base, "--output", str(tmp_path / "never"), *CPU, "--reuse-only"])
    assert run_a.main(["--run", *raw, "--output", str(out), *CPU]) == 0
    summarize = ["--summarize", *raw, "--output", str(out)]
    with pytest.raises(ValueError, match="pass --wrapped"):
        run_a.main([*summarize, "--main", str(tmp_path / "out")])
    against = ["--wrapped", str(tmp_path / "in"), "--main", str(tmp_path / "out")]
    assert run_a.main([*summarize, *against]) == 0
    report = json.loads((out / "report.json").read_text())
    summary = json.loads((out / "summary.json").read_text())
    assert report["pass"] == summary["pass"] == "raw" and summary["arms"] == ["reuse", "random"]
    assert report["identity"]["reuse_only"] is False and summary["scored"] == summary["registered"] == 3
    assert summary["controls"]["fresh_repeat"] == {"max_logit_error": 0.0}            # no decode to repeat
    assert 0 < summary["controls"]["prefix_copy"]["max_logit_error"] <= 0.0005
    assert summary["controls"]["layer0_reuse_key"] <= 1e-6
    assert summary["controls"]["random_key_ratio"] == pytest.approx(1.0, abs=1e-3)
    main_rows = {}
    for row in summary["handoffs"]:
        with np.load(out / report["scores"][row["handoff"]]["file"]) as arrays, \
                np.load(tmp_path / "out" / report["scores"][row["handoff"]]["file"]) as main_arrays:
            assert not [name for name in arrays.files if name.endswith("_decode")]
            n = len(arrays["continuation"]) - 1
            assert row["scored_tokens"] == n and arrays["reuse_kl"].shape == arrays["fresh_entropy"].shape == (n,)
            assert row["wrapped_kl"] == pytest.approx(float(main_arrays["reuse_kl"][1:].mean()))
            main_rows[row["handoff"]] = float(main_arrays["reuse_key"].mean())
        assert row["ratio_to_wrapped"] == pytest.approx(row["reuse"]["mean_kl"] / row["wrapped_kl"])
        assert row["ratio_to_outside"] == pytest.approx(row["reuse"]["mean_kl"] / 0.5) and row["outside_kl"] == 0.5
        assert row["fresh"]["entropy"] > 0 and 0 < row["fresh"]["top_prob"] <= 1
        assert row["random"]["key_mean"] == pytest.approx(row["reuse"]["key_mean"], rel=1e-3)
    got = summary["against_wrapped"]
    there, here = got["wrapped_kl"]["median"], summary["table"]["reuse"]["mean_kl"]["median"]
    assert got["gap_closed"] == pytest.approx((there - here) / (there - 1e-9))
    assert got["wording"] == run_a.gap_wording(got["gap_closed"]) and 0 <= got["lower_than_wrapped"] <= 3
    ratios = [r["ratio_to_outside"] for r in summary["handoffs"]]
    assert got["outside"] == {"ratio": got["outside"]["ratio"], "min": min(ratios), "max": max(ratios),
                              "within_10_percent": sum(abs(x - 1) <= 0.1 for x in ratios)}
    for closed, wording in ((1.2, "accounts for the gap"), (0.8, "accounts for the gap"),
                            (0.79, "accounts for part of the gap"), (0.2, "accounts for part of the gap"),
                            (0.19, "does not account for the gap"), (-0.3, "does not account for the gap")):
        assert run_a.gap_wording(closed) == wording
    # The reduced form reads REUSE alone, keeps the first-handoff controls, and is its own run.
    assert run_a.main(["--run", *raw, "--output", str(alone), *CPU, "--reuse-only"]) == 0
    assert run_a.main(["--summarize", *raw, "--output", str(alone), *against]) == 0
    report_alone = json.loads((alone / "report.json").read_text())
    summary_alone = json.loads((alone / "summary.json").read_text())
    assert report_alone["arms"] == ["reuse"] and report_alone["identity"]["reuse_only"] is True
    assert set(summary_alone["controls"]) == {"fresh_repeat", "prefix_copy", "layer0_reuse_key"}
    assert summary_alone["table"]["reuse"] == summary["table"]["reuse"] and "random" not in summary_alone["table"]
    with pytest.raises(ValueError, match="resume refused"):
        run_a.main(["--run", "--resume", *raw, "--output", str(alone), *CPU])
    # Refusals of the summary: inputs that are not the ones the cell was made from, and a --main that is another pass.
    other = tmp_path / "in-other"
    other.mkdir()
    (other / "manifest.json").write_text(json.dumps(wrapped | {"observed": 4}))
    with pytest.raises(ValueError, match="not the prepared input this cell was made from"):
        run_a.main([*summarize, "--wrapped", str(other), "--main", str(tmp_path / "out")])
    with pytest.raises(ValueError, match="--main must be the two-arm run's output"):
        run_a.main([*summarize, "--wrapped", str(tmp_path / "in"), "--main", str(alone)])
    # A cell made from another cell's inputs is refused at preparation.
    config.write_text(config.read_text().replace('unwrapped = "native"', 'unwrapped = "long"'), encoding="utf-8")
    with pytest.raises(ValueError, match="not the cell this one unwraps"):
        run_a.main(["--prepare", "--config", str(config), "--cell", "native-raw", "--inputs", str(tmp_path / "in-raw-2"),
                    "--wrapped", str(tmp_path / "in")])


def test_the_keys_and_values_pass_reads_each_half_exactly_and_its_shares_sum_to_one(setup, monkeypatch):  # noqa: F811
    tmp_path, traces, base = setup
    _two_arm(tmp_path, traces, base)
    main_out, out, forced = tmp_path / "out", tmp_path / "out-halves", tmp_path / "out-halves-forced"
    halves, no_decode, scaled = tmp_path / "halves.toml", tmp_path / "halves-forced.toml", tmp_path / "scaled.toml"
    halves.write_text("decode = true\n", encoding="utf-8")
    no_decode.write_text("decode = false\n", encoding="utf-8")
    scaled.write_text("scales = [0.3]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="three passes"):
        run_a.main(["--run", *base, "--output", str(out), *CPU, "--halves", str(halves), "--scaled", str(scaled)])
    assert not out.exists()
    assert run_a.main(["--run", *base, "--output", str(out), *CPU, "--halves", str(halves)]) == 0
    with pytest.raises(ValueError, match="pass --main"):
        run_a.main(["--summarize", *base, "--output", str(out)])
    assert run_a.main(["--summarize", *base, "--output", str(out), "--main", str(main_out)]) == 0
    report = json.loads((out / "report.json").read_text())
    summary = json.loads((out / "summary.json").read_text())
    assert report["pass"] == summary["pass"] == "halves" and summary["arms"] == report["arms"] == ["keys", "values"]
    assert summary["decoded"] is True and summary["scored"] == summary["registered"] == 3
    assert "halves_sha256" in report["identity"]
    exact = {"keys_key_is_reuse": True, "keys_value_max": 0.0, "values_key_max": 0.0, "values_value_is_reuse": True}
    assert all(score["controls"]["halves"] == exact for score in report["scores"].values())
    assert summary["controls"]["fresh_repeat"] == {"max_logit_error": 0.0, "decode_identical": True}
    main_rows = {r["handoff"]: r for r in json.loads(_summarized(base, main_out))["handoffs"]}
    for row in summary["handoffs"]:
        again, main_row = row["reuse_again"], main_rows[row["handoff"]]
        assert again["mean_kl"] == pytest.approx(main_row["reuse"]["mean_kl"], rel=1e-9)
        assert again["key_mean"] == pytest.approx(main_row["reuse"]["key_mean"], rel=1e-9)
        assert row["keys"]["key_mean"] == again["key_mean"] and row["keys"]["value_mean"] == 0
        assert row["values"]["key_mean"] == 0 and row["values"]["value_mean"] == again["value_mean"] > 0
        for span in ("all", "first", "rest"):
            parts = row["shares"][span]
            assert parts["keys"] + parts["values"] + parts["together"] == pytest.approx(1.0)
        for arm in ("keys", "values"):
            tokens = row["scored_tokens"]
            assert row[arm]["mean_kl"] * tokens == pytest.approx(row[arm]["first_kl"] + row[arm]["rest_kl"] * (tokens - 1))
            assert row[arm]["kl_over_reuse"] == pytest.approx(row[arm]["mean_kl"] / again["mean_kl"])
            assert 0 <= row[arm]["common_share"] <= 1 and row[arm]["overlap"] is None      # a random model names nothing
        assert row["variance_over_twice_kl"] > 0 and row["fresh"]["entropy"] > 0
        assert row["fresh"]["entropy"] * row["scored_tokens"] == pytest.approx(
            row["fresh"]["first_entropy"] + row["fresh"]["rest_entropy"] * (row["scored_tokens"] - 1))
        with np.load(out / report["scores"][row["handoff"]]["file"]) as arrays:
            assert (arrays["cov_reuse_reuse"] >= 0).all() and "reuse_decode" not in arrays.files
            assert arrays["keys_decode"].shape == arrays["values_decode"].shape == arrays["fresh_decode"].shape
    for span in ("all", "first", "rest"):
        cell = summary["shares"][span]
        assert cell["wording"] == run_a.carry_wording(cell["keys"]["median"], cell["values"]["median"])
    assert summary["value_deviation_orders_kl"]["reading"] in {"orders", "orders weakly", "does not order",
                                                               "orders in reverse", "undefined"}
    assert summary["table"]["keys"]["decode_changed"] + sum(r["keys"]["identical"] for r in summary["handoffs"]) == 3
    assert summary["table"]["keys"]["overlap"] is None and summary["table"]["keys"]["common_share"] is not None
    for keys, values, wording in ((0.7, 0.2, "the keys carry it"), (0.69, 0.3, "split"), (0.1, 0.7, "the values carry it"),
                                  (0.8, 0.8, "each alone carries it"), (0.7, 0.7, "each alone carries it"),
                                  (0.4, 0.4, "split"), (1.1, -0.2, "the keys carry it")):
        assert run_a.carry_wording(keys, values) == wording
    # The reduced form: no decode under the two arms, the same teacher-forced readings and shares.
    assert run_a.main(["--run", *base, "--output", str(forced), *CPU, "--halves", str(no_decode)]) == 0
    assert run_a.main(["--summarize", *base, "--output", str(forced), "--main", str(main_out)]) == 0
    reduced = json.loads((forced / "summary.json").read_text())
    assert reduced["decoded"] is False and "common_share" not in reduced["table"]["keys"]
    assert reduced["shares"] == summary["shares"] and reduced["reuse_again"] == summary["reuse_again"]
    assert reduced["table"]["values"]["mean_kl"] == summary["table"]["values"]["mean_kl"]
    with np.load(forced / next(iter(json.loads((forced / "report.json").read_text())["scores"].values()))["file"]) as arrays:
        assert not [name for name in arrays.files if name.endswith("_decode") and name != "fresh_decode"]
    # A two-arm run whose REUSE is not this pass's REUSE is refused.
    other = tmp_path / "main-other"
    other.mkdir()
    for path in main_out.glob("*.npz"):
        with np.load(path) as arrays:
            np.savez_compressed(other / path.name, **({k: arrays[k] for k in arrays.files} | {"reuse_kl": arrays["reuse_kl"] * 2}))
    with pytest.raises(ValueError, match="made again, differs from the two-arm run's"):
        run_a.main(["--summarize", *base, "--output", str(out), "--main", str(other)])
    # An arm that is not the half it is named for stops the pass, and the failure is recorded.
    real = run_a.value_deviation
    monkeypatch.setattr(run_a, "value_deviation", lambda fresh, states: real(fresh, states) + 1e-9)
    with pytest.raises(ValueError, match="not the half it is named for"):
        run_a.main(["--run", *base, "--output", str(tmp_path / "out-halves-bad"), *CPU, "--halves", str(halves)])
    failed = json.loads((tmp_path / "out-halves-bad" / "report.json").read_text())
    assert not failed["scores"] and failed["failed"]["controls"]["halves"]["keys_value_max"] > 0


def _summarized(base, folder):
    run_a.main(["--summarize", *base, "--output", str(folder)])
    return (folder / "summary.json").read_text()


def test_the_registered_files_of_the_two_passes_hold_what_the_code_reads():
    main_cfg = tomllib.loads((REPO_ROOT / "config" / "run-a.toml").read_text(encoding="utf-8"))
    raw_cfg = tomllib.loads((REPO_ROOT / "config" / "run-a-raw.toml").read_text(encoding="utf-8"))
    # The cell with no wrapper is read under run-a.toml's settings: the two files differ only in their cells.
    assert {k: v for k, v in main_cfg.items() if k != "cells"} == {k: v for k, v in raw_cfg.items() if k != "cells"}
    assert set(raw_cfg["cells"]) == {"native-raw", "long-raw"}
    for name, cell in raw_cfg["cells"].items():
        wrapped = main_cfg["cells"][cell["unwrapped"]]
        assert cell["unwrapped"] + "-raw" == name and cell["context_cap"] == wrapped["context_cap"]
        assert cell.get("rope") == wrapped.get("rope")
    outside = raw_cfg["cells"]["long-raw"]["outside_mean_kl"]
    assert len(outside) == 35 and round(sorted(outside.values())[17], 4) == raw_cfg["cells"]["long-raw"]["outside_median_kl"]
    assert "outside_median_kl" not in raw_cfg["cells"]["native-raw"]
    assert tomllib.loads((REPO_ROOT / "config" / "run-a-halves.toml").read_text(encoding="utf-8")) == {"decode": True}
    assert tomllib.loads((REPO_ROOT / "config" / "run-a-halves-teacher-forced.toml").read_text(encoding="utf-8")) == {"decode": False}
