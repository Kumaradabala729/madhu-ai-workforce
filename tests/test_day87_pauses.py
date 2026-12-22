"""Signal invariants for the offline Telugu listening study."""
import runpy
from pathlib import Path

import pytest

study = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/day87_pauses.py"))
shorten = study["shorten"]
speech = [500, -700] * 160


@pytest.mark.parametrize("samples", [
    [], [0] * 9600, [0] * 9600 + speech, speech + [0] * 9600,
    speech + [0] * 4799 + speech, speech + [65] * 9600 + speech,
    speech + [0] * 3200 + [100] + [0] * 3200 + speech,
])
def test_no_unwanted_edits(samples):
    assert shorten(samples) == (samples, [])


@pytest.mark.parametrize("blocks,cut", [(30, 6), (36, 9), (53, 12), (100, 12)])
def test_bounded_gap(blocks, cut):
    source = speech + [64, -64] * (80 * blocks) + speech
    edited, changes = shorten(source)
    assert changes == [(20, blocks * 10, cut * 10)]
    assert len(source) - len(edited) == cut * 160
    assert edited[:320] == edited[-320:] == speech
    assert max(map(abs, edited[320:-320])) <= 64


def test_multiple_gaps_and_partial_frame():
    source = speech + [0] * 4800 + speech + [0] * 9600 + speech + [99]
    edited, changes = shorten(source)
    assert changes == [(20, 300, 60), (340, 600, 120)]
    assert edited == speech + [0] * 3840 + speech + [0] * 7680 + speech + [99]


score = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/day87_score.py"))
key = [{"id": 1, "voice": "Male", "original": "A"},
       {"id": 2, "voice": "Female", "original": "B"}]


@pytest.mark.parametrize("choice,expected", [
    ("A", ("original", "shortened")), ("B", ("shortened", "original")),
    ("", ("skipped", "skipped")), ("No difference", ("No difference",) * 2),
    ("Both need work", ("Both need work",) * 2),
])
def test_blind_choices(choice, expected):
    totals = score["summarize"](key, [{"id": i, "choice": choice} for i in (2, 1)])
    assert totals == {"Male": {expected[0]: 1}, "Female": {expected[1]: 1}}


@pytest.mark.parametrize("ids,choice", [([1, 1], "A"), ([2], "B"), ([1, 2], "C")])
def test_invalid_review(ids, choice):
    with pytest.raises(ValueError):
        score["summarize"](key, [{"id": i, "choice": choice} for i in ids])


@pytest.mark.parametrize("field,value", [
    ("voice", "Female"), ("id", True), ("id", 1.0),
])
def test_mismatched_review(field, value):
    picks = [{"id": 1, "voice": "Male", "choice": "B"}, {"id": 2, "choice": ""}]
    picks[0][field] = value
    with pytest.raises(ValueError):
        score["summarize"](key, picks)


@pytest.mark.parametrize("bad_key", [
    [], key + [key[0]], [dict(key[0], original="C"), key[1]],
    [dict(key[0], voice="Unknown"), key[1]],
])
def test_invalid_key(bad_key):
    picks = [{"id": i, "choice": "A"} for i in {row["id"] for row in bad_key}]
    with pytest.raises(ValueError):
        score["summarize"](bad_key, picks)


@pytest.mark.parametrize("encoding", ["utf8", "utf-8-sig"])
def test_saved_review(tmp_path, encoding):
    import json

    folder = tmp_path / "0123456789"
    folder.mkdir()
    (folder / "key.json").write_text(json.dumps(key), encoding)
    review = tmp_path / "review.json"
    review.write_text(json.dumps({"run": folder.name, "picks": [
        {"id": 1, "choice": "A"}, {"id": 2, "choice": "B"},
    ]}), encoding)
    assert score["score_review"](review, tmp_path) == {
        "Male": {"original": 1}, "Female": {"original": 1},
    }


@pytest.mark.parametrize("run", ["../badpath", "0123456789", 123])
def test_overall_feedback_never_becomes_pair_scores(tmp_path, run):
    import json

    review = tmp_path / "review.json"
    review.write_text(json.dumps({"run": run, "feedback": "No difference"}), "utf8")
    with pytest.raises(ValueError):
        score["score_review"](review, tmp_path)
