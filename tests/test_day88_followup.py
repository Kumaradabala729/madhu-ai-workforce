"""Offline Day 88 packaging and follow-up coverage."""
import hashlib
import json
import runpy
import wave
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture
def review(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    lab = runpy.run_path(str(SCRIPTS / "day88_review.py"))
    monkeypatch.setitem(lab["package"].__globals__, "OUT", tmp_path)
    return lab


def test_new_prompts_and_rates(review):
    from day88_followup import CASES
    from day88_telugu import spoken_telugu

    assert len({c[1] for c in CASES}) == 6
    assert not {c[1] for c in CASES}.intersection(c[1] for c in review["CASES"])
    assert [c[3] for c in CASES] == [1.05, 1.05, 1.04, 1.04, 0.95, 0.95]
    for _, _, text, _ in CASES:
        assert spoken_telugu(text)
    assert "జావా కాదు, పైథాన్" in spoken_telugu(CASES[2][2])


def fixtures(root):
    records = []
    for voice in ("venkatesh", "syspin"):
        folder = root / "audio" / voice
        folder.mkdir(parents=True)
        for i in range(1, 7):
            for variant in ("base", "pace"):
                stem = f"{i}-{variant}"
                source = folder / f"{stem}.wav"
                with wave.open(str(source), "wb") as file:
                    file.setparams((1, 2, 16000, 0, "NONE", ""))
                    file.writeframes(bytes([len(records)+1, 0]) * 160)
                records.append(dict(key=f"{voice}-{stem}",
                                    sha=hashlib.sha256(source.read_bytes()).hexdigest()))
    (root / "scores.json").write_text(json.dumps(records), "utf8")


@pytest.mark.parametrize("followup", [True, False])
def test_pack_and_score_sets_separately(review, tmp_path, followup):
    fixtures(tmp_path / "followup" if followup else tmp_path)
    review["package"](followup)
    page = (tmp_path / ("Followup.html" if followup else "Listen.html")).read_text("utf8")
    assert "createMicTest" in page and "/*MIC*/" not in page
    assert ("Opening · evening" in page or r"Opening \u00b7 evening" in page) == followup
    keyfile, = tmp_path.glob("*/key.json")
    key = json.loads(keyfile.read_text())
    assert len(list(keyfile.parent.glob("*.wav"))) == 24
    for voice in ("Male", "Female"):
        assert sum(k["voice"] == voice and k["original"] == "A" for k in key) == 3
    path = tmp_path / "feedback.json"
    path.write_text(json.dumps(dict(run=keyfile.parent.name, picks=[
        {"id": k["id"], "voice": k["voice"], "choice": k["original"]} for k in key
    ])))
    results = review["score"](path)
    for counts in results.values():
        assert counts["original"] == 6 and counts["adjusted pace"] == 0


def test_unverified_clip_never_published(review, tmp_path):
    root = tmp_path / "followup"
    fixtures(root)
    (root / "audio/syspin/2-base.wav").write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs"):
        review["package"](True)
    assert not (tmp_path / "Followup.html").exists()
