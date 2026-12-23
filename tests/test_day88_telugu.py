import runpy
from pathlib import Path

import pytest

lab = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/day88_telugu.py"))
spoken = lab["spoken_telugu"]


@pytest.mark.parametrize("raw,expected", [
    ("Python కాదు, Java.", "పైథాన్ కాదు, జావా."),
    ("DATA Analytics కోర్సు", "డేటా అనలిటిక్స్ కోర్సు"),
    ("Weekend batch ఎప్పుడు?", "వీకెండ్ బ్యాచ్ ఎప్పుడు?"),
    ("AI అసిస్టెంట్", "ఏఐ అసిస్టెంట్"),
    ("మీ refund కోసం", "మీ రిఫండ్ కోసం"),
    ("మళ్ళీ call చేయాలా?", "మళ్ళీ కాల్ చేయాలా?"),
    ("కోర్సు ఫీజు పదిహేను వేలు.", "కోర్సు ఫీజు పదిహేను వేలు."),
])
def test_approved_pronunciations(raw, expected):
    assert spoken(raw) == expected
    assert spoken(expected) == expected


@pytest.mark.parametrize("text", [
    "JavaScript", "Javaలో", "మీPython", "Python3", "Java २", "రూ. ౩",
    "₹15000", "పేరు: Ram", "AI\u200b", "ＡＩ", "<voice>", "AI\nAI",
    " ", "...", None, "క" * 241, ("batch " * 40).strip(),
])
def test_no_silent_guessing_or_dropped_characters(text):
    with pytest.raises(ValueError):
        spoken(text)


def test_comparison_scripts():
    cases = lab["CASES"]
    assert len({case[0] for case in cases}) == 6
    for _, _, text, rate in cases:
        assert 0.9 < rate < 1.1
        assert not any(c.isascii() and c.isalpha() for c in spoken(text))
    assert "ఏఐ" in spoken(cases[0][2])
    assert "పైథాన్ కాదు, జావా" in spoken(cases[1][2])
