from pathlib import Path
import runpy
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
fee_match = runpy.run_path(str(SCRIPTS/"day88_fees.py"))["fee_match"]
report = runpy.run_path(str(SCRIPTS/"day88_report.py"))


@pytest.mark.parametrize("text,expected", [
    ("eight thousand rupees", "spelled"), ("8,000 rupees", "numeric_8000"),
    ("₹८०००", "numeric_8000"), ("80000", "conflicting_or_other_digits"),
    ("8000 or 7000", "conflicting_or_other_digits"), ("80,00", "conflicting_or_other_digits"),
    ("eight hundred", "review"), ("eighty thousand", "review"),
])
def test_amount_diagnostics(text, expected):
    assert fee_match(text, "eight thousand") == expected


def test_no_fabricated_percentiles():
    assert report["stats"]([]) == {"n":0}
    row = report["stats"](range(1,31))
    assert row["median"]==15.5 and row["p95"]==29 and "p99" not in row
    assert report["stats"](range(1,101))["p99"]==99
    errors = report["group"]([{"ok":False, "failure":"VoiceTimeoutError","peak_mib":45}])
    assert errors["timeout_rate"]==errors["failure_rate"]==1 and errors["ms"]["n"]==0


def test_reference_integrity_and_all_rates(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    bench = runpy.run_path(str(SCRIPTS/"day88_bench.py"))
    from day88_cases import CASES, RATES, trials
    assert len(CASES)==20
    assert sorted(RATES)==[85,90,95,100,105,110,115]
    for lang in ("te","hi","en","mix"):
        rows=list(trials(lang))
        assert len({r[0] for r in rows})==len(rows)
        assert len([r for r in rows if r[-1]!=1])==30
        for _,text,entity,_ in rows:
            result=bench["error_counts"](text,text,entity,lambda a,b:int(a!=b))
            assert result["entity_hit"] and result["edits"]==result["word_errors"]==0
    assert not bench["error_counts"]("Java","JavaScript","Java",lambda a,b:1)["entity_hit"]


def test_pitch_and_internal_silence():
    import numpy as np
    measure=runpy.run_path(str(SCRIPTS/"day88_acoustics.py"))["measure"]
    tone=.3*np.sin(np.arange(16000)*2*np.pi*200/16000)
    row=measure(np.concatenate([tone,np.zeros(3200),tone]))
    assert 190 < row["median_f0_hz"] < 210
    assert row["quiet_gaps_ms"]==[200]
    assert measure(np.zeros(1600))["median_f0_hz"] is None
