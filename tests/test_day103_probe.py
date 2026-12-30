"""Offline checks for the one-use connectivity probe."""
import asyncio
import json
from pathlib import Path
import runpy

import pytest

probe = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/day103_probe.py"))


def test_default_probe_stays_local(monkeypatch):
    async def unexpected(*args, **kwargs):
        pytest.fail("Default probe started a tunnel")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", unexpected)
    asyncio.run(probe["run"]())


@pytest.mark.parametrize("suffix", ["dev", "app"])
def test_free_agent_event(suffix):
    host = "test-only.ngrok-free." + suffix
    event = json.dumps({"msg": "started tunnel", "url": "https://" + host}).encode()
    assert probe["ngrok_host"](event) == host


@pytest.mark.parametrize("url", ["http://lab.ngrok-free.app", "https://lab.ngrok-free.app.invalid",
                                 "https://test@lab.ngrok-free.dev", "https://lab.ngrok-free.app/?x"])
def test_unexpected_endpoint_rejected(url):
    with pytest.raises(RuntimeError):
        probe["ngrok_host"](json.dumps({"msg": "started tunnel", "url": url}).encode())


def test_agent_error_does_not_log_private_details(capsys):
    with pytest.raises(RuntimeError):
        probe["ngrok_host"](b"private-details ERR_NGROK_123 private-details")
    assert capsys.readouterr().out == "ERR_NGROK_123\n"
