"""Windows lab only. Time local overhead with synthetic PCM and zero network I/O."""
import math
import statistics
import sys
import time
from array import array
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import day88_saaras_trial as trial


class Simulated(trial.Saaras):
    def transcribe(self, *args, **kwargs):
        import httpx
        from unittest.mock import patch

        def respond(client, url, **options):
            assert url == trial.ENDPOINT and not client.follow_redirects
            assert options["files"]["file"][1].startswith(b"RIFF")
            return httpx.Response(200, json={"transcript": self.lines.pop(0)})

        with patch.object(httpx.Client, "post", respond):
            return super().transcribe(*args, **kwargs)


def measure(prepared):
    engine = Simulated("synthetic")
    engine.lines = ["Python fee-ju.", "Java-కి ఎంత అండి?", "నాకు కోడింగ్ కొత్త అండి", "వద్దు"]
    service = trial.lab.Recognizer(True, engine)
    pcm = array("h", (int(3000 * math.sin(i * 0.1)) for i in range(16000))).tobytes()
    times = []
    try:
        start = time.perf_counter()
        if prepared:
            assert service.prepare() == {"ready": True}
        times.append((time.perf_counter() - start) * 1000)
        previous = "unknown"
        for turn, route in enumerate(("python_fee", "fee_unavailable", "beginner", "stop"), 1):
            start = time.perf_counter()
            result = service((pcm, "te", previous, turn))
            times.append((time.perf_counter() - start) * 1000)
            if result.get("route") != route:
                raise RuntimeError(result.get("failure", "Unexpected route"))
            previous = result["topic"]
    finally:
        service.close()
    return times


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    for prepared in (False, True):
        rows = [measure(prepared) for _ in range(5)]
        print("Prepared", prepared, "median ms for preparation and turns 1–4",
              [round(statistics.median(column), 1) for column in zip(*rows)], flush=True)
