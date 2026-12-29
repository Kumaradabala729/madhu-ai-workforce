"""Route 100 fictional Telugu and mixed-language transcripts locally. No ASR."""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import day88_live as lab


def cases():
    for course, english, expected in [("పైథాన్", "Python", "python_fee"),
                                      ("జావా", "Java", "fee_unavailable")]:
        for prefix in (course, english):
            for suffix in ("ఫీజు ఎంత?", "కోర్సు ఫీజెంతండి?", "ఫీ చెప్పండి", "కోర్స్ ఫీస్ ఎంత అండి",
                           "course fee", "fee-ju", "ఫీజు ఎంత అవుతుంది?", "ఫీజులు ఎంత చెప్పండి",
                           "కి ఫీజు ఎంత?", "కోర్సుకి ఫీజు ఎంతండీ?"):
                yield prefix + " " + suffix, "unknown", expected
        for name in (course, english):
            for suffix in ("", " అండి", " course", " కోర్స్", " కోర్సు అండీ"):
                yield name + suffix, lab.PENDING_FEE, expected
    for phrase in ("మరి జావా?", "Java-కి ఎంత అండి?", "next Java", "what about Java?",
                   "నెక్స్ట్ జావా", "తర్వాత Java", "జావాకి ఎంత?", "Java అయితే",
                   "జావా సంగతి", "మరిజావా"):
        yield phrase, "Python", "fee_unavailable"
    for phrase in ("వద్దు", "ఆపు", "ఆపండి", "stop", "no thanks", "no"):
        yield phrase, "Python", "stop"
    for phrase in ("అవును", "సరే", "అలాగే", "okay", "ok", "hmm"):
        yield phrase, "unknown", "ack"
    for phrase in ("నాకు కోడింగ్ కొత్త", "నాకు coding కొత్త అండి", "నాకు కోడింగ్ కొత్త అండి"):
        yield phrase, "unknown", "beginner"
    for phrase in ("వింటున్నారా?", "ఒక విషయం చెప్పనా?", "మీతో ఒక్క నిమిషం మాట్లాడొచ్చా?"):
        yield phrase, "unknown", "listen"
    for phrase in ("ఒకేసారి కట్టడం కష్టం", "ఒకేసారి అంత కట్టడం కష్టం అండి",
                   "వాయిదాలలో కట్టొచ్చా?", "వాయిదాల్లో కట్టొచ్చా అండి?"):
        yield phrase, "Python", "installments"
    for phrase in ("ఫీజు ఎంత?", "ఏ కోర్సు?", "పైథమ్ కోర్సు ఫిజు ఎంత", "జావో",
                   "మరి రూబీ", "Python or Java fee", "JavaScript fee", "పైథాన్ లేదా జావా ఫీజు ఎంత?"):
        yield phrase, "unknown", "clarify"


class Transcript:
    def transcribe(self, request, **kwargs):
        return SimpleNamespace(text=self.text)


class Replay:
    def __init__(self):
        self.engine = Transcript()
        self.rows = list(cases())
        self.results = []
        assert len({text for text, _, _ in self.rows}) == len(self.rows) == 100

    def recv(self):
        index = len(self.results)
        if index == len(self.rows):
            return None
        self.engine.text, previous, _ = self.rows[index]
        return b"\x00\x01" * 16000, "te", previous, index + 1

    def send(self, result):
        if "failure" in result:
            raise RuntimeError(result["failure"])
        self.results.append(result["route"])


class PaymentReplay(Replay):
    """Exercise both a direct course change and recovery from an unclear name."""
    def __init__(self):
        self.engine = Transcript()
        self.results = []
        self.previous = "unknown"
        self.rows = [
            ("పైథాన్ ఫీజు ఎంత?", "python_fee", "kavitha-fee"),
            ("మరి జావా ఫీజు ఎంత?", "fee_unavailable", "kavitha-repair"),
            ("ఒకేసారి అంత కట్టడం కష్టం అండి", "payment_concern", "kavitha-empathy"),
            ("వద్దు", "stop", None),
            ("Python fee", "python_fee", "kavitha-fee"),
            ("జావో", "clarify", None),
            ("Java course fee", "fee_unavailable", "kavitha-repair"),
            ("ఒక్కేసారి అంత కట్టడం కష్టమండి", "payment_concern", "kavitha-empathy"),
            ("వద్దు", "stop", None),
        ]

    def recv(self):
        item = super().recv()
        if item:
            return item[0], "te", self.previous, item[3]

    def send(self, result):
        _, expected, clip = self.rows[len(self.results)]
        super().send(result)
        if result["route"] != expected or (expected != "clarify" and result["clip"] != clip):
            raise RuntimeError((len(self.results), expected, result["route"], result["clip"]))
        if expected in ("payment_concern", "stop") and result["topic"] != "unknown":
            raise RuntimeError("Stale fee context")
        self.previous = (lab.JAVA_FEE_UNAVAILABLE if result["clip"] == "kavitha-repair"
                         else result["topic"])


if __name__ == "__main__":
    replay = Replay()
    lab.recognize_turns(replay, True, replay.engine)
    correct = Counter()
    for (text, _, expected), actual in zip(replay.rows, replay.results, strict=True):
        if expected == actual:
            correct[actual] += 1
        else:
            print("Miss", text, expected, actual)
    print(sum(correct.values()), "of 100 text routes", dict(correct))
    if sum(correct.values()) != 100:
        raise SystemExit(1)
    payment = PaymentReplay()
    lab.recognize_turns(payment, True, payment.engine)
    assert len(payment.results) == len(payment.rows)
    print("Payment sequences", payment.results)
