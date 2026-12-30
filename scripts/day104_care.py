"""Per-call development policy. No contact database, dialing or external side effects."""
from dataclasses import dataclass
from day88_live import JAVA_FEE_UNAVAILABLE, PENDING_FEE

ALLOWED = {
    "identity": ("kavitha-welcome",), "listen": ("kavitha-listen",),
    "python_fee": ("kavitha-fee", "kavitha-correction"),
    "fee_unavailable": ("kavitha-repair",), "beginner": ("kavitha-mixed",),
    "installments": ("kavitha-empathy",), "payment_concern": ("kavitha-empathy",),
    "playful": ("kavitha-joke",),
}


@dataclass(slots=True)
class Care:
    topic: str = "unknown"
    handoff: str = "none"
    opted_out: bool = False
    stopped: bool = False
    clarifications: int = 0

    def choose(self, result):
        if self.stopped:
            raise RuntimeError("Call ended")
        if result.get("failure") == "no_speech":
            result = {"route": "clarify"}
        if "failure" in result:
            raise RuntimeError("Recognition unavailable")
        route = result["route"]
        if route == "stop":
            self.opted_out = result.get("refuses_contact") is True
            self.stopped = True
            self.topic = "unknown"
            if self.handoff == "requested":
                self.handoff = "cancelled"
            return None
        if route in ("human_escalation", "complaint"):
            self.topic = "unknown"
            self.handoff = "requested"
            return None
        if route == "ack":
            return "kavitha-listen"
        if route in ("clarify", "python", "demo_question") or (
                route == "fee_unavailable" and result.get("topic") != "Java"):
            self.clarifications += 1
            self.topic = PENDING_FEE if result.get("metrics", {}).get(
                "clarification") == "course_unresolved" else "unknown"
            return "kavitha-listen"
        name = result.get("clip")
        if name not in ALLOWED.get(route, ()):
            raise ValueError("Unapproved voice")
        if route in ("python_fee", "installments") and result.get("topic") != "Python":
            raise ValueError("Unconfirmed course")
        self.topic = JAVA_FEE_UNAVAILABLE if route == "fee_unavailable" else result.get("topic", "unknown")
        return name

    def finish_handoff(self, *, simulated=False, consent=False, available=False):
        """Simulation only. No destination or caller data leaves this call."""
        if self.stopped or self.handoff != "requested":
            raise RuntimeError("No outstanding request")
        if not simulated:
            self.handoff = "unavailable"
        elif consent is not True:
            self.handoff = "declined"
        elif available is not True:
            self.handoff = "unavailable"
        else:
            self.handoff = "simulated"
        self.stopped = True
        return self.handoff
