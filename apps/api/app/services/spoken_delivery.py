"""Bounded delivery guidance for the opt-in conversational prompt.

Never emit customer text, edit a verified response, or authorize an action.
Language cues describe the current turn only. They cannot update a language preference.
"""
from dataclasses import dataclass
import re
from typing import Sequence

from app.schemas.llm import LLMMessage

_TELUGU = re.compile("[అ-హఱ-ౣ]")
_LATIN = re.compile("[a-zA-Z]")
_DIGITS = re.compile(r"\d|₹|%")
_SWITCH = {
    "te": frozenset({"can we speak in telugu", "please speak telugu", "speak in telugu",
                     "తెలుగులో మాట్లాడతారా", "తెలుగులో చెప్పండి", "telugulo cheppandi"}),
    "en": frozenset({"can we speak in english", "please speak english", "ఇంగ్లీషులో చెప్పండి",
                     "ఇంగ్లీష్ లో చెప్పండి", "english lo cheppandi"}),
}
_REPAIR = ("i meant", "didn't ask", "not what i asked", "say that again", "couldn't hear",
           "కాదు", "కాదండి", "వినిపించలేదు", "అర్థం కాలేదు", "ఇంకోసారి", "మళ్ళీ")
_CONCERN = ("worried", "too expensive", "can't afford", "upset", "టెన్షన్", "ఇబ్బంది",
            "కట్టడం కష్ట", "చెల్లించడం కష్ట", "ఆందోళన", "కట్టలేను", "కోపంగా",
            "భయంగా", "బడ్జెట్", "ఖరీదు")
_ASK_TO_SPEAK = frozenset({
    "మీతో మాట్లాడొచ్చా", "మీతో ఒక్క నిమిషం మాట్లాడొచ్చా", "ఒక్క నిమిషం మాట్లాడొచ్చా",
    "ఒక విషయం చెప్పనా", "వింటున్నారా", "వినిపిస్తుందా", "can i say something",
    "can i ask you something", "are you listening", "can you hear me",
})
_DELIVERY = {
    "listen": "Give one brief, warm invitation to continue, then yield the turn. "
              "No follow-up question, repeated introduction, claim about audio quality or sales pitch. "
              "Do not treat a request to speak as consent to an action.",
    "repair": "Briefly own the misunderstanding. Clarify just the missing detail. Never infer a correction.",
    "concern": "Acknowledge the concern gently, then offer one verified option without pressure.",
    "choice": "Give the relevant difference first. Ask for one preference, then yield the turn.",
    "direct": "Answer directly. Stop when the question is answered.",
    "handoff": "State the actual assistance available. Never imply that a transfer occurred.",
    "close": "Close politely and stop. No new question, sales pitch or callback promise.",
}
_LANGUAGE = {
    "te": "Use everyday respectful Telugu without caricaturing a region.",
    "mix": "Use Telugu sentence structure with familiar English terms. Keep a term and its Telugu suffix together.",
    "en": "Use clear conversational Indian English. Keep technical terms intact.",
    "other": "Follow the supported language of this turn.",
}


def _normalize(text: str) -> str:
    return " ".join(text.casefold().split()).rstrip("?.!।").strip()


@dataclass(frozen=True)
class Delivery:
    language: str
    strategy: str
    acknowledge_switch: bool
    avoid_repeat: bool
    precise: bool

    def guidance(self) -> str:
        lines = [_LANGUAGE[self.language], _DELIVERY[self.strategy],
                 "Use a short thought per breath and at most one question. "
                 "Use ordinary punctuation, no SSML or stage directions. "
                 "Keep verified facts, qualifiers, names, figures and commitments unchanged."]
        if self.acknowledge_switch:
            lines.append("Confirm the requested language briefly. Continue the same topic without restarting the introduction.")
        if self.avoid_repeat and self.strategy != "listen":
            lines.append("Skip repeated acknowledgments. Rephrase the explanation without changing its meaning.")
        if self.precise:
            lines.append("Keep each amount with its currency and each date with its qualifier. "
                         "Do not treat a number in the question as evidence.")
        return " ".join(lines)


def plan_delivery(message: str, history: Sequence[LLMMessage], intent: str = "",
                  attribute: str = "") -> Delivery:
    text = _normalize(message)
    switch = next((lang for lang, phrases in _SWITCH.items() if text in phrases), None)
    if switch:
        language = switch
    elif _TELUGU.search(text):
        language = "mix" if _LATIN.search(text) else "te"
    elif re.search(r"\b(?:entha|eppudu|cheppandi|telugulo|enni|padutundi)\b", text):
        language = "mix"
    elif _LATIN.search(text) and all(c.isascii() or c in "₹’–“”" for c in text):
        language = "en"
    else:
        language = "other"
    last = next((_normalize(m.content) for m in reversed(history) if m.role == "user"), "")
    repeated = bool(text and last == text)
    if text in {"no thanks", "stop", "not interested", "వద్దు", "ఇగ వద్దు", "ఆపండి", "దయచేసి ఆపండి",
                "వద్దండి", "ఇక చాలు", "ఇప్పుడు మాట్లాడలేను", "మళ్లీ కాల్ చేయకండి", "ఇంక కాల్ చేయొద్దు"}:
        strategy = "close"
    elif intent == "human_escalation":
        strategy = "handoff"
    elif intent == "complaint" or any(cue in text for cue in _CONCERN):
        strategy = "concern"
    elif (text in _ASK_TO_SPEAK and attribute in {"", "unknown"}
          and intent in {"", "unknown", "greeting"}):
        strategy = "listen"
    elif repeated or any(cue in text for cue in _REPAIR):
        strategy = "repair"
    elif intent in {"course_enquiry", "demo_request", "appointment_request"}:
        strategy = "choice"
    else:
        strategy = "direct"
    precise = attribute in {"fee", "schedule", "duration"} or intent in {
        "fee_enquiry", "discount_enquiry"} or bool(_DIGITS.search(text))
    return Delivery(language, strategy, bool(switch and not repeated), repeated, precise)
