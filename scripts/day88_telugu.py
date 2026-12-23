"""Local evaluation scripts only. Never transform a persisted customer turn."""
import re

WORDS = {
    "ai": "ఏఐ",
    "python": "పైథాన్",
    "java": "జావా",
    "data": "డేటా",
    "analytics": "అనలిటిక్స్",
    "weekend": "వీకెండ్",
    "batch": "బ్యాచ్",
    "demo": "డెమో",
    "class": "క్లాస్",
    "call": "కాల్",
    "refund": "రిఫండ్",
    "team": "టీమ్",
}

# Speed is a listening hypothesis for each script. No production settings change.
CASES = (
    ("Opening", "ఎవరు మాట్లాడుతున్నారు?", "నమస్కారమండి. నేను మధు, మీ AI అసిస్టెంట్. ఏం తెలుసుకోవాలండి?", 1.05),
    ("Correction", "పైథాన్ కాదు, జావా.", "సరేనండి, Python కాదు, Java. Weekend batch గురించి అడుగుతున్నారా?", 1.04),
    ("Course enquiry", "డేటా అనలిటిక్స్ ఎలా ఉంటుంది?", "Data Analytics గురించి చెప్తానండి. ముందుగా demo class చూడాలనుకుంటున్నారా?", 1.06),
    ("Missed callback", "మళ్ళీ నేనే ఫోన్ చేయాలా?", "మీరు మళ్ళీ ఫోన్ చేయాల్సి వచ్చినందుకు సారీ అండి. దేని గురించి call రావాలి?", 0.95),
    ("Refund", "నా డబ్బులు ఇంకా రాలేదు.", "ఇబ్బందిగా ఉందని అర్థమవుతోందండి. Refund కోసం ఎప్పుడు అడిగారు?", 0.94),
    ("Tea break", "నువ్వు కూడా టీ తాగుతావా?", "నాకు టీ అక్కర్లేదండి. మీరొక సిప్ తీసుకునేలోపు నేను రెడీ!", 1.08),
)


def spoken_telugu(text: str) -> str:
    """Expand complete approved English words, rejecting unreviewed mixed tokens."""
    if type(text) is not str or not text.strip() or len(text) > 240:
        raise ValueError("Invalid preview text")
    if not re.fullmatch(r"[A-Za-z\u0c00-\u0c63 .,!?]+", text):
        raise ValueError("Unreviewed preview character")
    if re.search(r"[A-Za-z][\u0c00-\u0c63]|[\u0c00-\u0c63][A-Za-z]", text):
        raise ValueError("Mixed-script token needs review")

    def expand(match):
        word = WORDS.get(match.group().lower())
        if not word:
            raise ValueError("Unreviewed English word")
        return word

    spoken = re.sub("[A-Za-z]+", expand, text)
    if len(spoken) > 240 or not any(c.isalpha() for c in spoken):
        raise ValueError("Invalid spoken length or content")
    return spoken
