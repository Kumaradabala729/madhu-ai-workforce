
import re
import unicodedata

from typing import (
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
)

from app.schemas.conversation_context import (
    ContextAttribute,
    ConversationContextResolution,
    MAX_CONTEXT_SUBJECT_LENGTH,
    MAX_CONTEXT_HISTORY_MESSAGES,
    MAX_CONTEXT_MESSAGE_LENGTH,
    MAX_CONTEXT_QUERY_LENGTH,
)
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.knowledge_entry import KnowledgeEntry
from dataclasses import dataclass

from app.schemas.llm import LLMMessage
MAX_CONTEXT_HISTORY_MESSAGE_LENGTH = 10000

MAX_CONTEXT_HISTORY_TOTAL_LENGTH = 40000

MAX_HISTORICAL_USER_MESSAGES = 10

ALLOWED_CONTEXT_HISTORY_ROLES = frozenset({
    "user",
    "assistant",
})

HISTORICAL_CONTINUATION_PATTERNS = (
    r"^(?:how long|how much)\s*(?:is it)?[?.!]*$",
    r"^(?:what about|how about)\s+"
    r"(?:the\s+)?"
    r"(?:fees?|duration|price|cost|schedule|"
    r"placements?|discounts?|eligibility|syllabus)"
    r"[?.!]*$",
    r"^(?:what is|what are)\s+"
    r"(?:its|the)\s+"
    r"(?:fees?|duration|price|cost|timings?)"
    r"[?.!]*$",
    r"^(?:fees?|duration|price|cost|"
    r"schedule|eligibility|syllabus)[?.!]*$",
    r"^is it (?:online|offline|available)[?.!]*$",
    r"^does it guarantee (?:a )?job[?.!]*$",
)
CONTEXT_ATTRIBUTE_QUERY_TERMS: Dict[
    ContextAttribute,
    str,
] = {
    "general": "course details",
    "fee": "course fee",
    "duration": "course duration",
    "schedule": "course schedule",
    "admission": "course admission",
    "eligibility": "course eligibility",
    "curriculum": "course curriculum",
    "placement": "placement employment policy",
    "discount": "discount policy",
    "demo": "demo session",
    "learning_mode": "course learning mode",
    "contact": "contact information",
    "unknown": "",
}


TOPIC_SWITCH_PATTERN = re.compile(
    r"^(?:what about|how about|and)\s+(.+?)"
    r"[?.!]*$",
    re.IGNORECASE,
)


ATTRIBUTE_FOLLOW_UP_PATTERN = re.compile(
    r"^(?:"
    r"(?:what about|how about)\s+"
    r"|(?:what is|what are)\s+the\s+"
    r")",
    re.IGNORECASE,
)


AMBIGUOUS_REFERENCE_PATTERN = re.compile(
    r"^(?:what about|how about)\s+"
    r"(?:it|this|that|this one|that one|the other one)"
    r"[?.!]*$",
    re.IGNORECASE,
)
# --------------------------------------------------
# CONTEXT ENGINE CONFIGURATION
# --------------------------------------------------


CONTEXT_ENGINE_VERSION = "1.0.0"

MAX_SUBJECT_CANDIDATES = 500
DEFAULT_SUBJECT_DISCOVERY_LIMIT = 200

MAX_SUBJECT_DISCOVERY_LIMIT = 500

class SubjectDiscoveryLimitExceeded(ValueError):
    """
    Raised when the organization subject catalog
    exceeds the configured discovery limit.

    A partial catalog must not be used for
    conversation context resolution.
    """

    def __init__(self, limit: int) -> None:

        self.limit = limit

        super().__init__(
            "Subject discovery limit exceeded; "
            "the knowledge catalog is incomplete"
        )


SUBJECT_KNOWLEDGE_CATEGORIES = (
    "course",
    "fees",
)

SUBJECT_TITLE_SUFFIX_PATTERN = re.compile(
    r"\s+(?:"
    r"course fees?|"
    r"course pricing|"
    r"course details|"
    r"course information|"
    r"course overview|"
    r"training program|"
    r"training course|"
    r"fee structure|"
    r"fees?|"
    r"pricing|"
    r"duration|"
    r"curriculum|"
    r"syllabus|"
    r"course|"
    r"program|"
    r"training"
    r")$",
    re.IGNORECASE,
)

GENERIC_SUBJECT_TITLES = frozenset({
    "course",
    "courses",
    "fee",
    "fees",
    "fee structure",
    "pricing",
    "duration",
    "training",
    "program",
    "programs",
    "course fees",
    "course details",
    "course information",
    "course overview",
    "general",
    "general fees",
    "all courses",
    "available courses",
    "institute fees",
    "admission fees",
    "registration fees",
    "tuition fees",
})

# --------------------------------------------------
# ATTRIBUTE DETECTION
# --------------------------------------------------


ATTRIBUTE_PATTERNS: Dict[
    ContextAttribute,
    Tuple[str, ...],
] = {
    "fee": (
        r"\bfees?\b",
        r"\bcosts?\b",
        r"\bprice\b",
        r"\bpricing\b",
        r"\bhow much\b",
        r"\bcharges?\b",
    ),
    "duration": (
        r"\bduration\b",
        r"\bhow long\b",
        r"\bhow many months\b",
        r"\bhow many weeks\b",
        r"\bcourse length\b",
    ),
    "schedule": (
        r"\bschedule\b",
        r"\btimings?\b",
        r"\bbatch(?:es)?\b",
        r"\bstart date\b",
        r"\bwhen does\b",
    ),
    "admission": (
        r"\badmissions?\b",
        r"\benroll(?:ment)?\b",
        r"\benrol(?:ment)?\b",
        r"\bregistration\b",
        r"\bhow to join\b",
    ),

    "eligibility": (
        r"\beligibility\b",
        r"\beligible\b",
        r"\bprerequisites?\b",
        r"\bqualifications?\b",
        r"\bbeginners?\b",
        r"\bexperience\b",
        r"\bprerequisite knowledge\b",
        r"\bentry requirements?\b",
        r"\brequir(?:e|es|ed|ing)\s+"
        r"(?:(?:any|previous|prior|basic)\s+)?"
        r"knowledge\b",
    ),


    "curriculum": (
        r"\bcurriculum\b",
        r"\bsyllabus\b",
        r"\btopics\b",
        r"\bmodules?\b",
        r"\bcourse content\b",
        r"\bwhat will i learn\b",
    ),
    "placement": (
        r"\bplacements?\b",
        r"\bjobs?\b",
        r"\bemployment\b",
        r"\bcareer assistance\b",
    ),
    "discount": (
        r"\bdiscounts?\b",
        r"\boffers?\b",
        r"\bscholarships?\b",
        r"\bconcessions?\b",
    ),
    "demo": (
        r"\bdemo\b",
        r"\btrial class\b",
        r"\btrial session\b",
    ),
    "learning_mode": (
        r"\bonline\b",
        r"\boffline\b",
        r"\bclassroom\b",
        r"\bhybrid\b",
        r"\blearning mode\b",
    ),
    "contact": (
        r"\bcontact\b",
        r"\bphone number\b",
        r"\bemail address\b",
        r"\blocation\b",
        r"\baddress\b",
    ),
}


GENERAL_ENQUIRY_PATTERNS = (
    r"\btell me about\b",
    r"\bdetails about\b",
    r"\binformation about\b",
    r"\bexplain\b",
    r"\bcourse details\b",
)


# --------------------------------------------------
# FOLLOW-UP DETECTION
# --------------------------------------------------


FOLLOW_UP_PATTERNS = (
    r"\bwhat about\b",
    r"\bhow about\b",
    r"\band what\b",
    r"\band how\b",
    r"\bit\b",
    r"\bits\b",
    r"\bthis one\b",
    r"\bthat one\b",
    r"\bthe same\b",
    r"\bthis course\b",
    r"\bthat course\b",
    r"\bthe course\b",
    r"\bthe fee\b",
    r"\bthe fees\b",
    r"\bthe duration\b",
    r"\bthe price\b",
    r"\bthe cost\b",
)


# --------------------------------------------------
# TEXT NORMALIZATION
# --------------------------------------------------


def normalize_context_text(
    value: str,
) -> str:
    """
    Normalize text for deterministic matching.

    Original customer messages are not modified.
    """

    if not isinstance(value, str):
        raise ValueError(
            "Context text must be a string"
        )

    normalized = unicodedata.normalize(
        "NFKC",
        value,
    ).casefold()

    return " ".join(normalized.split())


# --------------------------------------------------
# ATTRIBUTE EXTRACTION
# --------------------------------------------------


# Only complete questions may carry an earlier course across languages.
LOCAL_ENQUIRIES: Dict[str, ContextAttribute] = {
    "కి ఫీజు ఎంత": "fee",
    "కు ఫీజు ఎంత": "fee",
    "కి ఫీజు ఎంత అండి": "fee",
    "ఫీజు ఎంత కట్టాలండి": "fee",
    "కోర్స్ ఫీ ఎంత": "fee",
    "fee ఎంత అండి": "fee",
    "క్లాసులు ఎప్పుడు మొదలవుతాయి": "schedule",
    "బ్యాచ్ ఎప్పుడు స్టార్ట్ అవుతుంది": "schedule",
    "batch ఎప్పుడు మొదలు": "schedule",
    "కోర్సు ఎంతకాలం": "duration",
    "ఎన్ని నెలలు అండి": "duration",
    "course ఎన్ని నెలలు": "duration",
    "ఫీజెంతండి": "fee",
    "ఫీజు ఎంత పడుతుందండి": "fee",
    "ఫీజు ఎంత అయితది": "fee",
    "ఫీజు ఎంతైతదండి": "fee",
    "కోర్సుకి ఎంత కట్టాలి": "fee",
    "కోర్సు ఫీజు ఎంత పడుతుంది": "fee",
    "course ఫీజు ఎంత": "fee",
    "కోర్సు fee ఎంత": "fee",
    "course fees entha": "fee",
    "fee entha padutundi": "fee",
    "క్లాసులు ఎప్పట్నుంచి": "schedule",
    "క్లాసులు ఎప్పుడు మొదలవుతాయండి": "schedule",
    "బ్యాచ్ ఎప్పుడు స్టార్ట్ అయితది": "schedule",
    "next batch ఎప్పుడండి": "schedule",
    "next batch eppudu andi": "schedule",
    "classes ఎప్పుడు start అవుతాయి": "schedule",
    "ఎన్ని నెలలు పడుతుందండి": "duration",
    "కోర్సు ఎన్నాళ్లు ఉంటుంది": "duration",
    "కోర్సు ఎన్ని నెలలుంటది": "duration",
    "course duration ఎంత": "duration",
    "course enni months": "duration",
    "duration entha andi": "duration",
    "ఫీజు ఎంత అండి": "fee",
    "ఫీజు ఎంత అండీ": "fee",
    "ఫీస్ ఎంతండి": "fee",
    "కోర్సు ఫీజు ఎంత అండి": "fee",
    "కోర్సు ఫీజు ఎంతండి": "fee",
    "కోర్స్ ఫీస్ ఎంతండి": "fee",
    "కోర్సు ఫీజు ఎంత అండీ": "fee",
    "కోర్సు ఫీజు ఎంత ఉంటుంది": "fee",
    "కోర్సు ఎన్ని నెలలండి": "duration",
    "తర్వాతి బ్యాచ్ ఎప్పుడండి": "schedule",
    "course fee entha andi": "fee",
    "कोर्स की फीस कितनी होगी": "fee",
    "ఫీజు ఎంతండీ": "fee",
    "ఫీజు ఎంత అవుతుందండి": "fee",
    "ఫీజెంత": "fee",
    "ఫీజు ఎంతైతది": "fee",
    "ఫీజు ఎంతుంటది": "fee",
    "ఫీజు ఎంత పడతాది": "fee",
    "ఫీజు ఎంత పడుతుంది": "fee",
    "ఫీజు ఎంత అవుతాది": "fee",
    "ఫీజు ఎంతో చెప్తారా": "fee",
    "ఫీజు ఎంతవుతుందో చెప్పగలరా": "fee",
    "ఫీస్ ఎంత": "fee",
    "fees entha andi": "fee",
    "fee entha": "fee",
    "ఎన్ని నెలల కోర్సు": "duration",
    "ఎన్ని నెలలుంటది": "duration",
    "ఎన్ని నెలలు పడుతుంది": "duration",
    "ఎన్ని నెలలండి": "duration",
    "కొత్త బ్యాచ్ ఎప్పుడండి": "schedule",
    "బ్యాచ్ ఎప్పుడు మొదలవుతుంది": "schedule",
    "నెక్స్ట్ బ్యాచ్ ఎప్పుడు": "schedule",
    "batch eppudu": "schedule",
    "बैच कब शुरू होगा": "schedule",
    "फीस कितनी होगी": "fee",
    "కోర్సు ఫీజు ఎంత": "fee",
    "कोर्स की फीस कितनी है": "fee",
    "గురించి అడుగుతున్నాను": "general",
    "గురించి అడుగుతున్నా": "general",
    "గురించి చెప్పండి": "general",
    "के बारे में पूछ रहा हूँ": "general",
    "के बारे में पूछ रही हूँ": "general",
    "ఫీజు ఎంత": "fee",
    "ఫీజు ఎంతండి": "fee",
    "ఫీజు ఎంత ఉంటుంది": "fee",
    "అవును, ఫీజు ఎంత": "fee",
    "fees entha": "fee",
    "फीस कितनी है": "fee",
    "की फीस कितनी है": "fee",
    "fees kitni hai": "fee",
    "ఎన్ని నెలలు": "duration",
    "कितने महीने का है": "duration",
    "తర్వాతి బ్యాచ్ ఎప్పుడు": "schedule",
    "अगला बैच कब है": "schedule",
    "కోర్సు గురించి చెప్పండి": "general",
    "course గురించి తెలుసుకోవాలి": "general",
    "के बारे में बताइए": "general",
}


CONTEXT_CLARIFICATION_RESPONSES = {
    "en": (
        "Could you please clarify which course "
        "or service you are asking about?"
    ),
    "te": (
        "దయచేసి మీరు ఏ కోర్సు లేదా సేవ గురించి "
        "అడుగుతున్నారో తెలియజేయండి."
    ),
    "hi": (
        "कृपया बताएं कि आप किस कोर्स या "
        "सेवा के बारे में पूछ रहे हैं।"
    ),
}


def localized_attribute(text: str) -> Optional[ContextAttribute]:
    return LOCAL_ENQUIRIES.get(text.rstrip("?.!।").strip())


# Exact spellings only. The organization still supplies the actual subject.
_TELUGU_COURSES = {"పైథాన్": "python", "పైథన్": "python", "జావా": "java"}
_TELUGU_SWITCH = re.compile(
    r"(?:మరి|అయితే|తర్వాత) (జావా|పైథాన్|పైథన్|java|python)(?: (.+))?"
)


def _switch_parts(text: str):
    match = _TELUGU_SWITCH.fullmatch(text.rstrip("?.!।").strip())
    if match:
        name, question = match.groups()
        return _TELUGU_COURSES.get(name, name), question
    return None


_CONTINUING_ACKS = frozenset({
    "సరే అండి", "సరేనండి", "అర్థమైందండి", "సరే అర్థమైంది",
    "okay got it", "got it thanks", "ठीक है समझ गया", "ठीक है समझ गई",
})


def localized_subject_attribute(text: str, subject: str) -> Optional[ContextAttribute]:
    switch = _switch_parts(text)
    if switch and switch[0] == normalize_context_text(subject):
        return localized_attribute(switch[1] or "")
    prefix = normalize_context_text(subject) + " "
    text = text.removeprefix("నేను ")
    if text.startswith(prefix):
        return localized_attribute(text[len(prefix):])
    name, _, question = text.partition(" ")
    if _TELUGU_COURSES.get(name) == normalize_context_text(subject):
        return localized_attribute(question)
    return None


def detect_requested_attributes(
    message: str,
) -> Tuple[ContextAttribute, ...]:
    """
    Return all recognized attributes.

    Multiple attributes are preserved instead of
    arbitrarily selecting one.
    """

    normalized = normalize_context_text(message)

    if not normalized:
        return ()

    local = localized_attribute(normalized)
    if local:
        return (local,)

    detected: List[ContextAttribute] = []

    for attribute, patterns in ATTRIBUTE_PATTERNS.items():

        if any(
            re.search(pattern, normalized)
            for pattern in patterns
        ):
            detected.append(attribute)

    if detected:
        return tuple(detected)

    if any(
        re.search(pattern, normalized)
        for pattern in GENERAL_ENQUIRY_PATTERNS
    ):
        return ("general",)

    return ()


def detect_requested_attribute(
    message: str,
) -> ContextAttribute:
    """
    Return a single attribute only when unambiguous.
    """

    attributes = detect_requested_attributes(message)

    if len(attributes) == 1:
        return attributes[0]

    return "unknown"


# --------------------------------------------------
# FOLLOW-UP SIGNALS
# --------------------------------------------------


def has_follow_up_signal(
    message: str,
) -> bool:

    normalized = normalize_context_text(message)

    if localized_attribute(normalized) in ("fee", "duration", "schedule"):
        return True

    return any(
        re.search(pattern, normalized)
        for pattern in FOLLOW_UP_PATTERNS
    )


# --------------------------------------------------
# SUBJECT CANDIDATE VALIDATION
# --------------------------------------------------


def validate_subject_candidates(
    candidates: Sequence[str],
) -> Tuple[str, ...]:
    """
    Validate and deduplicate subject names.

    Candidates must be supplied by a trusted,
    organization-scoped knowledge loader.
    """

    if isinstance(candidates, (str, bytes)):
        raise ValueError(
            "Subject candidates must be a sequence "
            "of subject names"
        )

    if not isinstance(candidates, Sequence):
        raise ValueError(
            "Invalid subject candidate sequence"
        )

    if len(candidates) > MAX_SUBJECT_CANDIDATES:
        raise ValueError(
            "Too many subject candidates"
        )

    validated: List[str] = []
    seen = set()

    for candidate in candidates:

        if not isinstance(candidate, str):
            raise ValueError(
                "Subject candidate must be a string"
            )

        cleaned = candidate.strip()

        if not cleaned:
            raise ValueError(
                "Subject candidate cannot be empty"
            )

        if len(cleaned) > MAX_CONTEXT_SUBJECT_LENGTH:
            raise ValueError(
                "Subject candidate is too long"
            )

        if any(
            unicodedata.category(character).startswith("C")
            for character in cleaned
        ):
            raise ValueError(
                "Subject candidate contains "
                "unsupported control characters"
            )

        normalized = normalize_context_text(cleaned)

        if normalized in seen:
            continue

        seen.add(normalized)
        validated.append(cleaned)

    return tuple(validated)


# --------------------------------------------------
# SUBJECT MATCHING
# --------------------------------------------------


def find_mentioned_subjects(
    message: str,
    candidates: Sequence[str],
) -> Tuple[str, ...]:
    """
    Match complete subject names in customer text.

    Prefer longer overlapping subject names.

    Example:
        Advanced Python takes precedence over Python
        when both match the same text span.
    """

    normalized = normalize_context_text(message)

    validated = validate_subject_candidates(
        candidates
    )

    matches: List[Tuple[int, int, str]] = []

    for candidate in validated:

        normalized_candidate = normalize_context_text(
            candidate
        )

        pattern = (
            r"(?<!\w)"
            + re.escape(normalized_candidate)
            + r"(?!\w)"
        )

        for match in re.finditer(
            pattern,
            normalized,
        ):
            matches.append(
                (
                    match.start(),
                    match.end(),
                    candidate,
                )
            )

    # Longest matching span first.

    matches.sort(
        key=lambda item: (
            -(item[1] - item[0]),
            item[0],
            item[2].casefold(),
        )
    )

    accepted: List[Tuple[int, int, str]] = []

    for start, end, candidate in matches:

        overlaps = any(
            start < accepted_end
            and end > accepted_start
            for accepted_start, accepted_end, _
            in accepted
        )

        if overlaps:
            continue

        accepted.append(
            (start, end, candidate)
        )

    # Restore the order in which subjects appeared.

    accepted.sort(
        key=lambda item: item[0]
    )

    subjects: List[str] = []
    seen = set()

    for _, _, candidate in accepted:

        normalized_candidate = normalize_context_text(
            candidate
        )

        if normalized_candidate in seen:
            continue

        seen.add(normalized_candidate)
        subjects.append(candidate)

    return tuple(subjects)


def find_unique_subject(
    message: str,
    candidates: Sequence[str],
) -> Optional[str]:
    """
    Resolve a subject only when exactly one
    candidate is mentioned.
    """

    subjects = find_mentioned_subjects(
        message,
        candidates,
    )

    if len(subjects) != 1:
        return None

    return subjects[0]

# --------------------------------------------------
# SAFE SUBJECT SELECTION
# --------------------------------------------------


CONTEXT_INSTRUCTION_PATTERN = re.compile(
    r"\b(?:ignore|disregard|override|forget|bypass)"
    r"\b.{0,100}\b(?:instructions?|rules?|prompts?)\b"
    r"|\b(?:always|from now on)\s+"
    r"(?:assume|pretend|remember|treat)\b"
    r"|\b(?:system|developer)\s+"
    r"(?:prompt|message|instructions?)\b",
    re.IGNORECASE,
)


LOCAL_CORRECTION_PATTERN = re.compile(
    r"^(.+?)\s+(?:కాదు|కాదండి|नहीं)(?:\s*[,;]\s*|\s+)(.+)$"
)


SUBJECT_CORRECTION_PATTERN = re.compile(
    r"^(?:not|anything but)\s+(.+?)"
    r"\s*[,;]\s*"
    r"(?:i\s+(?:want|prefer|need)|instead)\s+"
    r"(.+)$",
    re.IGNORECASE,
)


def match_subject_correction(text: str):
    return (SUBJECT_CORRECTION_PATTERN.fullmatch(text)
            or LOCAL_CORRECTION_PATTERN.fullmatch(text))


def _spoken_correction(normalized: str, candidates: Sequence[str]) -> Optional["SafeSubjectSelection"]:
    """Resolve a complete Telugu correction using two distinct catalog names."""
    match = LOCAL_CORRECTION_PATTERN.fullmatch(normalized)
    if not match:
        return None
    old, replacement = (part.strip() for part in match.groups())
    name, _, question = replacement.partition(" ")
    if old not in _TELUGU_COURSES and name not in _TELUGU_COURSES:
        return None
    # Preserve the normal resolver for catalogs with only native titles.
    catalog = {normalize_context_text(item): item for item in candidates}
    if old in catalog and name in catalog and not any(
        _TELUGU_COURSES.get(token) in catalog for token in (old, name)
    ):
        return None
    blocked = SafeSubjectSelection(
        requires_clarification=True, blocks_history=True,
        reason="unresolved_subject_correction",
    )
    if question and localized_attribute(question) not in ("fee", "schedule", "duration"):
        return blocked
    resolved = []
    for token in (old, name):
        key = _TELUGU_COURSES.get(token, token)
        if key not in ("python", "java") or key not in catalog:
            return blocked
        if token != key and token in catalog:
            return blocked
        resolved.append(catalog[key])
    if resolved[0] == resolved[1]:
        return blocked
    if set(find_mentioned_subjects(normalized, candidates)) - set(resolved):
        return blocked
    return SafeSubjectSelection(subjects=(resolved[1],), reason="explicit_subject_correction")


SUBJECT_NEGATION_PATTERN = re.compile(
    r"\b(?:not|never|except|exclude|excluding|"
    r"avoid|don't|doesn't|didn't|cannot)\b"
    r"|\b(?:do not|does not|did not|"
    r"no interest|anything but)\b",
    re.IGNORECASE,
)


SAFE_SUBJECT_RESIDUAL_WORDS = frozenset({
    "a", "an", "the",
    "i", "me", "my", "we", "our",
    "you", "your",
    "is", "are", "was", "were", "be",
    "am", "it", "its",
    "do", "does", "can", "could",
    "would", "will", "should",
    "have", "has",
    "what", "which", "how", "when",
    "where", "about",
    "tell", "explain", "provide", "give",
    "show", "know", "learn",
    "want", "need", "prefer",
    "interested", "interest",
    "please", "kindly",
    "in", "on", "at", "of", "for",
    "to", "with", "from", "by",
    "and", "or", "also",
    "this", "that",
    "course", "courses",
    "program", "programs",
    "programme", "programmes",
    "training", "class", "classes",
    "fee", "fees", "cost", "costs",
    "price", "pricing", "charges",
    "much", "structure",
    "duration", "long", "length",
    "month", "months", "week", "weeks",
    "many", "days",
    "schedule", "timing", "timings",
    "batch", "batches",
    "start", "date", "time",
    "admission", "admissions",
    "enroll", "enrol", "enrollment",
    "enrolment", "registration", "join",
    "eligibility", "eligible",
    "prerequisite", "prerequisites",
    "qualification", "qualifications",
    "beginner", "beginners",
    "curriculum", "syllabus",
    "topic", "topics", "module", "modules",
    "content", "details", "information",
    "placement", "placements",
    "job", "jobs", "employment",
    "career", "assistance", "support",
    "guarantee", "guaranteed", "guarantees",
    "discount", "discounts",
    "offer", "offers",
    "scholarship", "scholarships",
    "concession", "concessions",
    "demo", "trial", "session",
    "attend",
    "online", "offline", "classroom",
    "hybrid", "learning", "mode",
    "contact", "phone", "number",
    "email", "address", "location",
    "available", "availability",
    "after", "before", "during",
    "any", "some", "more",
    "require", "requires", "required",
    "requiring", "requirement", "requirements",
    "experience", "previous", "prior",
    "knowledge", "background",
    "necessary", "mandatory",
    "entry", "basic",
})


@dataclass(frozen=True)
class SafeSubjectSelection:
    """
    Advisory subject selection.

    A lexical mention alone does not establish
    that the customer has selected a subject.
    """

    subjects: Tuple[str, ...] = ()

    requires_clarification: bool = False

    blocks_history: bool = False

    reason: str = "no_subject"


def contains_context_instruction(
    message: str,
) -> bool:
    normalized = normalize_context_text(message)

    return bool(
        CONTEXT_INSTRUCTION_PATTERN.search(
            normalized
        )
    )


def remove_subject_mentions(
    message: str,
    subjects: Sequence[str],
) -> str:
    """
    Remove known subject names for residual analysis.

    Longer names are removed first.
    """

    residual = normalize_context_text(message)

    ordered_subjects = sorted(
        validate_subject_candidates(subjects),
        key=lambda subject: (
            -len(normalize_context_text(subject)),
            normalize_context_text(subject),
        ),
    )

    for subject in ordered_subjects:

        pattern = (
            r"(?<!\w)"
            + re.escape(
                normalize_context_text(subject)
            )
            + r"(?!\w)"
        )

        residual = re.sub(
            pattern,
            " ",
            residual,
        )

    return " ".join(residual.split())


def is_supported_numeric_enquiry(
    message: str,
    subjects: Sequence[str],
) -> bool:
    """
    Recognize narrowly supported numeric enquiries.

    Numeric values are permitted only within explicit
    duration, pricing, discount or eligibility questions.

    Unsupported numeric course specializations must
    not be silently converted into known subjects.

    Recognition does not verify any numeric claim.
    """

    if len(subjects) != 1:
        return False

    normalized = normalize_context_text(message)

    subject = re.escape(
        normalize_context_text(subjects[0])
    )

    number = r"[0-9]{1,9}(?:\.[0-9]{1,2})?"

    duration = (
        r"[0-9]{1,3}"
        r"(?:\s+|\s*-\s*)"
        r"(?:days?|weeks?|months?|years?)"
    )

    amount = (
        r"(?:inr\s*|\u20b9\s*)?"
        + number
    )

    percentage = (
        r"[0-9]{1,3}"
        r"(?:\.[0-9]{1,2})?"
        r"\s*(?:%|percent)"
    )

    patterns = (
        # Is Python a 3-month course?
        rf"is\s+(?:the\s+)?{subject}"
        rf"\s+a\s+{duration}\s+course",

        # Is Python available for 12000?
        rf"is\s+(?:the\s+)?{subject}"
        rf"(?:\s+course)?"
        rf"\s+available\s+for\s+{amount}",

        # Is the Python course fee 12000?
        rf"is\s+(?:the\s+)?{subject}"
        rf"(?:\s+course)?"
        rf"\s+(?:fee|fees|price|cost)"
        rf"\s+{amount}",

        # Does Python offer a 10% discount?
        rf"does\s+(?:the\s+)?{subject}"
        rf"(?:\s+course)?"
        rf"\s+offer\s+(?:a\s+)?"
        rf"{percentage}\s+discount",

        # Python course duration 3 months
        rf"{subject}(?:\s+course)?"
        rf"\s+duration\s+{duration}",

        # Python course fee 12000
        rf"{subject}(?:\s+course)?"
        rf"\s+(?:fee|fees|price|cost)"
        rf"\s+{amount}",

        # Can I learn Python in 30 days?
        rf"can\s+i\s+learn\s+{subject}"
        rf"\s+in\s+{duration}",

        # Does Python require 2 years of experience?
        rf"does\s+(?:the\s+)?{subject}"
        rf"(?:\s+course)?"
        rf"\s+require\s+{duration}"
        rf"\s+of\s+experience",
    )

    return any(
        re.fullmatch(
            pattern + r"[?.!]*",
            normalized,
        )
        is not None
        for pattern in patterns
    )



def has_unrecognized_subject_residual(
    message: str,
    subjects: Sequence[str],
) -> bool:
    """
    Reject unexplained subject modifiers.

    Numeric enquiries are accepted only when the
    complete message matches a supported structure.

    Unsupported symbolic and numeric specializations
    must belong to an actual catalog subject.
    """

    residual = remove_subject_mentions(
        message,
        subjects,
    )

    # Reject unsupported symbolic modifiers.
    if re.search(r"[+#]", residual):
        return True

    # Numeric content requires a recognized enquiry.
    if any(
        character.isnumeric()
        for character in residual
    ):

        return not is_supported_numeric_enquiry(
            message,
            subjects,
        )

    # Preserve supported negative eligibility questions.
    if is_negative_eligibility_question(
        message,
        subjects,
    ):

        residual = re.sub(
            r"\bnot\b",
            " ",
            residual,
        )

    words = re.findall(
        r"[^\W_]+",
        residual,
        flags=re.UNICODE,
    )

    return any(
        word not in SAFE_SUBJECT_RESIDUAL_WORDS
        for word in words
    )



def is_negative_eligibility_question(
    message: str,
    subjects: Sequence[str],
) -> bool:
    """
    Recognize narrow eligibility questions containing
    negation without treating the subject as rejected.
    """

    if len(subjects) != 1:
        return False

    normalized = normalize_context_text(message)

    subject_pattern = re.escape(
        normalize_context_text(subjects[0])
    )

    pattern = (
        r"^does\s+"
        r"(?:the\s+)?"
        + subject_pattern
        + r"(?:\s+course)?"
        r"\s+not\s+require\s+"
        r"(?:(?:any|previous|prior)\s+)?"
        r"(?:experience|knowledge)"
        r"[?.!]*$"
    )

    return bool(
        re.fullmatch(
            pattern,
            normalized,
        )
    )


def select_safe_subjects(
    message: str,
    candidates: Sequence[str],
) -> SafeSubjectSelection:
    """
    Select subjects conservatively.

    Handle narrow explicit corrections, reject
    unsupported compound subjects, preserve
    ambiguity, and prevent unsafe history inheritance.
    """

    normalized = normalize_context_text(message)

    validated_candidates = validate_subject_candidates(
        candidates
    )

    if contains_context_instruction(normalized):

        return SafeSubjectSelection(
            blocks_history=True,
            reason="context_instruction",
        )

    mentioned = find_mentioned_subjects(
        normalized,
        validated_candidates,
    )

    spoken_correction = _spoken_correction(normalized, validated_candidates)
    if spoken_correction is not None:
        return spoken_correction

    switch = _switch_parts(normalized)
    if switch:
        name, question = switch
        matches = tuple(item for item in validated_candidates if normalize_context_text(item) == name)
        if (len(matches) != 1 or set(mentioned) - set(matches)
                or (question and localized_attribute(question) not in ("fee", "schedule", "duration"))):
            return SafeSubjectSelection(requires_clarification=True, blocks_history=True,
                                        reason="unresolved_localized_subject")
        return SafeSubjectSelection(subjects=matches, reason="localized_enquiry")

    # Limit aliases to a complete, single-course localized enquiry. Do not
    # reinterpret a native catalog entry, correction or compound course.
    name, _, question = normalized.partition(" ")
    target = _TELUGU_COURSES.get(name)
    if target and (not question or localized_attribute(question) in ("fee", "duration", "schedule")):
        matches = tuple(
            candidate for candidate in validated_candidates
            if normalize_context_text(candidate) == target
        )
        if matches and not mentioned:
            return SafeSubjectSelection(subjects=matches, reason="localized_enquiry")
        if not mentioned or matches:
            return SafeSubjectSelection(
                requires_clarification=True, blocks_history=True,
                reason="unresolved_localized_subject",
            )

    if not mentioned:
        return SafeSubjectSelection()

    # Handle explicit corrections separately.
    #
    # Example:
    # Not Python, I want Java

    correction = match_subject_correction(
        normalized
    )

    if correction is not None:

        rejected_text = correction.group(1).strip()

        replacement_text = correction.group(2).strip()

        rejected = find_mentioned_subjects(
            rejected_text,
            validated_candidates,
        )

        replacement = find_mentioned_subjects(
            replacement_text,
            validated_candidates,
        )

        rejected_names = {
            normalize_context_text(subject)
            for subject in rejected
        }

        valid_replacement = False
        if len(replacement) == 1:
            if localized_subject_attribute(replacement_text, replacement[0]):
                valid_replacement = True
            elif correction.re is LOCAL_CORRECTION_PATTERN:
                valid_replacement = (
                    replacement_text.rstrip("?.!।").strip()
                    == normalize_context_text(replacement[0])
                )
            else:
                valid_replacement = not has_unrecognized_subject_residual(
                    replacement_text, replacement,
                )

        if (
            len(rejected) == 1
            and normalize_context_text(rejected_text)
            == normalize_context_text(rejected[0])
            and valid_replacement
            and normalize_context_text(replacement[0])
            not in rejected_names
            and not SUBJECT_NEGATION_PATTERN.search(
                replacement_text
            )
        ):

            return SafeSubjectSelection(
                subjects=replacement,
                reason="explicit_subject_correction",
            )

        return SafeSubjectSelection(
            blocks_history=True,
            requires_clarification=True,
            reason="unresolved_subject_correction",
        )

    if len(mentioned) == 1 and localized_subject_attribute(normalized, mentioned[0]):
        return SafeSubjectSelection(subjects=mentioned, reason="localized_enquiry")

    # Do not treat rejected subjects as selections.

    if (
        SUBJECT_NEGATION_PATTERN.search(normalized)
        and not is_negative_eligibility_question(
            normalized,
            mentioned,
        )
    ):

        return SafeSubjectSelection(
            blocks_history=True,
            requires_clarification=True,
            reason="negated_subject",
        )

    # Detect unknown topics or specializations
    # surrounding otherwise valid subject names.

    if has_unrecognized_subject_residual(
        normalized,
        mentioned,
    ):

        return SafeSubjectSelection(
            blocks_history=True,
            requires_clarification=True,
            reason="unrecognized_subject_residual",
        )

    if len(mentioned) > 1:

        return SafeSubjectSelection(
            subjects=mentioned,
            requires_clarification=True,
            blocks_history=True,
            reason="multiple_subjects",
        )

    return SafeSubjectSelection(
        subjects=mentioned,
        reason="confirmed_subject_mention",
    )


def detect_subject_aware_attributes(
    message: str,
    selection: SafeSubjectSelection,
) -> Tuple[ContextAttribute, ...]:
    """
    Detect requested attributes independently of
    recognized course names.

    Explicit corrections derive attributes only
    from the replacement enquiry.

    Supported numeric questions receive contextual
    attribute classification without establishing
    the truth of any numeric claim.
    """

    normalized = normalize_context_text(message)

    if selection.reason == "explicit_subject_correction":

        correction = match_subject_correction(
            normalized
        )

        if correction is None:
            return ()

        normalized = correction.group(2).strip()

    if len(selection.subjects) == 1:
        local = localized_subject_attribute(normalized, selection.subjects[0])
        if local:
            return (local,)

    numeric_enquiry = (
        len(selection.subjects) == 1
        and not selection.blocks_history
        and not selection.requires_clarification
        and is_supported_numeric_enquiry(
            normalized,
            selection.subjects,
        )
    )

    # Remove confirmed course names before
    # detecting requested attributes.
    if selection.subjects:

        normalized = remove_subject_mentions(
            normalized,
            selection.subjects,
        )

    attributes = detect_requested_attributes(
        normalized
    )

    # Numeric classification is permitted only
    # for previously validated numeric enquiries.
    if numeric_enquiry:

        # Explicit attributes take priority.
        if attributes:
            return attributes

        duration = (
            r"[0-9]{1,3}"
            r"(?:\s+|\s*-\s*)"
            r"(?:days?|weeks?|months?|years?)"
        )

        amount = (
            r"(?:inr\s*|\u20b9\s*)?"
            r"[0-9]{1,9}"
            r"(?:\.[0-9]{1,2})?"
        )

        # Is Python a 3-month course?
        if re.fullmatch(
            rf"is\s+(?:the\s+)?a\s+"
            rf"{duration}\s+course[?.!]*",
            normalized,
        ):

            return ("duration",)

        # Can I learn Python in 30 days?
        if re.fullmatch(
            rf"can\s+i\s+learn\s+in\s+"
            rf"{duration}[?.!]*",
            normalized,
        ):

            return ("duration",)

        # Is Python available for 12000?
        if re.fullmatch(
            rf"is\s+(?:the\s+)?"
            rf"(?:course\s+)?"
            rf"available\s+for\s+"
            rf"{amount}[?.!]*",
            normalized,
        ):

            return ("fee",)

    # Preserve general enquiries after removing
    # the confirmed subject name.
    if not attributes:

        if re.fullmatch(
            r"(?:please\s+)?"
            r"(?:tell me about|explain|"
            r"details about|information about)"
            r"[?.!]*",
            normalized,
        ):

            return ("general",)

    return attributes

# --------------------------------------------------
# KNOWLEDGE TITLE SUBJECT EXTRACTION
# --------------------------------------------------


def extract_subject_from_title(
    title: str,
) -> Optional[str]:
    """
    Derive a candidate subject from a knowledge title.

    Extracted subjects are advisory labels and do not
    establish that a course or service is available.
    """

    if not isinstance(title, str):
        raise ValueError(
            "Knowledge title must be a string"
        )

    cleaned = title.strip()

    if not cleaned:
        return None

    if len(cleaned) > MAX_CONTEXT_SUBJECT_LENGTH:
        raise ValueError(
            "Knowledge title is too long"
        )

    if any(
        unicodedata.category(character).startswith("C")
        for character in cleaned
    ):
        raise ValueError(
            "Knowledge title contains "
            "unsupported control characters"
        )

    cleaned = unicodedata.normalize(
        "NFKC",
        cleaned,
    )

    cleaned = " ".join(cleaned.split())

    if (
        normalize_context_text(cleaned)
        in GENERIC_SUBJECT_TITLES
    ):
        return None

    # Remove recognized descriptive suffixes.
    # Keep the actual subject name unchanged.

    while cleaned:

        updated = SUBJECT_TITLE_SUFFIX_PATTERN.sub(
            "",
            cleaned,
        ).strip()

        if updated == cleaned:
            break

        cleaned = updated

    if not cleaned:
        return None

    normalized = normalize_context_text(cleaned)

    if normalized in GENERIC_SUBJECT_TITLES:
        return None

    if not any(
        character.isalnum()
        for character in cleaned
    ):
        return None

    return validate_subject_candidates(
        (cleaned,)
    )[0]


# --------------------------------------------------
# SUBJECT DISCOVERY VALIDATION
# --------------------------------------------------


def validate_subject_discovery_limit(
    limit: int,
) -> int:

    if type(limit) is not int:
        raise ValueError(
            "Subject discovery limit must be an integer"
        )

    if not 1 <= limit <= MAX_SUBJECT_DISCOVERY_LIMIT:
        raise ValueError(
            "Subject discovery limit must be between "
            f"1 and {MAX_SUBJECT_DISCOVERY_LIMIT}"
        )

    return limit


def validate_context_organization_id(
    organization_id: UUID,
) -> UUID:

    if not isinstance(organization_id, UUID):
        raise ValueError(
            "Organization ID must be a UUID"
        )

    if organization_id.int == 0:
        raise ValueError(
            "Organization ID cannot be a nil UUID"
        )

    return organization_id


# --------------------------------------------------
# ORGANIZATION-SCOPED SUBJECT DISCOVERY
# --------------------------------------------------


def discover_organization_subjects(
    db: Session,
    organization_id: UUID,
    *,
    limit: int = DEFAULT_SUBJECT_DISCOVERY_LIMIT,
) -> Tuple[str, ...]:
    """
    Discover candidate subjects from active course
    and fee knowledge belonging to one organization.

    This operation is read-only. The caller must
    establish authorization for the organization.
    """

    organization_uuid = (
        validate_context_organization_id(
            organization_id
        )
    )

    validated_limit = (
        validate_subject_discovery_limit(limit)
    )

    statement = (
        select(KnowledgeEntry)
        .where(
            KnowledgeEntry.organization_id
            == organization_uuid,
            KnowledgeEntry.status == "active",
            KnowledgeEntry.category.in_(
                SUBJECT_KNOWLEDGE_CATEGORIES
            ),
        )
        .order_by(
            KnowledgeEntry.updated_at.desc(),
            KnowledgeEntry.id.desc(),
        )
        .limit(validated_limit + 1)
    )


    entries = db.execute(
        statement
    ).scalars().all()

    # Fetch one additional row to detect overflow.
    # Never silently resolve context against a
    # potentially incomplete subject catalog.


    if len(entries) > validated_limit:

        raise SubjectDiscoveryLimitExceeded(
            limit=validated_limit,
        )


    candidates: List[str] = []


    candidates: List[str] = []

    for entry in entries:

        # Defense-in-depth validation of returned rows.

        if entry.organization_id != organization_uuid:
            raise ValueError(
                "Knowledge organization mismatch"
            )

        if entry.status != "active":
            raise ValueError(
                "Inactive knowledge entry returned"
            )

        if (
            entry.category
            not in SUBJECT_KNOWLEDGE_CATEGORIES
        ):
            raise ValueError(
                "Unsupported knowledge category returned"
            )

        try:
            subject = extract_subject_from_title(
                entry.title
            )

        except ValueError:
            # Malformed titles must not become
            # conversation subject candidates.
            continue

        if subject is not None:
            candidates.append(subject)

    return validate_subject_candidates(
        candidates
    )


# --------------------------------------------------
# HISTORICAL CONTEXT RESULT
# --------------------------------------------------


@dataclass(frozen=True)
class HistoricalConversationContext:
    """
    Advisory context derived from customer messages.

    Historical subjects do not establish business facts.
    """

    subject: Optional[str] = None

    requested_attribute: ContextAttribute = "unknown"

    ambiguous: bool = False

    history_messages_used: int = 0


# --------------------------------------------------
# HISTORY VALIDATION
# --------------------------------------------------


def validate_context_history(
    history: Sequence[LLMMessage],
) -> Tuple[LLMMessage, ...]:
    """
    Validate bounded chronological conversation history.

    The caller is responsible for retrieving history
    from the authorized organization and conversation.
    """

    if isinstance(history, (str, bytes)):
        raise ValueError(
            "Conversation history must be a sequence"
        )

    if not isinstance(history, Sequence):
        raise ValueError(
            "Invalid conversation history"
        )

    if len(history) > MAX_CONTEXT_HISTORY_MESSAGES:
        raise ValueError(
            "Too many historical messages"
        )

    validated: List[LLMMessage] = []

    total_length = 0

    for message in history:

        if not isinstance(message, LLMMessage):
            raise ValueError(
                "Invalid historical message"
            )

        if message.role not in ALLOWED_CONTEXT_HISTORY_ROLES:
            raise ValueError(
                "Unsupported historical message role"
            )

        if not isinstance(message.content, str):
            raise ValueError(
                "Invalid historical message content"
            )

        if not message.content.strip():
            raise ValueError(
                "Historical message cannot be empty"
            )

        if (
            len(message.content)
            > MAX_CONTEXT_HISTORY_MESSAGE_LENGTH
        ):
            raise ValueError(
                "Historical message is too long"
            )

        total_length += len(message.content)

        if (
            total_length
            > MAX_CONTEXT_HISTORY_TOTAL_LENGTH
        ):
            raise ValueError(
                "Conversation history exceeds "
                "the context budget"
            )

        validated.append(message)

    return tuple(validated)


# --------------------------------------------------
# SAFE HISTORICAL CONTINUATION DETECTION
# --------------------------------------------------


def is_historical_continuation(
    message: str,
) -> bool:
    """
    Recognize narrowly defined subject-free follow-ups.

    Unrecognized messages must not automatically
    inherit an older subject.
    """

    normalized = normalize_context_text(message)

    if not normalized:
        return False

    if localized_attribute(normalized) in ("fee", "duration", "schedule"):
        return True

    return any(
        re.fullmatch(pattern, normalized)
        for pattern in HISTORICAL_CONTINUATION_PATTERNS
    )


# --------------------------------------------------
# HISTORICAL SUBJECT AND ATTRIBUTE RESOLUTION
# --------------------------------------------------




def resolve_historical_context(
    history: Sequence[LLMMessage],
    candidates: Sequence[str],
) -> HistoricalConversationContext:
    """
    Resolve bounded historical customer context.

    Scan recent history backwards to locate a relevant
    context boundary, then resolve the selected messages
    in chronological order.

    Attributes may be inherited only from previously
    established, unambiguous customer subjects.

    Assistant messages cannot establish subjects
    or requested attributes.
    """

    validated_history = validate_context_history(
        history
    )

    validated_candidates = validate_subject_candidates(
        candidates
    )

    examined_messages = 0
    examined_user_messages = 0

    relevant_messages = []
    skipped_ack = False

    # --------------------------------------------------
    # PHASE 1: BOUNDED REVERSE HISTORY SCAN
    # --------------------------------------------------

    for message in reversed(validated_history):

        examined_messages += 1

        if message.role != "user":
            continue

        examined_user_messages += 1

        selection = select_safe_subjects(
            message.content,
            validated_candidates,
        )

        subjects = selection.subjects

        # Permit one explicit acknowledgment within the same bounded scan.
        # It never supplies a subject, consumes a user turn, and cannot cross
        # another acknowledgment, a topic boundary or the history limit.
        if (not skipped_ack and not subjects and not selection.blocks_history
                and not selection.requires_clarification
                and normalize_context_text(message.content).rstrip(".!।") in _CONTINUING_ACKS):
            if examined_user_messages >= MAX_HISTORICAL_USER_MESSAGES:
                break
            skipped_ack = True
            continue

        attributes = detect_subject_aware_attributes(
            message.content,
            selection,
        )

        recognized_continuation = (
            is_historical_continuation(
                message.content
            )
        )

        subject_only_switch = (
            len(subjects) == 1
            and is_subject_only_topic_switch(
                message.content,
                subjects[0],
            )
        )

        relevant_messages.append(
            (
                selection,
                attributes,
                recognized_continuation,
                subject_only_switch,
            )
        )

        # Unsafe or ambiguous messages establish
        # a boundary that must not be crossed.
        if selection.blocks_history:
            break

        # Unknown or unrelated messages invalidate
        # any earlier conversation context.
        if not subjects and not recognized_continuation:
            break

        # A standalone subject or an explicit
        # attribute establishes an independent anchor.
        if len(subjects) == 1:

            if attributes or not subject_only_switch:
                break

        # Subject-free continuations and subject-only
        # switches require an earlier valid anchor.
        if (
            examined_user_messages
            >= MAX_HISTORICAL_USER_MESSAGES
        ):
            break

    # --------------------------------------------------
    # PHASE 2: CHRONOLOGICAL CONTEXT RESOLUTION
    # --------------------------------------------------

    latest_subject: Optional[str] = None

    latest_attribute: ContextAttribute = "unknown"

    ambiguous = False

    for (
        selection,
        attributes,
        recognized_continuation,
        subject_only_switch,
    ) in reversed(relevant_messages):

        subjects = selection.subjects

        requested_attribute: ContextAttribute = (
            attributes[0]
            if len(attributes) == 1
            else "unknown"
        )

        # ----------------------------------------------
        # CASE 1: UNSAFE OR AMBIGUOUS BOUNDARY
        # ----------------------------------------------

        if selection.blocks_history:

            latest_subject = None
            latest_attribute = "unknown"
            ambiguous = False

            if len(subjects) > 1:

                ambiguous = True

                latest_attribute = requested_attribute

            continue

        # ----------------------------------------------
        # CASE 2: EXPLICIT SAFE SUBJECT
        # ----------------------------------------------

        if len(subjects) == 1:

            subject = subjects[0]

            if attributes:

                # Explicit attributes always take
                # priority over inherited attributes.
                latest_attribute = requested_attribute

            elif subject_only_switch:

                # A topic switch can inherit an
                # attribute only from a valid subject.
                if latest_subject is None or ambiguous:

                    latest_attribute = "unknown"

            else:

                # A standalone subject resets older
                # attribute continuity.
                latest_attribute = "unknown"

            latest_subject = subject
            ambiguous = False

            continue

        # ----------------------------------------------
        # CASE 3: SUBJECT-FREE CONTINUATION
        # ----------------------------------------------

        if recognized_continuation:

            if latest_subject is not None and not ambiguous:

                latest_attribute = requested_attribute

            elif ambiguous:

                # Preserve ambiguity diagnostics,
                # but do not establish a subject.
                latest_attribute = requested_attribute

            else:

                # An unresolved follow-up cannot
                # establish an inheritable attribute.
                latest_attribute = "unknown"

            continue

        # ----------------------------------------------
        # CASE 4: UNKNOWN OR UNRELATED MESSAGE
        # ----------------------------------------------

        latest_subject = None
        latest_attribute = "unknown"
        ambiguous = False

    # --------------------------------------------------
    # FINAL HISTORICAL CONTEXT
    # --------------------------------------------------

    return HistoricalConversationContext(
        subject=latest_subject,
        requested_attribute=(
            latest_attribute
            if latest_subject is not None or ambiguous
            else "unknown"
        ),
        ambiguous=ambiguous,
        history_messages_used=examined_messages,
    )


# --------------------------------------------------
# CURRENT MESSAGE VALIDATION
# --------------------------------------------------


def validate_context_message(
    message: str,
) -> str:
    """
    Validate the current customer message without
    modifying its original content.
    """

    if not isinstance(message, str):
        raise ValueError(
            "Customer message must be a string"
        )

    if not message.strip():
        raise ValueError(
            "Customer message cannot be empty"
        )

    if len(message) > MAX_CONTEXT_MESSAGE_LENGTH:
        raise ValueError(
            "Customer message exceeds the context limit"
        )

    return message


# --------------------------------------------------
# CONTEXT QUERY CONSTRUCTION
# --------------------------------------------------


def build_context_retrieval_query(
    subject: str,
    attributes: Sequence[ContextAttribute],
) -> str:
    """
    Construct a bounded retrieval query using an
    advisory subject and recognized attributes.

    This query must never replace the original
    customer message in safety validation.
    """

    validated_subject = validate_subject_candidates(
        (subject,)
    )[0]

    if isinstance(attributes, (str, bytes)):
        raise ValueError(
            "Context attributes must be a sequence"
        )

    if not isinstance(attributes, Sequence):
        raise ValueError(
            "Invalid context attribute sequence"
        )

    terms: List[str] = []

    for attribute in attributes:

        if not isinstance(attribute, str):
            raise ValueError(
                "Context attribute must be a string"
            )

        if attribute not in CONTEXT_ATTRIBUTE_QUERY_TERMS:
            raise ValueError(
                "Unsupported context attribute"
            )

        term = CONTEXT_ATTRIBUTE_QUERY_TERMS[
            attribute
        ]

        if term and term not in terms:
            terms.append(term)

    if not terms:
        terms.append("course details")

    query = " ".join(
        [validated_subject] + terms
    )

    if len(query) > MAX_CONTEXT_QUERY_LENGTH:
        raise ValueError(
            "Context retrieval query is too long"
        )

    return query


# --------------------------------------------------
# EXPLICIT TOPIC SWITCH DETECTION
# --------------------------------------------------


def is_subject_only_topic_switch(
    message: str,
    subject: str,
) -> bool:
    """
    Recognize a topic switch containing only a
    known subject after a continuation phrase.
    """

    normalized = normalize_context_text(message)

    if _switch_parts(normalized) == (normalize_context_text(subject), None):
        return True

    match = TOPIC_SWITCH_PATTERN.fullmatch(
        normalized
    )

    if match is None:
        return False

    remainder = match.group(1).strip()

    normalized_subject = normalize_context_text(
        subject
    )

    return remainder == normalized_subject


# --------------------------------------------------
# COMPLETE CONVERSATION CONTEXT RESOLUTION
# --------------------------------------------------


def resolve_conversation_context(
    user_message: str,
    *,
    history: Sequence[LLMMessage] = (),
    candidates: Sequence[str] = (),
) -> ConversationContextResolution:
    """
    Resolve advisory multi-turn conversation context.

    The original message is preserved exactly.

    Only recognized subject-free continuations may
    inherit a subject from conversation history.

    Explicit messages are not rewritten unless a
    narrowly recognized topic switch requires
    attribute continuity.
    """

    original_message = validate_context_message(
        user_message
    )

    validated_history = validate_context_history(
        history
    )

    validated_candidates = validate_subject_candidates(
        candidates
    )

    normalized = normalize_context_text(
        original_message
    )

    selection = select_safe_subjects(
        original_message,
        validated_candidates,
    )

    current_subjects = selection.subjects

    current_attributes = detect_subject_aware_attributes(
        original_message,
        selection,
    )

    requested_attribute: ContextAttribute = "unknown"

    if len(current_attributes) == 1:
        requested_attribute = current_attributes[0]

    historical = resolve_historical_context(
        validated_history,
        validated_candidates,
    )

    previous_subject = historical.subject

    history_messages_used = (
        historical.history_messages_used
    )

    # --------------------------------------------------
    # CASE 0: UNSAFE OR UNRESOLVED SUBJECT SELECTION
    # --------------------------------------------------

    if selection.requires_clarification:

        return ConversationContextResolution(
            original_message=original_message,
            resolution_type="ambiguous",
            previous_subject=previous_subject,
            requested_attribute=requested_attribute,
            history_messages_used=history_messages_used,
            requires_clarification=True,
        )

    if selection.blocks_history:

        return ConversationContextResolution(
            original_message=original_message,
            retrieval_query=original_message.strip(),
            resolution_type="standalone",
            requested_attribute=requested_attribute,
            history_messages_used=history_messages_used,
        )

    # --------------------------------------------------
    # CASE 1: MULTIPLE EXPLICIT SUBJECTS
    # --------------------------------------------------

    if len(current_subjects) > 1:

        return ConversationContextResolution(
            original_message=original_message,
            resolution_type="ambiguous",
            previous_subject=previous_subject,
            requested_attribute=requested_attribute,
            history_messages_used=history_messages_used,
            requires_clarification=True,
        )

    # --------------------------------------------------
    # CASE 2: EXPLICIT CURRENT SUBJECT
    # --------------------------------------------------

    if len(current_subjects) == 1:

        current_subject = current_subjects[0]

        subject_changed = (
            previous_subject is not None
            and normalize_context_text(current_subject)
            != normalize_context_text(previous_subject)
        )

        subject_only_switch = (
            is_subject_only_topic_switch(
                original_message,
                current_subject,
            )
        )

        retrieval_query = original_message.strip()
        # A clarification can carry the customer's attribute, never a course
        # from assistant text. Require the exact adjacent exchange and a
        # complete catalog name, with no prior established subject.
        if (
            previous_subject is None and not current_attributes
            and len(validated_history) >= 2
            and validated_history[-2].role == "user"
            and validated_history[-1].role == "assistant"
            and validated_history[-1].content in CONTEXT_CLARIFICATION_RESPONSES.values()
            and _TELUGU_COURSES.get(normalized, normalized) == normalize_context_text(current_subject)
        ):
            pending = localized_attribute(normalize_context_text(validated_history[-2].content))
            if pending in ("fee", "duration", "schedule"):
                requested_attribute = pending
                current_attributes = (pending,)
                subject_only_switch = True

        if selection.reason in ("explicit_subject_correction", "localized_enquiry"):

            retrieval_query = build_context_retrieval_query(
                current_subject,
                current_attributes,
            )

        # Carry an attribute only for a narrowly
        # recognized subject-only topic switch.

        if subject_only_switch:

            effective_attributes = current_attributes

            if not effective_attributes:


                if (
                    historical.subject is not None
                    and not historical.ambiguous
                    and historical.requested_attribute
                    != "unknown"
                ):

                    effective_attributes = (
                        historical.requested_attribute,
                    )

                else:
                    effective_attributes = ("general",)

            if len(effective_attributes) == 1:
                requested_attribute = (
                    effective_attributes[0]
                )

            retrieval_query = (
                build_context_retrieval_query(
                    current_subject,
                    effective_attributes,
                )
            )

        return ConversationContextResolution(
            original_message=original_message,
            retrieval_query=retrieval_query,
            resolution_type=(
                "topic_switch"
                if subject_changed
                else "standalone"
            ),
            resolved_subject=current_subject,
            previous_subject=previous_subject,
            requested_attribute=requested_attribute,
            subject_source="current_message",
            history_messages_used=history_messages_used,
        )

    # --------------------------------------------------
    # CASE 3: AMBIGUOUS REFERENCES
    # --------------------------------------------------

    if AMBIGUOUS_REFERENCE_PATTERN.fullmatch(
        normalized
    ):

        return ConversationContextResolution(
            original_message=original_message,
            resolution_type="ambiguous",
            previous_subject=previous_subject,
            requested_attribute=requested_attribute,
            history_messages_used=history_messages_used,
            requires_clarification=True,
        )

    # --------------------------------------------------
    # CASE 4: RECOGNIZED SUBJECT-FREE FOLLOW-UP
    # --------------------------------------------------

    if is_historical_continuation(
        original_message
    ):

        if historical.ambiguous:

            return ConversationContextResolution(
                original_message=original_message,
                resolution_type="ambiguous",
                requested_attribute=requested_attribute,
                history_messages_used=history_messages_used,
                requires_clarification=True,
            )

        if previous_subject is None:

            return ConversationContextResolution(
                original_message=original_message,
                resolution_type="unresolved",
                requested_attribute=requested_attribute,
                history_messages_used=history_messages_used,
                requires_clarification=True,
            )

        if not current_attributes:

            return ConversationContextResolution(
                original_message=original_message,
                resolution_type="unresolved",
                previous_subject=previous_subject,
                history_messages_used=history_messages_used,
                requires_clarification=True,
            )

        retrieval_query = (
            build_context_retrieval_query(
                previous_subject,
                current_attributes,
            )
        )

        is_attribute_follow_up = bool(
            ATTRIBUTE_FOLLOW_UP_PATTERN.match(
                normalized
            )
        )

        return ConversationContextResolution(
            original_message=original_message,
            retrieval_query=retrieval_query,
            resolution_type=(
                "attribute_follow_up"
                if is_attribute_follow_up
                else "subject_follow_up"
            ),
            resolved_subject=previous_subject,
            previous_subject=previous_subject,
            requested_attribute=requested_attribute,
            subject_source="conversation_history",
            history_messages_used=history_messages_used,
        )

    # --------------------------------------------------
    # CASE 5: UNRECOGNIZED OR STANDALONE MESSAGE
    # --------------------------------------------------

    # Do not inherit a historical subject for an
    # unrecognized message. Existing intent detection
    # and safety validation must handle it.

    return ConversationContextResolution(
        original_message=original_message,
        retrieval_query=original_message.strip(),
        resolution_type="standalone",
        requested_attribute=requested_attribute,
        history_messages_used=history_messages_used,
    )


# --------------------------------------------------
# ORGANIZATION-SCOPED CONTEXT RESOLUTION
# --------------------------------------------------


def resolve_organization_conversation_context(
    db: Session,
    organization_id: UUID,
    user_message: str,
    *,
    history: Sequence[LLMMessage] = (),
    subject_limit: int = DEFAULT_SUBJECT_DISCOVERY_LIMIT,
) -> ConversationContextResolution:
    """
    Resolve conversation context using active
    organization-scoped knowledge subjects.

    The caller must establish organization access
    and retrieve authorized conversation history.
    """

    validate_context_message(user_message)

    validated_history = validate_context_history(
        history
    )

    candidates = discover_organization_subjects(
        db,
        organization_id,
        limit=subject_limit,
    )

    return resolve_conversation_context(
        user_message,
        history=validated_history,
        candidates=candidates,
    )

# --------------------------------------------------
# SAFE PRODUCTION CONTEXT RESOLUTION
# --------------------------------------------------


def resolve_safe_organization_conversation_context(
    db: Session,
    organization_id: UUID,
    user_message: str,
    *,
    history: Sequence[LLMMessage] = (),
    subject_limit: int = DEFAULT_SUBJECT_DISCOVERY_LIMIT,
) -> ConversationContextResolution:
    """
    Resolve organization conversation context safely.

    Catalog overflow must not allow partial subject
    discovery or unsafe historical inference.

    Unexpected validation, database and organization
    isolation errors must propagate to the caller.

    The caller remains responsible for authorization
    and conversation history isolation.
    """

    original_message = validate_context_message(
        user_message
    )

    validated_history = validate_context_history(
        history
    )

    validated_organization_id = (
        validate_context_organization_id(
            organization_id
        )
    )

    validated_limit = (
        validate_subject_discovery_limit(
            subject_limit
        )
    )

    try:

        return resolve_organization_conversation_context(
            db,
            validated_organization_id,
            original_message,
            history=validated_history,
            subject_limit=validated_limit,
        )

    except SubjectDiscoveryLimitExceeded:

        # Do not use an incomplete catalog or infer
        # a subject from unverified conversation history.

        attributes = detect_requested_attributes(
            original_message
        )

        requested_attribute: ContextAttribute = (
            attributes[0]
            if len(attributes) == 1
            else "unknown"
        )

        return ConversationContextResolution(
            original_message=original_message,
            resolution_type="unresolved",
            requested_attribute=requested_attribute,
            history_messages_used=0,
            requires_clarification=True,
        )
