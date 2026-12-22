import re
import unicodedata

from typing import Dict, List, Tuple
from app.schemas.intent import (
    BuyingSignal,
    IntentDetectionRequest,
    IntentDetectionResponse,
    IntentLanguage,
    IntentType,
    IntentMatch,
    MAX_MATCHED_KEYWORDS,
    MAX_SECONDARY_INTENTS,
    MAX_BUYING_SIGNALS,
)


# --------------------------------------------------
# INTENT KEYWORD DICTIONARY
# --------------------------------------------------

INTENT_KEYWORDS: Dict[IntentType, Tuple[str, ...]] = {

    "course_enquiry": (
        "course",
        "courses",
        "training",
        "course details",
        "course syllabus",
        "what courses",
        "available courses",
        "training program",
        "కోర్సు",
        "కోర్సులు",
        "శిక్షణ",
        "కోర్సు వివరాలు",
        "कोर्स",
        "पाठ्यक्रम",
        "ट्रेनिंग",
        "कोर्स की जानकारी",
        "course details cheppandi",
        "kaun sa course",
    ),

    "fee_enquiry": (
        "ఫీజెంత",
        "ఫీస్",
        "fee",
        "fees",
        "course fee",
        "course fees",
        "price",
        "pricing",
        "cost",
        "how much",
        "fee structure",
        "payment options",
        "installment",
        "ఫీజు",
        "ఫీజులు",
        "ధర",
        "ఫీజు ఎంత",
        "ఫీజు వివరాలు",
        "फीस",
        "कीमत",
        "कितनी फीस",
        "फीस कितनी है",
        "fees entha",
        "fee entha",
        "kitni fees",
        "fees kitni hai",
    ),

    "admission_enquiry": (
        "admission",
        "admissions",
        "enrollment",
        "enrolment",
        "enroll",
        "register",
        "registration",
        "how to join",
        "want to join",
        "join the course",
        "admission process",
        "ప్రవేశం",
        "అడ్మిషన్",
        "చేరాలి",
        "ఎలా చేరాలి",
        "एडमिशन",
        "प्रवेश",
        "दाखिला",
        "कैसे जुड़ें",
        "join avvali",
        "ela join avvali",
        "admission kaise le",
    ),

    "schedule_enquiry": (
        "schedule",
        "timing",
        "timings",
        "batch",
        "next batch",
        "batch timings",
        "batch start",
        "start date",
        "class timings",
        "weekend batch",
        "weekday batch",
        "morning batch",
        "evening batch",
        "బ్యాచ్",
        "సమయం",
        "తరగతి సమయం",
        "బ్యాచ్ ఎప్పుడు",
        "बैच",
        "समय",
        "अगला बैच",
        "क्लास का समय",
        "batch eppudu",
        "batch kab hai",
    ),

    "demo_request": (
        "demo",
        "demo class",
        "free demo",
        "trial class",
        "sample class",
        "attend a demo",
        "book a demo",
        "schedule a demo",
        "డెమో",
        "డెమో క్లాస్",
        "డెమో కావాలి",
        "डेमो",
        "डेमो क्लास",
        "डेमो चाहिए",
        "demo kavali",
        "demo chahiye",
    ),

    "appointment_request": (
        "appointment",
        "book an appointment",
        "schedule a meeting",
        "meet a counsellor",
        "meet a counselor",
        "visit the institute",
        "book a meeting",
        "consultation",
        "అపాయింట్మెంట్",
        "కలవాలి",
        "కౌన్సెలర్",
        "अपॉइंटमेंट",
        "मिलना है",
        "काउंसलर से मिलना",
        "appointment kavali",
        "appointment chahiye",
    ),

    "follow_up_request": (
        "follow up",
        "followup",
        "callback",
        "call back",
        "call me",
        "call me tomorrow",
        "contact me",
        "remind me",
        "call later",
        "ఫోన్ చేయండి",
        "కాల్ చేయండి",
        "తర్వాత కాల్ చేయండి",
        "फोन करें",
        "कॉल करें",
        "मुझे कॉल करें",
        "बाद में कॉल करें",
        "call cheyandi",
        "call cheyyandi",
        "call karo",
    ),

    "placement_enquiry": (
        "placement",
        "placements",
        "placement assistance",
        "placement support",
        "job assistance",
        "job guarantee",
        "career support",
        "hiring partners",
        "job opportunities",
        "ప్లేస్మెంట్",
        "ఉద్యోగం",
        "ఉద్యోగ అవకాశాలు",
        "प्लेसमेंट",
        "नौकरी",
        "नौकरी के अवसर",
        "job vastunda",
        "placement untunda",
        "job milegi",
    ),

    "discount_enquiry": (
        "discount",
        "discounts",
        "offer",
        "offers",
        "scholarship",
        "coupon",
        "fee reduction",
        "special offer",
        "డిస్కౌంట్",
        "రాయితీ",
        "ఆఫర్",
        "छूट",
        "डिस्काउंट",
        "ऑफर",
        "स्कॉलरशिप",
        "discount unda",
        "discount milega",
    ),

    "complaint": (
        "ఇంకా కాల్ రాలేదు",
        "డబ్బులు వెనక్కి రాలేదు",
        "రెండుసార్లు డబ్బులు కట్ అయ్యాయి",
        "अभी तक कॉल नहीं आया",
        "charged twice",
        "no one called me back",
        "సర్వీస్ బాగోలేదు",
        "पैसे नहीं मिले",
        "complaint",
        "complain",
        "unhappy",
        "not satisfied",
        "poor service",
        "bad experience",
        "refund",
        "money back",
        "not working",
        "disappointed",
        "ఫిర్యాదు",
        "సమస్య",
        "రిఫండ్",
        "శిక్షణ బాగోలేదు",
        "शिकायत",
        "समस्या",
        "रिफंड",
        "पैसे वापस",
        "refund kavali",
        "refund chahiye",
    ),

    "human_escalation": (
        "need a human",
        "speak to a person",
        "మేనేజర్తో మాట్లాడాలి",
        "మనిషికి ఇవ్వండి",
        "human agent",
        "real person",
        "talk to a human",
        "speak to a human",
        "speak to manager",
        "talk to manager",
        "customer support agent",
        "connect me to a human",
        "human assistance",
        "మనిషితో మాట్లాడాలి",
        "మేనేజర్ తో మాట్లాడాలి",
        "इंसान से बात",
        "मैनेजर से बात",
        "human tho matladali",
        "manager tho matladali",
        "insaan se baat karni hai",
    ),

    "greeting": (
        "hi",
        "hello",
        "hey",
        "good morning",
        "good afternoon",
        "good evening",
        "good day",
        "నమస్కారం",
        "హలో",
        "నమస్తే",
        "नमस्ते",
        "नमस्कार",
        "हेलो",
        "namaste",
        "namaskaram",
    ),

    "general_enquiry": (
        "institute details",
        "about your institute",
        "tell me about",
        "more information",
        "need information",
        "contact details",
        "address",
        "location",
        "website",
        "institute information",
        "సంస్థ వివరాలు",
        "చిరునామా",
        "వివరాలు కావాలి",
        "संस्थान की जानकारी",
        "पता",
        "जानकारी चाहिए",
        "details kavali",
        "information chahiye",
    ),
}


# --------------------------------------------------
# TRANSLITERATED LANGUAGE MARKERS
# --------------------------------------------------

TELUGU_MARKERS = frozenset({
    "entha",
    "eppudu",
    "kavali",
    "cheppandi",
    "cheyandi",
    "cheyyandi",
    "avvali",
    "untunda",
    "vastunda",
    "matladali",
    "namaskaram",
    "ela",
    "unda",
})


HINDI_MARKERS = frozenset({
    "kitni",
    "kitna",
    "chahiye",
    "kaise",
    "karo",
    "milega",
    "milegi",
    "kab",
    "insaan",
    "karni",
    "hai",
})


# --------------------------------------------------
# TEXT NORMALIZATION
# --------------------------------------------------


def normalize_intent_text(value: str) -> str:
    """
    Normalize customer text while preserving Unicode
    letters, numbers and combining marks.

    Supports English, Telugu and Hindi scripts.
    """

    request = IntentDetectionRequest(
        content=value,
    )

    normalized = unicodedata.normalize(
        "NFKC",
        request.content,
    ).casefold()

    characters = []

    for character in normalized:

        category = unicodedata.category(character)

        if category.startswith(("L", "N", "M")):

            characters.append(character)

        elif character in ("\u200c", "\u200d"):

            # Remove zero-width joiners and non-joiners.
            continue

        else:

            characters.append(" ")

    return " ".join(
        "".join(characters).split()
    )


# --------------------------------------------------
# LANGUAGE DETECTION
# --------------------------------------------------


def detect_intent_language(
    value: str,
) -> IntentLanguage:
    """
    Detect script and common transliterated markers.

    This is heuristic language identification,
    not a trained language classification model.
    """

    normalized = normalize_intent_text(value)

    has_telugu = False
    has_hindi = False
    has_latin = False

    for character in normalized:

        codepoint = ord(character)

        if 0x0C00 <= codepoint <= 0x0C7F:

            has_telugu = True

        elif 0x0900 <= codepoint <= 0x097F:

            has_hindi = True

        elif (
            character.isalpha()
            and "LATIN" in unicodedata.name(
                character,
                "",
            )
        ):

            has_latin = True

    tokens = set(normalized.split())

    telugu_transliterated = bool(
        tokens.intersection(TELUGU_MARKERS)
    )

    hindi_transliterated = bool(
        tokens.intersection(HINDI_MARKERS)
    )

    has_telugu = (
        has_telugu or telugu_transliterated
    )

    has_hindi = (
        has_hindi or hindi_transliterated
    )

    if has_telugu and has_hindi:

        return "mixed"

    if has_telugu:

        if has_latin and not telugu_transliterated:
            return "mixed"

        if tokens.difference(TELUGU_MARKERS) and (
            telugu_transliterated and has_latin
        ):
            return "mixed"

        return "te"

    if has_hindi:

        if has_latin and not hindi_transliterated:
            return "mixed"

        if tokens.difference(HINDI_MARKERS) and (
            hindi_transliterated and has_latin
        ):
            return "mixed"

        return "hi"

    if has_latin:

        return "en"

    return "unknown"

# --------------------------------------------------
# INTENT SCORING CONFIGURATION
# --------------------------------------------------

MIN_INTENT_CONFIDENCE = 0.35

MAX_INTENT_CONFIDENCE = 0.99

SINGLE_KEYWORD_WEIGHT = 0.45

MULTI_WORD_KEYWORD_WEIGHT = 0.70

LONG_PHRASE_KEYWORD_WEIGHT = 0.85

ADDITIONAL_KEYWORD_BONUS = 0.08

MAX_ADDITIONAL_KEYWORD_BONUS = 0.24


# --------------------------------------------------
# INTENT PRIORITY
# --------------------------------------------------

INTENT_PRIORITY: Dict[IntentType, int] = {
    "human_escalation": 130,
    "complaint": 120,
    "admission_enquiry": 110,
    "appointment_request": 100,
    "demo_request": 90,
    "follow_up_request": 80,
    "fee_enquiry": 70,
    "discount_enquiry": 60,
    "placement_enquiry": 50,
    "schedule_enquiry": 40,
    "course_enquiry": 30,
    "general_enquiry": 20,
    "greeting": 10,
    "unknown": 0,
}


# --------------------------------------------------
# EXACT KEYWORD MATCHING
# --------------------------------------------------


def contains_intent_keyword(
    normalized_text: str,
    normalized_keyword: str,
) -> bool:
    """
    Match complete words and contiguous phrases.

    Prevent substring matches such as:
    hi inside this
    fee inside feedback
    """

    if not normalized_text or not normalized_keyword:
        return False

    padded_text = f" {normalized_text} "

    padded_keyword = f" {normalized_keyword} "

    return padded_keyword in padded_text


# --------------------------------------------------
# KEYWORD SPECIFICITY
# --------------------------------------------------


def calculate_keyword_weight(
    keyword: str,
) -> float:
    """
    Assign higher weights to more specific phrases.
    """

    normalized = normalize_intent_text(keyword)

    word_count = len(normalized.split())

    if word_count == 0:
        return 0.0

    if word_count == 1:
        return SINGLE_KEYWORD_WEIGHT

    if word_count == 2:
        return MULTI_WORD_KEYWORD_WEIGHT

    return LONG_PHRASE_KEYWORD_WEIGHT


# --------------------------------------------------
# MATCHED KEYWORD EXTRACTION
# --------------------------------------------------


def find_matched_keywords(
    normalized_text: str,
    keywords: Tuple[str, ...],
) -> List[str]:
    """
    Return unique matching keywords.

    Prefer longer phrases over shorter keywords
    contained within those phrases.
    """

    if not normalized_text:
        return []

    candidates = set()

    for keyword in keywords:

        normalized_keyword = normalize_intent_text(
            keyword
        )

        if contains_intent_keyword(
            normalized_text,
            normalized_keyword,
        ):

            candidates.add(normalized_keyword)

    ordered_candidates = sorted(
        candidates,
        key=lambda item: (
            -len(item.split()),
            -len(item),
            item,
        ),
    )

    selected = []

    for candidate in ordered_candidates:

        covered = any(
            contains_intent_keyword(
                existing,
                candidate,
            )
            for existing in selected
        )

        if covered:
            continue

        selected.append(candidate)

        if len(selected) >= MAX_MATCHED_KEYWORDS:
            break

    return selected


# --------------------------------------------------
# CONFIDENCE SCORING
# --------------------------------------------------


def calculate_intent_confidence(
    matched_keywords: List[str],
) -> float:
    """
    Calculate a bounded heuristic confidence score.

    Repeated and overlapping keywords do not
    independently increase confidence.
    """

    normalized_keywords = {
        normalize_intent_text(keyword)
        for keyword in matched_keywords
    }

    normalized_keywords.discard("")

    if not normalized_keywords:
        return 0.0

    ordered_keywords = sorted(
        normalized_keywords,
        key=lambda item: (
            -len(item.split()),
            -len(item),
            item,
        ),
    )

    unique_keywords = []

    for keyword in ordered_keywords:

        if any(
            contains_intent_keyword(
                existing,
                keyword,
            )
            for existing in unique_keywords
        ):
            continue

        unique_keywords.append(keyword)

    base_score = max(
        calculate_keyword_weight(keyword)
        for keyword in unique_keywords
    )

    additional_matches = max(
        len(unique_keywords) - 1,
        0,
    )

    bonus = min(
        additional_matches * ADDITIONAL_KEYWORD_BONUS,
        MAX_ADDITIONAL_KEYWORD_BONUS,
    )

    confidence = min(
        base_score + bonus,
        MAX_INTENT_CONFIDENCE,
    )

    return round(confidence, 4)


# --------------------------------------------------
# INDIVIDUAL INTENT SCORING
# --------------------------------------------------


def score_intent(
    normalized_text: str,
    intent: IntentType,
) -> IntentMatch:
    """
    Score an individual supported intent.

    Return unknown when no matching evidence exists.
    """

    keywords = INTENT_KEYWORDS.get(
        intent,
        (),
    )

    matched_keywords = find_matched_keywords(
        normalized_text,
        keywords,
    )

    confidence = calculate_intent_confidence(
        matched_keywords
    )

    if confidence < MIN_INTENT_CONFIDENCE:

        return IntentMatch(
            intent="unknown",
            confidence=0.0,
        )

    return IntentMatch(
        intent=intent,
        confidence=confidence,
        matched_keywords=matched_keywords,
    )


# --------------------------------------------------
# MULTIPLE INTENT SCORING
# --------------------------------------------------


def score_all_intents(
    value: str,
) -> List[IntentMatch]:
    """
    Score all supported intents.

    Sort by confidence, followed by business
    priority and intent name for deterministic output.
    """

    normalized_text = normalize_intent_text(value)

    if not normalized_text:
        return []

    matches = []

    for intent in INTENT_KEYWORDS:

        result = score_intent(
            normalized_text,
            intent,
        )

        if result.intent != "unknown":

            matches.append(result)

    matches.sort(
        key=lambda item: (
            -item.confidence,
            -INTENT_PRIORITY[item.intent],
            item.intent,
        ),
    )

    return matches

# --------------------------------------------------
# INTENT FILTERING CONFIGURATION
# --------------------------------------------------

GENERIC_INTENTS = frozenset({
    "course_enquiry",
    "general_enquiry",
})

ESCALATION_INTENTS = frozenset({
    "human_escalation",
    "complaint",
})

NEGATABLE_INTENTS = frozenset({
    "course_enquiry",
    "fee_enquiry",
    "admission_enquiry",
    "schedule_enquiry",
    "demo_request",
    "appointment_request",
    "follow_up_request",
    "placement_enquiry",
    "discount_enquiry",
    "human_escalation",
})

NEGATION_PHRASES = (
    "do not want",
    "don't want",
    "dont want",
    "does not want",
    "not interested in",
    "no need for",
    "no need to",
    "do not need",
    "don't need",
    "dont need",
    "do not",
    "don't",
    "dont",
    "not",
    "no",
    "never",
)

NEGATION_BOUNDARIES = frozenset({
    "but",
    "however",
    "instead",
    "although",
    "yet",
    "and",
    "or",
})

NEGATION_WINDOW = 4


# --------------------------------------------------
# NEGATION DETECTION
# --------------------------------------------------


def is_keyword_negated(
    normalized_text: str,
    keyword: str,
) -> bool:
    """
    Detect negation and exclude non-request uses of handoff phrases.

    A keyword is considered negated only when
    every occurrence has nearby negation evidence.
    """

    text_tokens = normalized_text.split()
    keyword_tokens = keyword.split()

    if not text_tokens or not keyword_tokens:
        return False

    negation_patterns = [
        normalize_intent_text(phrase).split()
        for phrase in NEGATION_PHRASES
    ]

    occurrences = []

    keyword_length = len(keyword_tokens)

    for index in range(
        len(text_tokens) - keyword_length + 1
    ):

        if (
            text_tokens[index:index + keyword_length]
            != keyword_tokens
        ):
            continue

        end = index + keyword_length
        if keyword in INTENT_KEYWORDS["human_escalation"]:
            suffix = text_tokens[end:end + 2]
            if (
                " ".join(suffix) in ("नहीं करनी", "नहीं करना", "అనుకోవడం లేదు")
                or (keyword == "need a human" and suffix
                    and suffix[0] in ("resource", "resources"))
            ):
                occurrences.append(True)
                continue

        prefix = text_tokens[
            max(0, index - NEGATION_WINDOW):index
        ]

        # Do not carry negation across contrast
        # or conjunction boundaries.
        for position in range(
            len(prefix) - 1,
            -1,
            -1,
        ):

            if prefix[position] in NEGATION_BOUNDARIES:

                prefix = prefix[position + 1:]
                break

        # "Not only" is not a rejection.
        if (
            "not only" in " ".join(prefix)
        ):

            occurrences.append(False)
            continue

        negated = False

        for pattern in negation_patterns:

            pattern_length = len(pattern)

            for position in range(
                len(prefix) - pattern_length + 1
            ):

                if (
                    prefix[
                        position:position + pattern_length
                    ] == pattern
                ):

                    negated = True
                    break

            if negated:
                break

        occurrences.append(negated)

    return bool(occurrences) and all(occurrences)


# --------------------------------------------------
# NEGATED KEYWORD FILTERING
# --------------------------------------------------


def filter_negated_intents(
    value: str,
    matches: List[IntentMatch],
) -> List[IntentMatch]:
    """
    Remove negated intent evidence and recalculate
    confidence from the remaining keywords.
    """

    # Preserve sentence boundaries before
    # normalizing punctuation.
    segments = [
        normalize_intent_text(segment)
        for segment in re.split(
            r"[.!?;,\n]+",
            value,
        )
        if segment.strip()
    ]

    filtered = []

    for match in matches:

        if match.intent not in NEGATABLE_INTENTS:

            filtered.append(match)
            continue

        valid_keywords = []

        for keyword in match.matched_keywords:

            relevant_segments = [
                segment
                for segment in segments
                if contains_intent_keyword(
                    segment,
                    keyword,
                )
            ]

            if relevant_segments and all(
                is_keyword_negated(segment, keyword)
                for segment in relevant_segments
            ):

                continue

            valid_keywords.append(keyword)

        confidence = calculate_intent_confidence(
            valid_keywords
        )

        if confidence < MIN_INTENT_CONFIDENCE:
            continue

        filtered.append(
            IntentMatch(
                intent=match.intent,
                confidence=confidence,
                matched_keywords=valid_keywords,
            )
        )

    return filtered


# --------------------------------------------------
# GENERIC INTENT OVERLAP SUPPRESSION
# --------------------------------------------------


def suppress_overlapping_intents(
    matches: List[IntentMatch],
) -> List[IntentMatch]:
    """
    Remove generic intent evidence already covered
    by more specific business intents.
    """

    specific_keywords = [
        keyword
        for match in matches
        if (
            match.intent not in GENERIC_INTENTS
            and match.intent != "greeting"
            and match.intent != "unknown"
        )
        for keyword in match.matched_keywords
    ]

    filtered = []

    for match in matches:

        if match.intent not in GENERIC_INTENTS:

            filtered.append(match)
            continue

        remaining_keywords = [
            keyword
            for keyword in match.matched_keywords
            if not any(
                contains_intent_keyword(
                    specific_keyword,
                    keyword,
                )
                for specific_keyword in specific_keywords
            )
        ]

        confidence = calculate_intent_confidence(
            remaining_keywords
        )

        if confidence < MIN_INTENT_CONFIDENCE:
            continue

        filtered.append(
            IntentMatch(
                intent=match.intent,
                confidence=confidence,
                matched_keywords=remaining_keywords,
            )
        )

    return filtered


# --------------------------------------------------
# GREETING SUPPRESSION
# --------------------------------------------------


def suppress_greeting_intent(
    matches: List[IntentMatch],
) -> List[IntentMatch]:
    """
    Retain greetings only when no business intent
    has been detected.
    """

    has_business_intent = any(
        match.intent not in (
            "greeting",
            "unknown",
        )
        for match in matches
    )

    if not has_business_intent:
        return list(matches)

    return [
        match
        for match in matches
        if match.intent != "greeting"
    ]


# --------------------------------------------------
# INTENT RANKING
# --------------------------------------------------


def rank_detected_intents(
    matches: List[IntentMatch],
) -> List[IntentMatch]:
    """
    Prioritize explicit human escalation and
    complaints before normal confidence ranking.
    """

    def ranking_key(match: IntentMatch):

        if match.intent == "human_escalation":
            escalation_priority = 2

        elif match.intent == "complaint":
            escalation_priority = 1

        else:
            escalation_priority = 0

        return (
            -escalation_priority,
            -match.confidence,
            -INTENT_PRIORITY[match.intent],
            match.intent,
        )

    return sorted(
        matches,
        key=ranking_key,
    )


# --------------------------------------------------
# REFINED INTENT MATCHES
# --------------------------------------------------


def refine_intent_matches(
    value: str,
) -> List[IntentMatch]:
    """
    Execute matching, negation filtering,
    overlap suppression and final ranking.
    """

    request = IntentDetectionRequest(
        content=value,
    )

    matches = score_all_intents(
        request.content
    )

    matches = filter_negated_intents(
        request.content,
        matches,
    )

    matches = suppress_overlapping_intents(
        matches
    )

    matches = suppress_greeting_intent(
        matches
    )

    return rank_detected_intents(
        matches
    )


# --------------------------------------------------
# PRIMARY AND SECONDARY INTENT DETECTION
# --------------------------------------------------



# --------------------------------------------------
# BUYING SIGNAL CONFIGURATION
# --------------------------------------------------

INTENT_BUYING_SIGNALS: Dict[IntentType, BuyingSignal] = {
    "fee_enquiry": "pricing_interest",
    "course_enquiry": "course_interest",
    "admission_enquiry": "admission_interest",
    "demo_request": "demo_interest",
    "appointment_request": "appointment_interest",
    "follow_up_request": "callback_interest",
    "schedule_enquiry": "batch_interest",
    "placement_enquiry": "placement_interest",
    "discount_enquiry": "discount_interest",
}


MIN_BUYING_SIGNAL_CONFIDENCE = 0.45


# --------------------------------------------------
# IMMEDIATE JOINING KEYWORDS
# --------------------------------------------------

IMMEDIATE_JOINING_KEYWORDS = (
    "join today",
    "join now",
    "join immediately",
    "join tomorrow",
    "ready to join",
    "ready to enroll",
    "ready to enrol",
    "ready to register",
    "enroll today",
    "enroll now",
    "enrol today",
    "register today",
    "register now",
    "take admission today",
    "take admission now",
    "start immediately",
    "start the course today",
    "ఈరోజే చేరాలి",
    "ఇప్పుడే చేరాలి",
    "వెంటనే చేరాలి",
    "రేపు చేరాలి",
    "आज ही एडमिशन",
    "अभी एडमिशन",
    "आज ही जुड़ना है",
    "तुरंत एडमिशन",
    "ivale join avvali",
    "ippude join avvali",
    "repu join avvali",
    "aaj join karna hai",
    "abhi join karna hai",
)


# --------------------------------------------------
# IMMEDIATE JOINING DETECTION
# --------------------------------------------------


def detect_immediate_joining(
    value: str,
) -> bool:
    """
    Detect explicit near-term joining expressions.

    Ignore phrases with nearby English negation.
    """

    request = IntentDetectionRequest(
        content=value,
    )

    segments = [
        normalize_intent_text(segment)
        for segment in re.split(
            r"[.!?;,\n]+",
            request.content,
        )
        if segment.strip()
    ]

    for phrase in IMMEDIATE_JOINING_KEYWORDS:

        keyword = normalize_intent_text(
            phrase
        )

        for segment in segments:

            if not contains_intent_keyword(
                segment,
                keyword,
            ):
                continue

            if is_keyword_negated(
                segment,
                keyword,
            ):
                continue

            return True

    return False


# --------------------------------------------------
# IMMEDIATE JOINING INTENT ENRICHMENT
# --------------------------------------------------


def enrich_immediate_joining_intent(
    value: str,
    matches: List[IntentMatch],
) -> List[IntentMatch]:
    """
    Add admission evidence when an explicit
    immediate joining phrase is detected.
    """

    if not detect_immediate_joining(value):
        return list(matches)

    segments = [
        normalize_intent_text(segment)
        for segment in re.split(
            r"[.!?;,\n]+",
            value,
        )
        if segment.strip()
    ]

    joining_keywords = []

    for phrase in IMMEDIATE_JOINING_KEYWORDS:

        keyword = normalize_intent_text(
            phrase
        )

        if any(
            contains_intent_keyword(
                segment,
                keyword,
            )
            and not is_keyword_negated(
                segment,
                keyword,
            )
            for segment in segments
        ):

            joining_keywords.append(keyword)

    existing_admission = next(
        (
            match
            for match in matches
            if match.intent == "admission_enquiry"
        ),
        None,
    )

    if existing_admission is not None:

        joining_keywords.extend(
            existing_admission.matched_keywords
        )

    unique_keywords = sorted(
        set(joining_keywords),
        key=lambda keyword: (
            -len(keyword.split()),
            -len(keyword),
            keyword,
        ),
    )[:MAX_MATCHED_KEYWORDS]

    admission_match = IntentMatch(
        intent="admission_enquiry",
        confidence=calculate_intent_confidence(
            unique_keywords
        ),
        matched_keywords=unique_keywords,
    )

    enriched = [
        match
        for match in matches
        if match.intent != "admission_enquiry"
    ]

    enriched.append(admission_match)

    enriched = suppress_overlapping_intents(
        enriched
    )

    enriched = suppress_greeting_intent(
        enriched
    )

    return rank_detected_intents(
        enriched
    )


# --------------------------------------------------
# BUYING SIGNAL EXTRACTION
# --------------------------------------------------


def extract_buying_signals(
    value: str,
    matches: List[IntentMatch],
) -> List[BuyingSignal]:
    """
    Extract unique buying signals from refined
    intent matches.

    Signals represent customer interest, not
    confirmed purchase or admission decisions.
    """

    signals: List[BuyingSignal] = []

    for match in matches:

        if (
            match.confidence
            < MIN_BUYING_SIGNAL_CONFIDENCE
        ):
            continue

        signal = INTENT_BUYING_SIGNALS.get(
            match.intent
        )

        if signal is None:
            continue

        if signal not in signals:

            signals.append(signal)

    has_admission_interest = (
        "admission_interest" in signals
    )

    if (
        has_admission_interest
        and detect_immediate_joining(value)
        and "immediate_joining" not in signals
    ):

        signals.append(
            "immediate_joining"
        )

    return signals[:MAX_BUYING_SIGNALS]


# --------------------------------------------------
# HUMAN ESCALATION DETECTION
# --------------------------------------------------


def requires_human_assistance(
    matches: List[IntentMatch],
) -> bool:
    """
    Identify messages requiring human review.

    Complaints and explicit human requests
    require assistance regardless of other
    detected business intents.
    """

    return any(
        match.intent in ESCALATION_INTENTS
        for match in matches
    )


# --------------------------------------------------
# COMPLETE INTENT DETECTION ENGINE
# --------------------------------------------------


def detect_intent(
    value: str,
) -> IntentDetectionResponse:
    """
    Detect customer intentions, buying signals,
    language and human assistance requirements.

    This service is deterministic and performs
    no database writes or external API calls.
    """

    request = IntentDetectionRequest(
        content=value,
    )

    language = detect_intent_language(
        request.content
    )

    matches = refine_intent_matches(
        request.content
    )

    matches = enrich_immediate_joining_intent(
        request.content,
        matches,
    )

    if not matches:

        return IntentDetectionResponse(
            primary_intent=IntentMatch(
                intent="unknown",
                confidence=0.0,
            ),
            language=language,
        )

    primary_intent = matches[0]

    secondary_intents = matches[
        1:1 + MAX_SECONDARY_INTENTS
    ]

    buying_signals = extract_buying_signals(
        request.content,
        matches,
    )

    requires_human = requires_human_assistance(
        matches
    )

    return IntentDetectionResponse(
        primary_intent=primary_intent,
        secondary_intents=secondary_intents,
        language=language,
        buying_signals=buying_signals,
        requires_human=requires_human,
    )
