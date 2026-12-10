
import pytest

from pydantic import ValidationError

from app.schemas.intent import (
    IntentDetectionRequest,
    IntentDetectionResponse,
    IntentMatch,
    MAX_SECONDARY_INTENTS,
    MAX_BUYING_SIGNALS,
)

from app.services.intent_detection import (
    normalize_intent_text,
    detect_intent_language,
    contains_intent_keyword,
    calculate_keyword_weight,
    find_matched_keywords,
    calculate_intent_confidence,
    score_intent,
    score_all_intents,
    is_keyword_negated,
    detect_intent,
    detect_immediate_joining,
    extract_buying_signals,
    requires_human_assistance,
    INTENT_KEYWORDS,
    INTENT_BUYING_SIGNALS,
)

from app.services.llm_service import (
    build_intent_advisory_context,
)


# --------------------------------------------------
# REQUEST SCHEMA VALIDATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "content",
    [
        "",
        " ",
        "\n\t",
        None,
        123,
        [],
        {},
        "a" * 2001,
    ],
)
def test_invalid_intent_request(content):

    with pytest.raises(ValidationError):
        IntentDetectionRequest(content=content)


@pytest.mark.parametrize(
    "content,expected",
    [
        (" Hello ", "Hello"),
        ("\nHello\n", "Hello"),
        ("fees entha", "fees entha"),
        ("a" * 2000, "a" * 2000),
    ],
)
def test_valid_intent_request(content, expected):

    result = IntentDetectionRequest(content=content)

    assert result.content == expected


def test_intent_request_rejects_extra_fields():

    with pytest.raises(ValidationError):

        IntentDetectionRequest(
            content="Hello",
            organization_id="invalid",
        )


# --------------------------------------------------
# INTENT MATCH VALIDATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [
        {
            "intent": "invalid",
            "confidence": 0.5,
            "matched_keywords": ["test"],
        },
        {
            "intent": "fee_enquiry",
            "confidence": -0.1,
            "matched_keywords": ["fee"],
        },
        {
            "intent": "fee_enquiry",
            "confidence": 1.1,
            "matched_keywords": ["fee"],
        },
        {
            "intent": "fee_enquiry",
            "confidence": float("nan"),
            "matched_keywords": ["fee"],
        },
        {
            "intent": "fee_enquiry",
            "confidence": float("inf"),
            "matched_keywords": ["fee"],
        },
        {
            "intent": "fee_enquiry",
            "confidence": 0.0,
            "matched_keywords": ["fee"],
        },
        {
            "intent": "fee_enquiry",
            "confidence": 0.5,
            "matched_keywords": [],
        },
        {
            "intent": "fee_enquiry",
            "confidence": 0.5,
            "matched_keywords": [" "],
        },
        {
            "intent": "unknown",
            "confidence": 0.5,
        },
        {
            "intent": "unknown",
            "confidence": 0.0,
            "matched_keywords": ["unknown"],
        },
    ],
)
def test_invalid_intent_match(payload):

    with pytest.raises(ValidationError):
        IntentMatch(**payload)


def test_matched_keyword_deduplication():

    result = IntentMatch(
        intent="fee_enquiry",
        confidence=0.7,
        matched_keywords=["fee", " fee ", "price"],
    )

    assert result.matched_keywords == [
        "fee",
        "price",
    ]


def test_unknown_intent_match():

    result = IntentMatch(
        intent="unknown",
        confidence=0.0,
    )

    assert result.matched_keywords == []


# --------------------------------------------------
# RESPONSE SCHEMA VALIDATION
# --------------------------------------------------


def make_match(intent, keyword):

    return IntentMatch(
        intent=intent,
        confidence=0.7,
        matched_keywords=[keyword],
    )


def test_duplicate_secondary_intents_rejected():

    primary = make_match("fee_enquiry", "fee")

    secondary = make_match("demo_request", "demo")

    with pytest.raises(ValidationError):

        IntentDetectionResponse(
            primary_intent=primary,
            secondary_intents=[
                secondary,
                secondary,
            ],
        )


def test_primary_cannot_be_secondary():

    match = make_match("fee_enquiry", "fee")

    with pytest.raises(ValidationError):

        IntentDetectionResponse(
            primary_intent=match,
            secondary_intents=[match],
        )


def test_unknown_secondary_rejected():

    with pytest.raises(ValidationError):

        IntentDetectionResponse(
            primary_intent=make_match(
                "fee_enquiry",
                "fee",
            ),
            secondary_intents=[
                IntentMatch(
                    intent="unknown",
                    confidence=0.0,
                )
            ],
        )


def test_unknown_primary_cannot_have_signals():

    with pytest.raises(ValidationError):

        IntentDetectionResponse(
            primary_intent=IntentMatch(
                intent="unknown",
                confidence=0.0,
            ),
            buying_signals=["pricing_interest"],
        )


def test_duplicate_buying_signals_rejected():

    with pytest.raises(ValidationError):

        IntentDetectionResponse(
            primary_intent=make_match(
                "fee_enquiry",
                "fee",
            ),
            buying_signals=[
                "pricing_interest",
                "pricing_interest",
            ],
        )


def test_human_escalation_requires_assistance():

    with pytest.raises(ValidationError):

        IntentDetectionResponse(
            primary_intent=make_match(
                "human_escalation",
                "human agent",
            ),
            requires_human=False,
        )


# --------------------------------------------------
# TEXT NORMALIZATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "content,expected",
    [
        ("HELLO", "hello"),
        ("Hello!!!", "hello"),
        ("  Course   Fee  ", "course fee"),
        ("Course-Fee", "course fee"),
        ("FOLLOW-UP", "follow up"),
        ("ＦＥＥ", "fee"),
        ("Hello 😊", "hello"),
        ("Fee\nDetails", "fee details"),
        ("ఫీజు ఎంత?", "ఫీజు ఎంత"),
        ("फीस कितनी है?", "फीस कितनी है"),
        ("12345", "12345"),
        ("!!!", ""),
        ("Straße", "strasse"),
        ("fee\tprice", "fee price"),
        ("fee/price", "fee price"),
    ],
)
def test_text_normalization(content, expected):

    assert normalize_intent_text(content) == expected


# --------------------------------------------------
# LANGUAGE DETECTION
# --------------------------------------------------


@pytest.mark.parametrize(
    "content,expected",
    [
        ("Hello", "en"),
        ("What is the fee?", "en"),
        ("Book a demo", "en"),
        ("ఫీజు ఎంత", "te"),
        ("నమస్కారం", "te"),
        ("కోర్సు వివరాలు", "te"),
        ("फीस कितनी है", "hi"),
        ("नमस्ते", "hi"),
        ("कोर्स की जानकारी", "hi"),
        ("fees entha", "mixed"),
        ("demo chahiye", "mixed"),
        ("batch eppudu", "mixed"),
        ("Hello ఫీజు", "mixed"),
        ("Hello फीस", "mixed"),
        ("ఫీజు फीस", "mixed"),
        ("12345", "unknown"),
        ("😊", "unknown"),
        ("!!!", "unknown"),
    ],
)
def test_language_detection(content, expected):

    assert detect_intent_language(content) == expected


# --------------------------------------------------
# KEYWORD MATCHING
# --------------------------------------------------


@pytest.mark.parametrize(
    "text,keyword,expected",
    [
        ("course fee", "fee", True),
        ("course fee", "course fee", True),
        ("coffee", "fee", False),
        ("feedback", "fee", False),
        ("discounted", "discount", False),
        ("hello there", "hello", True),
        ("this", "hi", False),
        ("placement support", "placement", True),
        ("call me tomorrow", "call me", True),
        ("", "fee", False),
        ("fee", "", False),
        ("fees entha", "fees entha", True),
        ("ఫీజు ఎంత", "ఫీజు", True),
        ("फीस कितनी है", "फीस", True),
    ],
)
def test_keyword_matching(text, keyword, expected):

    assert contains_intent_keyword(
        text,
        keyword,
    ) is expected


@pytest.mark.parametrize(
    "keyword,expected",
    [
        ("fee", 0.45),
        ("course fee", 0.70),
        ("book a demo", 0.85),
        ("what is the fee", 0.85),
        ("next batch", 0.70),
    ],
)
def test_keyword_weights(keyword, expected):

    assert calculate_keyword_weight(keyword) == expected


def test_longer_keyword_preferred():

    result = find_matched_keywords(
        "what is the course fee",
        ("fee", "course fee"),
    )

    assert result == ["course fee"]


def test_keyword_deduplication():

    result = find_matched_keywords(
        "fee fee fee",
        ("fee", "fee", "fee"),
    )

    assert result == ["fee"]


def test_no_keyword_match():

    assert find_matched_keywords(
        "hello",
        ("fee", "price"),
    ) == []


# --------------------------------------------------
# CONFIDENCE SCORING
# --------------------------------------------------


@pytest.mark.parametrize(
    "keywords,expected",
    [
        ([], 0.0),
        (["fee"], 0.45),
        (["course fee"], 0.70),
        (["book a demo"], 0.85),
        (["fee", "fee"], 0.45),
        (["fee", "course fee"], 0.70),
        (["fee", "price"], 0.53),
        (["course fee", "pricing"], 0.78),
        (
            ["book a demo", "demo class"],
            0.93,
        ),
        (
            [
                "book a demo",
                "price",
                "fee",
                "placement",
                "discount",
            ],
            0.99,
        ),
    ],
)
def test_intent_confidence(keywords, expected):

    assert calculate_intent_confidence(
        keywords
    ) == pytest.approx(expected)


def test_score_single_intent():

    result = score_intent(
        "what is the course fee",
        "fee_enquiry",
    )

    assert result.intent == "fee_enquiry"

    assert result.confidence == 0.70


def test_score_unmatched_intent():

    result = score_intent(
        "hello",
        "fee_enquiry",
    )

    assert result.intent == "unknown"

    assert result.confidence == 0.0


def test_score_multiple_intents():

    result = score_all_intents(
        "What is the course fee? "
        "Can I attend a demo class?"
    )

    intents = [match.intent for match in result]

    assert "fee_enquiry" in intents

    assert "demo_request" in intents


# --------------------------------------------------
# PRIMARY INTENT CLASSIFICATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "content,expected",
    [
        ("What is the fee?", "fee_enquiry"),
        ("Course details", "course_enquiry"),
        ("How to join?", "admission_enquiry"),
        ("When is the next batch?", "schedule_enquiry"),
        ("Book a demo", "demo_request"),
        ("Book an appointment", "appointment_request"),
        ("Call me tomorrow", "follow_up_request"),
        ("Placement assistance", "placement_enquiry"),
        ("Any discount?", "discount_enquiry"),
        ("I am unhappy", "complaint"),
        ("Human agent please", "human_escalation"),
        ("Hello", "greeting"),
        ("What is your address?", "general_enquiry"),
        ("xyz abc", "unknown"),
        ("fees entha", "fee_enquiry"),
        ("demo chahiye", "demo_request"),
        ("ఫీజు ఎంత", "fee_enquiry"),
        ("फीस कितनी है", "fee_enquiry"),
        ("batch eppudu", "schedule_enquiry"),
        ("job milegi", "placement_enquiry"),
        ("discount unda", "discount_enquiry"),
        ("call cheyandi", "follow_up_request"),
        ("refund chahiye", "complaint"),
        ("manager tho matladali", "human_escalation"),
        ("I want to join today", "admission_enquiry"),
    ],
)
def test_primary_intent(content, expected):

    result = detect_intent(content)

    assert result.primary_intent.intent == expected


# --------------------------------------------------
# NEGATION DETECTION
# --------------------------------------------------


@pytest.mark.parametrize(
    "text,keyword,expected",
    [
        ("i want a demo", "demo", False),
        ("i do not want a demo", "demo", True),
        ("i don t want a demo", "demo", True),
        ("not interested in demo", "demo", True),
        ("no need for demo", "demo", True),
        ("no demo but fee", "fee", False),
        ("no demo and fee", "fee", False),
        ("not only demo", "demo", False),
        ("no demo but i want demo", "demo", False),
        ("hello", "demo", False),
    ],
)
def test_keyword_negation(text, keyword, expected):

    assert is_keyword_negated(
        text,
        keyword,
    ) is expected


@pytest.mark.parametrize(
    "content,forbidden",
    [
        ("I do not want a demo", "demo_request"),
        ("No demo but tell me the fee", "demo_request"),
        ("Do not call me", "follow_up_request"),
        ("I do not need a discount", "discount_enquiry"),
        ("No demo. What is the fee?", "demo_request"),
        ("I do not want to join today", "admission_enquiry"),
    ],
)
def test_negated_intents_removed(content, forbidden):

    result = detect_intent(content)

    intents = [
        result.primary_intent.intent,
        *[
            match.intent
            for match in result.secondary_intents
        ],
    ]

    assert forbidden not in intents


def test_positive_occurrence_preserved():

    result = detect_intent(
        "No demo. I want a demo."
    )

    assert result.primary_intent.intent == "demo_request"


def test_complaint_negation_preserved():

    result = detect_intent(
        "I am not satisfied"
    )

    assert result.primary_intent.intent == "complaint"

    assert result.requires_human is True


# --------------------------------------------------
# OVERLAP AND GREETING SUPPRESSION
# --------------------------------------------------


def test_redundant_course_intent_removed():

    result = detect_intent(
        "What is the course fee?"
    )

    assert result.primary_intent.intent == "fee_enquiry"

    assert result.secondary_intents == []


def test_independent_course_intent_preserved():

    result = detect_intent(
        "Tell me course details and the fee"
    )

    intents = [
        result.primary_intent.intent,
        *[
            match.intent
            for match in result.secondary_intents
        ],
    ]

    assert "course_enquiry" in intents

    assert "fee_enquiry" in intents


def test_greeting_with_business_intent():

    result = detect_intent(
        "Hello, what is the fee?"
    )

    assert result.primary_intent.intent == "fee_enquiry"

    assert all(
        match.intent != "greeting"
        for match in result.secondary_intents
    )


def test_standalone_greeting():

    result = detect_intent("Hello")

    assert result.primary_intent.intent == "greeting"


# --------------------------------------------------
# MULTIPLE INTENT CLASSIFICATION
# --------------------------------------------------


def test_primary_secondary_intents():

    result = detect_intent(
        "What is the course fee? "
        "Can I attend a demo class?"
    )

    assert result.primary_intent.intent == "demo_request"

    assert result.primary_intent.confidence == 0.93

    assert len(result.secondary_intents) == 1

    assert result.secondary_intents[0].intent == (
        "fee_enquiry"
    )

    assert result.secondary_intents[0].confidence == 0.70


def test_secondary_intent_limit():

    result = detect_intent(
        "fee demo admission placement discount "
        "next batch call me appointment"
    )

    assert len(result.secondary_intents) == (
        MAX_SECONDARY_INTENTS
    )


def test_secondary_intent_uniqueness():

    result = detect_intent(
        "fee demo admission placement discount "
        "next batch call me appointment"
    )

    intents = [
        result.primary_intent.intent,
        *[
            match.intent
            for match in result.secondary_intents
        ],
    ]

    assert len(intents) == len(set(intents))


# --------------------------------------------------
# UNKNOWN INTENT FALLBACK
# --------------------------------------------------


@pytest.mark.parametrize(
    "content",
    [
        "xyz abc",
        "12345",
        "!!!",
        "😊",
        "random unrelated words",
    ],
)
def test_unknown_intent_fallback(content):

    result = detect_intent(content)

    assert result.primary_intent.intent == "unknown"

    assert result.primary_intent.confidence == 0.0

    assert result.secondary_intents == []

    assert result.buying_signals == []

    assert result.requires_human is False


# --------------------------------------------------
# BUYING SIGNAL CLASSIFICATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "content,expected",
    [
        ("What is the fee?", "pricing_interest"),
        ("Course details", "course_interest"),
        ("How to join?", "admission_interest"),
        ("Book a demo", "demo_interest"),
        ("Book an appointment", "appointment_interest"),
        ("Call me tomorrow", "callback_interest"),
        ("Next batch", "batch_interest"),
        ("Placement assistance", "placement_interest"),
        ("Any discount?", "discount_interest"),
    ],
)
def test_buying_signal_mapping(content, expected):

    result = detect_intent(content)

    assert expected in result.buying_signals


@pytest.mark.parametrize(
    "content",
    [
        "Hello",
        "Good morning",
        "I am unhappy",
        "Human agent please",
        "What is your address?",
        "xyz abc",
        "12345",
    ],
)
def test_non_buying_intents(content):

    assert detect_intent(content).buying_signals == []


@pytest.mark.parametrize(
    "content,forbidden",
    [
        ("I do not want a demo", "demo_interest"),
        ("Do not call me", "callback_interest"),
        (
            "I do not want to join today",
            "immediate_joining",
        ),
        (
            "I do not need a discount",
            "discount_interest",
        ),
        (
            "No demo but tell me the fee",
            "demo_interest",
        ),
    ],
)
def test_negated_buying_signals(content, forbidden):

    result = detect_intent(content)

    assert forbidden not in result.buying_signals


def test_multiple_buying_signals():

    result = detect_intent(
        "What is the course fee? "
        "Can I attend a demo class?"
    )

    assert result.buying_signals == [
        "demo_interest",
        "pricing_interest",
    ]


def test_buying_signal_deduplication():

    result = detect_intent(
        "fee fee fee price pricing"
    )

    assert result.buying_signals == [
        "pricing_interest"
    ]


def test_buying_signal_confidence_threshold():

    match = IntentMatch(
        intent="fee_enquiry",
        confidence=0.20,
        matched_keywords=["fee"],
    )

    assert extract_buying_signals(
        "fee",
        [match],
    ) == []


def test_buying_signal_limit():

    result = detect_intent(
        "course details fee demo admission appointment "
        "call me next batch placement discount join today"
    )

    assert len(result.buying_signals) <= MAX_BUYING_SIGNALS

    assert len(result.buying_signals) == len(
        set(result.buying_signals)
    )


# --------------------------------------------------
# IMMEDIATE JOINING DETECTION
# --------------------------------------------------


@pytest.mark.parametrize(
    "content,expected",
    [
        ("I want to join today", True),
        ("I want to join now", True),
        ("I want to join immediately", True),
        ("I want to join tomorrow", True),
        ("I am ready to join", True),
        ("I want to enroll today", True),
        ("I want to register now", True),
        ("How to join?", False),
        ("What is the fee?", False),
        ("I do not want to join today", False),
        ("I am not ready to join", False),
        ("No demo but I want to join today", True),
        (
            "No need to join today. I want to join today",
            True,
        ),
        ("ippude join avvali", True),
        ("aaj join karna hai", True),
        ("ఈరోజే చేరాలి", True),
        ("आज ही एडमिशन", True),
    ],
)
def test_immediate_joining_detection(content, expected):

    assert detect_immediate_joining(content) is expected


@pytest.mark.parametrize(
    "content",
    [
        "I want to join today",
        "I am ready to join",
        "I want to register now",
        "I want to join immediately",
        "ippude join avvali",
        "aaj join karna hai",
        "ఈరోజే చేరాలి",
        "आज ही एडमिशन",
    ],
)
def test_immediate_joining_enrichment(content):

    result = detect_intent(content)

    assert result.primary_intent.intent == (
        "admission_enquiry"
    )

    assert "admission_interest" in result.buying_signals

    assert "immediate_joining" in result.buying_signals


# --------------------------------------------------
# HUMAN ESCALATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "content,expected",
    [
        ("Human agent please", True),
        ("I am unhappy", True),
        ("I want a refund", True),
        ("What is the fee?", False),
        ("Hello", False),
        ("xyz abc", False),
        (
            "I am unhappy but tell me the course fee",
            True,
        ),
        ("I am not satisfied", True),
        ("Talk to a human", True),
    ],
)
def test_human_escalation(content, expected):

    assert detect_intent(
        content
    ).requires_human is expected


def test_human_escalation_priority():

    result = detect_intent(
        "Human agent please. Book a demo."
    )

    assert result.primary_intent.intent == (
        "human_escalation"
    )

    assert result.requires_human is True


def test_complaint_priority():

    result = detect_intent(
        "I am unhappy. What is the course fee?"
    )

    assert result.primary_intent.intent == "complaint"

    assert result.requires_human is True


def test_empty_matches_require_no_human():

    assert requires_human_assistance([]) is False


# --------------------------------------------------
# LLM ADVISORY CONTEXT
# --------------------------------------------------


@pytest.mark.parametrize(
    "content,expected_text",
    [
        (
            "What is the course fee?",
            "Primary intent: fee_enquiry",
        ),
        (
            "What is the course fee?",
            "Heuristic confidence: 0.70",
        ),
        (
            "What is the course fee?",
            "pricing_interest",
        ),
        (
            "Human agent please",
            "Human assistance recommended: yes",
        ),
        (
            "I am unhappy",
            "Respond empathetically",
        ),
        (
            "xyz abc",
            "Ask a concise clarification question",
        ),
        (
            "I want to join today",
            "interested in joining soon",
        ),
        (
            "fees entha",
            "Detected language: mixed",
        ),
        (
            "Hello",
            "Do not expose internal intent labels",
        ),
        (
            "Book a demo",
            "not consent, payment, enrollment or commitment",
        ),
        (
            "Human agent please",
            "been completed",
        ),
    ],
)
def test_intent_advisory_context(content, expected_text):

    result = detect_intent(content)

    advisory = build_intent_advisory_context(result)

    assert expected_text in advisory


@pytest.mark.parametrize(
    "value",
    [
        None,
        {},
        [],
        "invalid",
        123,
    ],
)
def test_invalid_advisory_context(value):

    with pytest.raises(Exception) as exc_info:

        build_intent_advisory_context(value)

    assert type(exc_info.value).__name__ == (
        "LLMRequestError"
    )


# --------------------------------------------------
# DETERMINISTIC OUTPUT AND SERIALIZATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "content",
    [
        "What is the fee?",
        "Book a demo",
        "I want to join today",
        "Human agent please",
        "fees entha",
        "xyz abc",
    ],
)
def test_deterministic_intent_detection(content):

    first = detect_intent(content)

    second = detect_intent(content)

    assert first == second

    assert first.model_dump_json() == (
        second.model_dump_json()
    )


def test_intent_serialization_round_trip():

    result = detect_intent(
        "What is the fee? I want to join today."
    )

    restored = IntentDetectionResponse.model_validate_json(
        result.model_dump_json()
    )

    assert restored == result


def test_engine_version():

    result = detect_intent("Hello")

    assert result.engine_version == "1.0.0"


def test_intent_keyword_configuration():

    assert len(INTENT_KEYWORDS) == 13

    assert "unknown" not in INTENT_KEYWORDS

    assert all(
        keywords
        for keywords in INTENT_KEYWORDS.values()
    )


def test_buying_signal_configuration():

    assert len(INTENT_BUYING_SIGNALS) == 9

    assert len(
        set(INTENT_BUYING_SIGNALS.values())
    ) == 9


# --------------------------------------------------
# COMPLETE BUSINESS SCENARIOS
# --------------------------------------------------


def test_complete_admission_business_scenario():

    result = detect_intent(
        "Hello, what is the Python course fee? "
        "I want to attend a demo class. "
        "I am ready to join today."
    )

    assert result.primary_intent.intent == (
        "admission_enquiry"
    )

    assert result.buying_signals == [
        "admission_interest",
        "demo_interest",
        "pricing_interest",
        "immediate_joining",
    ]

    assert result.requires_human is False

    advisory = build_intent_advisory_context(result)

    assert "Primary intent: admission_enquiry" in advisory

    assert "immediate_joining" in advisory


def test_complete_complaint_business_scenario():

    result = detect_intent(
        "I am unhappy with the service. "
        "I want to talk to a human."
    )

    assert result.primary_intent.intent == (
        "human_escalation"
    )

    assert result.requires_human is True

    assert result.buying_signals == []

    assert any(
        match.intent == "complaint"
        for match in result.secondary_intents
    )


def test_complete_negated_business_scenario():

    result = detect_intent(
        "No demo but tell me the course fee."
    )

    assert result.primary_intent.intent == "fee_enquiry"

    assert result.buying_signals == [
        "pricing_interest"
    ]

    assert result.requires_human is False
