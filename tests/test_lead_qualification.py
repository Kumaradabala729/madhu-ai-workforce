
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from pydantic import ValidationError
from sqlalchemy.dialects import postgresql

from app.schemas.intent import (
    IntentDetectionResponse,
    IntentMatch,
)

from app.schemas.lead_qualification import (
    LeadQualificationRequest,
    LeadQualificationResponse,
    QualificationLeadProfile,
    QualificationConversationContext,
)

from app.services.intent_detection import detect_intent

from app.services.lead_qualification import (
    BUYING_SIGNAL_WEIGHTS,
    calculate_buying_signal_score,
    calculate_lead_profile_score,
    calculate_conversation_engagement_score,
    classify_qualification_score,
    qualify_lead,
)

from app.services.conversation_engine import (
    count_customer_messages,
    qualify_conversation_message,
    ConversationHistoryError,
    ConversationValidationError,
)


# --------------------------------------------------
# FIXTURES
# --------------------------------------------------


@pytest.fixture
def high_interest_intent():

    return detect_intent(
        "Hello, what is the Python course fee? "
        "I want to attend a demo class. "
        "I am ready to join today."
    )


@pytest.fixture
def fee_intent():

    return detect_intent(
        "What is the Python course fee?"
    )


@pytest.fixture
def identifiers():

    return uuid4(), uuid4(), uuid4()


def make_db(count):

    db = MagicMock()

    db.execute.return_value.scalar_one.return_value = count

    return db


# --------------------------------------------------
# CLASSIFICATION BOUNDARIES
# --------------------------------------------------


@pytest.mark.parametrize("score", range(101))
def test_qualification_category(score):

    expected = (
        "hot" if score >= 70
        else "warm" if score >= 40
        else "cold"
    )

    assert classify_qualification_score(score) == expected


@pytest.mark.parametrize(
    "score",
    [-1, 101, True, False, 5.0, "70", None],
)
def test_invalid_qualification_score(score):

    with pytest.raises(ValueError):

        classify_qualification_score(score)


# --------------------------------------------------
# BUYING SIGNAL SCORING
# --------------------------------------------------


@pytest.mark.parametrize(
    "signal,expected",
    [
        ("immediate_joining", 25),
        ("admission_interest", 20),
        ("appointment_interest", 15),
        ("demo_interest", 15),
        ("callback_interest", 10),
        ("pricing_interest", 10),
        ("course_interest", 8),
        ("batch_interest", 8),
        ("placement_interest", 5),
        ("discount_interest", 5),
    ],
)
def test_individual_buying_signal(signal, expected):

    score, reasons = calculate_buying_signal_score(
        [signal]
    )

    assert score == expected

    assert len(reasons) == 1

    assert reasons[0].code == signal

    assert reasons[0].points == expected


def test_buying_signal_cap():

    score, reasons = calculate_buying_signal_score(
        list(BUYING_SIGNAL_WEIGHTS)
    )

    assert score == 70

    assert sum(
        reason.points for reason in reasons
    ) == 70


def test_duplicate_buying_signals():

    score, reasons = calculate_buying_signal_score(
        [
            "pricing_interest",
            "pricing_interest",
            "pricing_interest",
        ]
    )

    assert score == 10

    assert len(reasons) == 1


def test_empty_buying_signals():

    assert calculate_buying_signal_score([]) == (0, [])


@pytest.mark.parametrize(
    "signals",
    [
        ["unsupported"],
        [None],
        [123],
        "pricing_interest",
        None,
    ],
)
def test_invalid_buying_signals(signals):

    with pytest.raises(ValueError):

        calculate_buying_signal_score(signals)


# --------------------------------------------------
# CONTACT SCORING
# --------------------------------------------------


@pytest.mark.parametrize(
    "email,phone,expected",
    [
        (False, False, 0),
        (True, False, 5),
        (False, True, 5),
        (True, True, 10),
    ],
)
def test_contact_score(email, phone, expected):

    profile = QualificationLeadProfile(
        email_available=email,
        phone_available=phone,
    )

    score, reasons = calculate_lead_profile_score(
        profile
    )

    assert score == expected

    assert sum(
        reason.points for reason in reasons
    ) == expected


def test_missing_lead_profile():

    assert calculate_lead_profile_score(None) == (0, [])


# --------------------------------------------------
# CONVERSATION ENGAGEMENT
# --------------------------------------------------


@pytest.mark.parametrize(
    "count,expected",
    [
        (1, 0),
        (2, 2),
        (3, 4),
        (4, 6),
        (5, 8),
        (6, 10),
        (7, 10),
        (100, 10),
        (10000, 10),
    ],
)
def test_engagement_score(count, expected):

    context = QualificationConversationContext(
        customer_message_count=count
    )

    score, reasons = (
        calculate_conversation_engagement_score(
            context
        )
    )

    assert score == expected

    assert sum(
        reason.points for reason in reasons
    ) == expected


@pytest.mark.parametrize(
    "count",
    [0, -1, 10001, True, False, "5", 5.0],
)
def test_invalid_engagement_context(count):

    with pytest.raises(ValidationError):

        QualificationConversationContext(
            customer_message_count=count
        )


# --------------------------------------------------
# COMPLETE QUALIFICATION RESPONSES
# --------------------------------------------------


def test_cold_lead(fee_intent):

    result = qualify_lead(
        LeadQualificationRequest(
            intent_detection=fee_intent
        )
    )

    assert result.score == 17

    assert result.category == "cold"

    assert result.priority == "low"

    assert result.recommended_action == (
        "provide_information"
    )


def test_hot_lead_with_profile(high_interest_intent):

    result = qualify_lead(
        LeadQualificationRequest(
            intent_detection=high_interest_intent,
            lead_profile=QualificationLeadProfile(
                email_available=True,
                phone_available=True,
                status="contacted",
            ),
            conversation_context=(
                QualificationConversationContext(
                    customer_message_count=6
                )
            ),
        )
    )

    assert result.score == 99

    assert result.category == "hot"

    assert result.priority == "high"

    assert result.recommended_action == (
        "prioritize_admission"
    )

    assert result.lead_profile_available is True

    assert result.lead_status == "contacted"

    assert result.score_breakdown.contact_score == 10


def test_unlinked_hot_lead(high_interest_intent):

    result = qualify_lead(
        LeadQualificationRequest(
            intent_detection=high_interest_intent
        )
    )

    assert result.score == 79

    assert result.category == "hot"

    assert result.lead_profile_available is False

    assert result.lead_status is None

    assert result.score_breakdown.contact_score == 0


def test_qualification_deterministic(high_interest_intent):

    request = LeadQualificationRequest(
        intent_detection=high_interest_intent
    )

    assert qualify_lead(request) == qualify_lead(request)


def test_qualification_reason_consistency(
    high_interest_intent,
):

    result = qualify_lead(
        LeadQualificationRequest(
            intent_detection=high_interest_intent
        )
    )

    assert sum(
        reason.points for reason in result.reasons
    ) == result.score

    codes = [
        reason.code for reason in result.reasons
    ]

    assert len(codes) == len(set(codes))

    assert "recommended_action" in codes


def test_qualification_json_round_trip(
    high_interest_intent,
):

    result = qualify_lead(
        LeadQualificationRequest(
            intent_detection=high_interest_intent
        )
    )

    restored = LeadQualificationResponse.model_validate_json(
        result.model_dump_json()
    )

    assert restored == result


# --------------------------------------------------
# CRM STATUS RESTRICTIONS
# --------------------------------------------------


@pytest.mark.parametrize(
    "status",
    ["converted", "lost"],
)
def test_terminal_crm_status(
    status,
    high_interest_intent,
):

    result = qualify_lead(
        LeadQualificationRequest(
            intent_detection=high_interest_intent,
            lead_profile=QualificationLeadProfile(
                status=status
            ),
        )
    )

    assert result.category == "hot"

    assert result.priority == "low"

    assert result.recommended_action == (
        "no_sales_follow_up"
    )

    assert result.lead_status == status


# --------------------------------------------------
# HUMAN ASSISTANCE OVERRIDE
# --------------------------------------------------


@pytest.mark.parametrize(
    "status",
    [
        "new",
        "contacted",
        "qualified",
        "converted",
        "lost",
    ],
)
def test_human_assistance_override(status):

    intent = IntentDetectionResponse(
        primary_intent=IntentMatch(
            intent="complaint",
            confidence=0.95,
            matched_keywords=["refund"],
        ),
        requires_human=True,
    )

    result = qualify_lead(
        LeadQualificationRequest(
            intent_detection=intent,
            lead_profile=QualificationLeadProfile(
                status=status
            ),
        )
    )

    assert result.requires_human is True

    assert result.priority == "urgent"

    assert result.recommended_action == (
        "recommend_human_assistance"
    )


# --------------------------------------------------
# CUSTOMER MESSAGE COUNT
# --------------------------------------------------


@pytest.mark.parametrize(
    "count",
    [0, 1, 5, 100, 10000, 100000],
)
def test_customer_message_count(count, identifiers):

    db = make_db(count)

    assert count_customer_messages(
        db,
        *identifiers,
    ) == count

    db.execute.assert_called_once()


@pytest.mark.parametrize(
    "count",
    [-1, True, False, None, "5", 5.0],
)
def test_invalid_database_count(count, identifiers):

    with pytest.raises(ConversationHistoryError):

        count_customer_messages(
            make_db(count),
            *identifiers,
        )


@pytest.mark.parametrize("position", [0, 1, 2])
def test_invalid_count_identifier(
    position,
    identifiers,
):

    values = list(identifiers)

    values[position] = "invalid"

    db = make_db(0)

    with pytest.raises(ConversationValidationError):

        count_customer_messages(
            db,
            *values,
        )

    db.execute.assert_not_called()


def test_customer_count_query_scope(identifiers):

    organization_id, employee_id, conversation_id = (
        identifiers
    )

    db = make_db(5)

    count_customer_messages(
        db,
        *identifiers,
    )

    statement = db.execute.call_args.args[0]

    sql = str(
        statement.compile(
            dialect=postgresql.dialect(),
            compile_kwargs={
                "literal_binds": True
            },
        )
    )

    assert "conversations.organization_id" in sql

    assert "conversations.ai_employee_id" in sql

    assert "conversations.id" in sql

    assert str(organization_id) in sql

    assert str(employee_id) in sql

    assert str(conversation_id) in sql

    assert "messages.role = 'user'" in sql

    assert "count(messages.id)" in sql.lower()

    assert "LIMIT" not in sql.upper()


# --------------------------------------------------
# CONVERSATION QUALIFICATION INTEGRATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "previous,count,engagement",
    [
        (0, 1, 0),
        (1, 2, 2),
        (2, 3, 4),
        (3, 4, 6),
        (4, 5, 8),
        (5, 6, 10),
        (100, 101, 10),
        (9999, 10000, 10),
        (10000, 10000, 10),
        (100000, 10000, 10),
    ],
)
def test_conversation_qualification(
    previous,
    count,
    engagement,
    identifiers,
    high_interest_intent,
):

    result = qualify_conversation_message(
        make_db(previous),
        *identifiers,
        high_interest_intent,
    )

    assert result.customer_message_count == count

    assert (
        result.score_breakdown.engagement_score
        == engagement
    )

    assert result.score == 79 + engagement

    assert result.lead_profile_available is False

    assert result.score_breakdown.contact_score == 0


def test_conversation_qualification_read_only(
    identifiers,
    high_interest_intent,
):

    db = make_db(5)

    result = qualify_conversation_message(
        db,
        *identifiers,
        high_interest_intent,
    )

    assert result.score == 89

    db.commit.assert_not_called()

    db.flush.assert_not_called()

    db.add.assert_not_called()

    db.add_all.assert_not_called()

# --------------------------------------------------
# QUALIFICATION RESPONSE SCHEMA INTEGRITY
# --------------------------------------------------


@pytest.mark.parametrize(
    "changes",
    [
        {"score": 101},
        {"score": -1},
        {"score": True},
        {"score": "79"},
        {"score": 78},
        {"category": "cold"},
        {"category": "warm"},
        {"priority": "low"},
        {"priority": "medium"},
        {"priority": "urgent"},
        {"recommended_action": "provide_information"},
        {"recommended_action": "no_sales_follow_up"},
        {"recommended_action": "recommend_human_assistance"},
        {"engine_version": "2.0.0"},
        {"customer_message_count": 0},
        {"customer_message_count": 10001},
        {"customer_message_count": True},
        {"lead_status": "qualified"},
        {"lead_profile_available": True},
        {"requires_human": True},
        {"unexpected_field": "invalid"},
        {"buying_signals": []},
        {
            "buying_signals": [
                "pricing_interest",
                "pricing_interest",
            ]
        },
        {"primary_intent": "unknown"},
        {"reasons": []},
    ],
)
def test_qualification_response_rejects_invalid_changes(
    high_interest_intent,
    changes,
):

    result = qualify_lead(
        LeadQualificationRequest(
            intent_detection=high_interest_intent
        )
    )

    data = result.model_dump()

    data.update(changes)

    with pytest.raises(ValidationError):

        LeadQualificationResponse.model_validate(data)


def test_qualification_rejects_duplicate_reason_codes(
    high_interest_intent,
):

    result = qualify_lead(
        LeadQualificationRequest(
            intent_detection=high_interest_intent
        )
    )

    data = result.model_dump()

    data["reasons"].append(
        data["reasons"][0].copy()
    )

    with pytest.raises(ValidationError):

        LeadQualificationResponse.model_validate(data)


def test_qualification_rejects_modified_reason_points(
    high_interest_intent,
):

    result = qualify_lead(
        LeadQualificationRequest(
            intent_detection=high_interest_intent
        )
    )

    data = result.model_dump()

    data["reasons"][0]["points"] += 1

    with pytest.raises(ValidationError):

        LeadQualificationResponse.model_validate(data)


def test_qualification_rejects_advisory_points(
    high_interest_intent,
):

    result = qualify_lead(
        LeadQualificationRequest(
            intent_detection=high_interest_intent
        )
    )

    data = result.model_dump()

    for reason in data["reasons"]:

        if reason["component"] == "advisory":

            reason["points"] = 1

            break

    with pytest.raises(ValidationError):

        LeadQualificationResponse.model_validate(data)


def test_qualification_rejects_modified_breakdown(
    high_interest_intent,
):

    result = qualify_lead(
        LeadQualificationRequest(
            intent_detection=high_interest_intent
        )
    )

    data = result.model_dump()

    data["score_breakdown"]["buying_signal_score"] = 69

    with pytest.raises(ValidationError):

        LeadQualificationResponse.model_validate(data)


def test_qualification_rejects_engagement_count_mismatch(
    high_interest_intent,
):

    result = qualify_lead(
        LeadQualificationRequest(
            intent_detection=high_interest_intent,
            conversation_context=(
                QualificationConversationContext(
                    customer_message_count=6
                )
            ),
        )
    )

    data = result.model_dump()

    data["customer_message_count"] = 1

    with pytest.raises(ValidationError):

        LeadQualificationResponse.model_validate(data)


def test_qualification_rejects_missing_contact_profile(
    high_interest_intent,
):

    result = qualify_lead(
        LeadQualificationRequest(
            intent_detection=high_interest_intent,
            lead_profile=QualificationLeadProfile(
                email_available=True,
                phone_available=True,
            ),
        )
    )

    data = result.model_dump()

    data["lead_profile_available"] = False

    data["lead_status"] = None

    with pytest.raises(ValidationError):

        LeadQualificationResponse.model_validate(data)


def test_qualification_rejects_invalid_terminal_action(
    high_interest_intent,
):

    result = qualify_lead(
        LeadQualificationRequest(
            intent_detection=high_interest_intent,
            lead_profile=QualificationLeadProfile(
                status="converted"
            ),
        )
    )

    data = result.model_dump()

    data["recommended_action"] = "prioritize_admission"

    with pytest.raises(ValidationError):

        LeadQualificationResponse.model_validate(data)


def test_qualification_rejects_missing_human_priority():

    intent = IntentDetectionResponse(
        primary_intent=IntentMatch(
            intent="complaint",
            confidence=0.95,
            matched_keywords=["refund"],
        ),
        requires_human=True,
    )

    result = qualify_lead(
        LeadQualificationRequest(
            intent_detection=intent
        )
    )

    data = result.model_dump()

    data["priority"] = "low"

    with pytest.raises(ValidationError):

        LeadQualificationResponse.model_validate(data)
