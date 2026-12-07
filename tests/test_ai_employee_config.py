import pytest

from app.models.ai_employee import AIEmployee
from app.services.ai_employee_config import (
    resolve_language_name,
    validate_language_configuration,
    build_employee_system_prompt,
)


def make_configured_employee(**overrides):
    configuration = {
        "name": "Maya",
        "role": "admission counsellor",
        "description": "AI employee for a training institute",
        "language": "te",
        "secondary_language": "en",
        "status": "active",
        "personality": "Friendly and patient",
        "communication_tone": "Natural and conversational",
        "system_prompt": "Help students with admissions.",
        "responsibilities": "Answer enquiries and qualify leads.",
        "behavioral_rules": "Never invent course fees.",
    }

    configuration.update(overrides)

    return AIEmployee(**configuration)


@pytest.mark.parametrize(
    "code, expected",
    [
        ("en", "English"),
        ("te", "Telugu"),
        ("hi", "Hindi"),
        ("ta", "Tamil"),
        (" TE ", "Telugu"),
        ("fr", "fr"),
    ],
)
def test_resolve_language_name(code, expected):
    assert resolve_language_name(code) == expected


def test_resolve_language_rejects_empty_value():
    with pytest.raises(ValueError, match="Language cannot be empty"):
        resolve_language_name("   ")


@pytest.mark.parametrize(
    "primary, secondary",
    [
        ("te", "en"),
        ("en", None),
        ("hi", "ta"),
        ("fr", "de"),
    ],
)
def test_valid_language_configuration(primary, secondary):
    validate_language_configuration(primary, secondary)


@pytest.mark.parametrize(
    "primary, secondary",
    [
        ("te", "te"),
        ("te", "TE"),
        ("te", "Telugu"),
        ("English", "en"),
    ],
)
def test_duplicate_languages_rejected(primary, secondary):
    with pytest.raises(
        ValueError,
        match="Primary and secondary languages must be different",
    ):
        validate_language_configuration(primary, secondary)


@pytest.mark.parametrize(
    "primary, secondary",
    [
        ("e", None),
        ("  ", None),
        ("en", "t"),
        ("en", "   "),
        ("en", "x" * 21),
        ("x" * 21, None),
    ],
)
def test_invalid_language_lengths(primary, secondary):
    with pytest.raises(ValueError, match="2 to 20 characters"):
        validate_language_configuration(primary, secondary)


def test_build_complete_employee_system_prompt():
    employee = make_configured_employee()

    prompt = build_employee_system_prompt(employee)

    assert "# AI Employee Identity" in prompt
    assert "Name: Maya" in prompt
    assert "Role: admission counsellor" in prompt

    assert "# Personality" in prompt
    assert "Friendly and patient" in prompt

    assert "# Communication" in prompt
    assert "Primary language: Telugu" in prompt
    assert "Secondary language: English" in prompt
    assert "Communication tone: Natural and conversational" in prompt

    assert "# Business Context" in prompt
    assert "AI employee for a training institute" in prompt

    assert "# Responsibilities" in prompt
    assert "Answer enquiries and qualify leads." in prompt

    assert "# Employee Instructions" in prompt
    assert "Help students with admissions." in prompt

    assert "# Business Behavioural Rules" in prompt
    assert "Never invent course fees." in prompt

    assert "# Mandatory Platform Rules" in prompt


def test_prompt_uses_default_communication_tone():
    employee = make_configured_employee(
        communication_tone=None,
    )

    prompt = build_employee_system_prompt(employee)

    assert "Communication tone: Professional and helpful" in prompt


def test_prompt_handles_blank_communication_tone():
    employee = make_configured_employee(
        communication_tone="   ",
    )

    prompt = build_employee_system_prompt(employee)

    assert "Communication tone: Professional and helpful" in prompt


def test_prompt_without_optional_configuration():
    employee = make_configured_employee(
        description=None,
        secondary_language=None,
        communication_tone=None,
        behavioral_rules=None,
    )

    prompt = build_employee_system_prompt(employee)

    assert "Primary language: Telugu" in prompt
    assert "Secondary language:" not in prompt
    assert "# Business Context" not in prompt
    assert "# Business Behavioural Rules" not in prompt
    assert "# Mandatory Platform Rules" in prompt


def test_prompt_does_not_repeat_duplicate_language():
    employee = make_configured_employee(
        language="te",
        secondary_language="Telugu",
    )

    prompt = build_employee_system_prompt(employee)

    assert "Primary language: Telugu" in prompt
    assert "Secondary language:" not in prompt


@pytest.mark.parametrize(
    "field",
    [
        "name",
        "role",
        "language",
        "personality",
        "system_prompt",
        "responsibilities",
    ],
)
def test_prompt_rejects_missing_required_configuration(field):
    employee = make_configured_employee(
        **{field: None}
    )

    with pytest.raises(ValueError, match=field):
        build_employee_system_prompt(employee)


def test_prompt_rejects_whitespace_required_configuration():
    employee = make_configured_employee(
        system_prompt="   ",
    )

    with pytest.raises(ValueError, match="system_prompt"):
        build_employee_system_prompt(employee)


def test_prompt_contains_mandatory_platform_rules():
    employee = make_configured_employee()

    prompt = build_employee_system_prompt(employee)

    assert "Never invent business information" in prompt
    assert "Protect customer privacy" in prompt
    assert "Ask for clarification" in prompt
    assert "Escalate requests" in prompt
    assert "unless its execution has been confirmed" in prompt
    assert "mandatory platform rules" in prompt


def test_prompt_generation_is_deterministic():
    employee = make_configured_employee()

    first_prompt = build_employee_system_prompt(employee)
    second_prompt = build_employee_system_prompt(employee)

    assert first_prompt == second_prompt