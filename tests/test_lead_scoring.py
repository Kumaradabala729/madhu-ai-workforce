import pytest

from app.services.lead_scoring import calculate_lead_score


@pytest.mark.parametrize(
    "email,phone,company,status,expected_score,expected_category",
    [
        (None, None, None, "new", 0, "cold"),
        ("kumar@example.com", None, None, "new", 15, "cold"),
        ("kumar@example.com", "9876543210", None, "new", 30, "cold"),
        ("kumar@example.com", "9876543210", "MADHU", "new", 40, "warm"),
        ("kumar@example.com", "9876543210", "MADHU", "contacted", 55, "warm"),
        ("kumar@example.com", "9876543210", "MADHU", "qualified", 70, "hot"),
        ("kumar@example.com", "9876543210", "MADHU", "converted", 100, "hot"),
        (None, None, None, "lost", 0, "cold"),
    ],
)
def test_calculate_lead_score(
    email,
    phone,
    company,
    status,
    expected_score,
    expected_category,
):
    result = calculate_lead_score(
        email=email,
        phone=phone,
        company=company,
        status=status,
    )

    assert result["score"] == expected_score
    assert result["category"] == expected_category
    assert isinstance(result["reasons"], list)


def test_score_reasons_explain_awarded_points():
    result = calculate_lead_score(
        email="kumar@example.com",
        phone="9876543210",
        company="MADHU",
        status="qualified",
    )

    assert result["score"] == 70
    assert result["reasons"] == [
        "Email available (+15)",
        "Phone available (+15)",
        "Company available (+10)",
        "Lead status is qualified (+30)",
    ]


def test_blank_contact_details_do_not_receive_points():
    result = calculate_lead_score(
        email=" ",
        phone="",
        company=None,
        status="new",
    )

    assert result["score"] == 0
    assert result["category"] == "cold"
    assert result["reasons"] == []