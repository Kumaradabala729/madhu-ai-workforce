def calculate_lead_score(
    *,
    email,
    phone,
    company,
    status,
):
    """
    Calculate an explainable lead score from 0 to 100.

    Contact details contribute up to 40 points.
    Lead status contributes up to 60 points.
    """
    score = 0
    reasons = []

    if email and email.strip():
        score += 15
        reasons.append("Email available (+15)")

    if phone and phone.strip():
        score += 15
        reasons.append("Phone available (+15)")

    if company and company.strip():
        score += 10
        reasons.append("Company available (+10)")

    status_points = {
        "new": 0,
        "contacted": 15,
        "qualified": 30,
        "converted": 60,
        "lost": 0,
    }

    points = status_points.get(status, 0)

    if points:
        score += points
        reasons.append(
            f"Lead status is {status} (+{points})"
        )

    if score >= 70:
        category = "hot"
    elif score >= 40:
        category = "warm"
    else:
        category = "cold"

    return {
        "score": min(score, 100),
        "category": category,
        "reasons": reasons,
    }