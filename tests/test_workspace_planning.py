import pytest
from fastapi import HTTPException
from app.api.workspace import parse_leads, admin
from types import SimpleNamespace
from uuid import uuid4


@pytest.mark.parametrize("csv", [
    "", "name,email\n", "name,name\na,b", "name,email\n=cmd,a@example.com",
    "name,email\na,b", "name,phone\na,+12345678\nb,+12345678",
    "name,email\na,a@example.com\nb,A@example.com", "name,phone\nx,+12345678,extra",
    "name,email\n" + "".join(f"a,{i}@example.com\n" for i in range(101)),
])
def test_invalid_csv(csv):
    with pytest.raises(HTTPException) as error:
        parse_leads(csv)
    assert error.value.status_code == 422


def test_unicode_csv():
    row, = parse_leads('\ufeffname,phone,company\nమాయ,+123 456 789,"Demo, Ltd"')
    assert row == dict(name="మాయ", phone="+123456789", company="Demo, Ltd", email=None)


def test_other_workspace():
    with pytest.raises(HTTPException) as error:
        admin(uuid4(), SimpleNamespace(organization_id=uuid4()))
    assert error.value.status_code == 403
