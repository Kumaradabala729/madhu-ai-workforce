
from sqlalchemy import DateTime

from app.models.follow_up import FollowUp


def test_follow_up_table_name():
    assert FollowUp.__tablename__ == "follow_ups"


def test_follow_up_has_all_expected_columns():
    expected_columns = {
        "id",
        "organization_id",
        "lead_id",
        "assigned_to",
        "title",
        "description",
        "follow_up_type",
        "status",
        "due_at",
        "completed_at",
        "created_at",
        "updated_at",
    }

    actual_columns = set(FollowUp.__table__.columns.keys())

    assert actual_columns == expected_columns


def test_follow_up_required_fields_are_not_nullable():
    required_fields = [
        "id",
        "organization_id",
        "lead_id",
        "title",
        "follow_up_type",
        "status",
        "due_at",
        "created_at",
        "updated_at",
    ]

    for field in required_fields:
        assert FollowUp.__table__.columns[field].nullable is False


def test_follow_up_optional_fields_are_nullable():
    optional_fields = [
        "assigned_to",
        "description",
        "completed_at",
    ]

    for field in optional_fields:
        assert FollowUp.__table__.columns[field].nullable is True


def test_follow_up_default_values():
    assert FollowUp.__table__.columns["follow_up_type"].default.arg == "task"
    assert FollowUp.__table__.columns["status"].default.arg == "pending"


def test_follow_up_date_fields_use_timezone():
    date_fields = [
        "due_at",
        "completed_at",
        "created_at",
        "updated_at",
    ]

    for field in date_fields:
        column_type = FollowUp.__table__.columns[field].type
        assert isinstance(column_type, DateTime)
        assert column_type.timezone is True


def test_follow_up_foreign_keys():
    foreign_keys = {
        (fk.parent.name, fk.target_fullname, fk.ondelete)
        for fk in FollowUp.__table__.foreign_keys
    }

    assert (
        "organization_id",
        "organizations.id",
        "CASCADE",
    ) in foreign_keys

    assert (
        "lead_id",
        "leads.id",
        "CASCADE",
    ) in foreign_keys

    assert (
        "assigned_to",
        "users.id",
        "SET NULL",
    ) in foreign_keys


def test_follow_up_indexes():
    index_names = {
        index.name for index in FollowUp.__table__.indexes
    }

    assert "ix_follow_up_org_lead_due" in index_names
    assert "ix_follow_up_org_status_due" in index_names
    assert "ix_follow_ups_assigned_to" in index_names
    assert "ix_follow_ups_lead_id" in index_names
    assert "ix_follow_ups_organization_id" in index_names
