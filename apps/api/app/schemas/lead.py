
from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


LeadStatus = Literal[
    "new",
    "contacted",
    "qualified",
    "converted",
    "lost",
]


class LeadCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=150)
    email: Optional[str] = Field(default=None, max_length=255)
    phone: Optional[str] = Field(default=None, max_length=30)
    company: Optional[str] = Field(default=None, max_length=150)
    status: LeadStatus = "new"
    source: str = Field(default="manual", min_length=1, max_length=30)
    notes: Optional[str] = None
    assigned_to: Optional[str] = None


class LeadUpdateRequest(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=150)
    email: Optional[str] = Field(default=None, max_length=255)
    phone: Optional[str] = Field(default=None, max_length=30)
    company: Optional[str] = Field(default=None, max_length=150)
    status: Optional[LeadStatus] = None
    source: Optional[str] = Field(default=None, min_length=1, max_length=30)
    notes: Optional[str] = None
    assigned_to: Optional[str] = None


class LeadResponse(BaseModel):
    id: str
    organization_id: str
    assigned_to: Optional[str]
    name: str
    email: Optional[str]
    phone: Optional[str]
    company: Optional[str]
    status: str
    source: str
    notes: Optional[str]
    score: int
    score_category: str
    score_reasons: list[str]
    score_calculated_at: datetime
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)
