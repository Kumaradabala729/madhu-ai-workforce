from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


KnowledgeCategory = Literal[
    "course",
    "fees",
    "admission",
    "schedule",
    "faq",
    "policy",
    "contact",
    "general",
]


KnowledgeStatus = Literal[
    "draft",
    "active",
    "archived",
]


class KnowledgeEntryCreateRequest(BaseModel):
    title: str = Field(
        min_length=1,
        max_length=200,
    )

    category: KnowledgeCategory = "general"

    content: str = Field(
        min_length=1,
        max_length=50000,
    )

    language: str = Field(
        default="en",
        min_length=2,
        max_length=20,
    )

    source: Optional[str] = Field(
        default=None,
        max_length=255,
    )


class KnowledgeEntryUpdateRequest(BaseModel):
    title: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=200,
    )

    category: Optional[KnowledgeCategory] = None

    content: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=50000,
    )

    language: Optional[str] = Field(
        default=None,
        min_length=2,
        max_length=20,
    )

    source: Optional[str] = Field(
        default=None,
        max_length=255,
    )


class KnowledgeEntryResponse(BaseModel):
    id: str
    organization_id: str
    title: str
    category: KnowledgeCategory
    content: str
    language: str
    source: Optional[str]
    status: KnowledgeStatus
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)