from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class AIEmployeeCreateRequest(BaseModel):
    voice_preference: Optional[Literal["kavitha", "unassigned"]] = None
    name: str = Field(min_length=1, max_length=100)
    role: str = Field(default="sales", min_length=1, max_length=50)
    description: Optional[str] = None
    language: str = Field(default="en", min_length=2, max_length=20)

    # AI Employee configuration
    personality: Optional[str] = Field(default=None, max_length=100)
    system_prompt: Optional[str] = None
    responsibilities: Optional[str] = None

    # Communication and behavioural configuration
    communication_tone: Optional[str] = Field(
        default=None,
        max_length=100,
    )

    secondary_language: Optional[str] = Field(
        default=None,
        min_length=2,
        max_length=20,
    )

    behavioral_rules: Optional[str] = Field(
        default=None,
        max_length=10000,
    )


class AIEmployeeUpdateRequest(BaseModel):
    voice_preference: Optional[Literal["kavitha", "unassigned"]] = None
    name: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=100,
    )

    role: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=50,
    )

    description: Optional[str] = None

    language: Optional[str] = Field(
        default=None,
        min_length=2,
        max_length=20,
    )

    status: Optional[str] = None

    # AI Employee configuration
    personality: Optional[str] = Field(default=None, max_length=100)
    system_prompt: Optional[str] = None
    responsibilities: Optional[str] = None

    # Communication and behavioural configuration
    communication_tone: Optional[str] = Field(
        default=None,
        max_length=100,
    )

    secondary_language: Optional[str] = Field(
        default=None,
        min_length=2,
        max_length=20,
    )

    behavioral_rules: Optional[str] = Field(
        default=None,
        max_length=10000,
    )


class AIEmployeeResponse(BaseModel):
    id: str
    organization_id: str
    name: str
    role: str
    description: Optional[str]
    language: str
    status: str

    # AI Employee configuration
    personality: Optional[str]
    system_prompt: Optional[str]
    responsibilities: Optional[str]

    # Communication and behavioural configuration
    communication_tone: Optional[str] = None
    secondary_language: Optional[str] = None
    behavioral_rules: Optional[str] = None

    model_config = ConfigDict(from_attributes=True)
