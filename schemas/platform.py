from typing import Any
from pydantic import BaseModel, Field


class OrganizationPayload(BaseModel):
    name: str = Field(min_length=1, max_length=120)

class RolePayload(BaseModel):
    role: str
    organization_id: int | None = None

class InterviewTemplatePayload(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    role_name: str = Field(min_length=1, max_length=120)
    difficulty: str = "medium"
    question_count: int = Field(default=8, ge=1, le=20)
    dimensions: list[dict[str, Any]] = Field(default_factory=list)
    rubric: dict[str, Any] = Field(default_factory=dict)

class QuestionBankPayload(BaseModel):
    role_name: str = Field(min_length=1, max_length=120)
    dimension: str = Field(min_length=1, max_length=120)
    difficulty: str = "medium"
    question_text: str = Field(min_length=1)
    reference_answer: str = ""

class PromptVersionPayload(BaseModel):
    prompt_key: str = Field(min_length=1, max_length=100)
    version: str = Field(min_length=1, max_length=40)
    content: str = Field(min_length=1)
    is_active: bool = False
