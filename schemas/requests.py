from pydantic import BaseModel
from pydantic import Field


class RegisterPayload(BaseModel):
    display_name: str = Field(min_length=1, max_length=60)
    email: str
    password: str = Field(min_length=6, max_length=120)


class LoginPayload(BaseModel):
    email: str
    password: str = Field(min_length=6, max_length=120)


class LangSmithConfigPayload(BaseModel):
    enabled: bool = False
    api_key: str = ""
    project: str = "interview-coach-debug"


class CandidatePayload(BaseModel):
    user_id: str = ""


class QaMessagePayload(BaseModel):
    user_id: str = ""
    message: str = ""
    action: str = "send"
    partial_reply: str = ""


class InterviewStartPayload(BaseModel):
    user_id: str = ""
    role: str
    theme_mode: str = ""


class InterviewMessagePayload(BaseModel):
    user_id: str = ""
    message: str = ""
    action: str = "send"
    partial_reply: str = ""


class GenerateReportPayload(BaseModel):
    user_id: str = ""


class NamedWorkspacePayload(BaseModel):
    name: str = Field(min_length=1, max_length=80)


class ProjectWorkspacePayload(NamedWorkspacePayload):
    # None 表示旧客户端没有提交该字段，更新项目时保留原值。
    role_name: str | None = Field(default=None, max_length=120)
    company: str | None = Field(default=None, max_length=120)
    city: str | None = Field(default=None, max_length=80)
    jd_text: str | None = Field(default=None, max_length=20000)
    # 项目所属空间类型，只在创建时生效；旧客户端缺省时按岗位信息推断。
    mode: str | None = Field(default=None, max_length=16)


class ResumeClearPayload(CandidatePayload):
    scope: str = "conversation"


class WorkspacePreferencePayload(BaseModel):
    completed: bool = True


class ThemePreferencePayload(BaseModel):
    theme_mode: str = ""
