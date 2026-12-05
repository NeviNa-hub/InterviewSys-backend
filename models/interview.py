"""面试任务、问答与报告归档。"""
from __future__ import annotations
from datetime import datetime
from typing import Any
from sqlalchemy import DateTime, Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column
from models.base import Base


class LegacyInterviewRecord(Base):
    """旧版面试归档兼容记录。"""
    """Compatibility table used by the existing history/report API."""

    __tablename__ = "legacy_interview_records"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("platform_users.id"), index=True)
    role_name: Mapped[str] = mapped_column(String(120))
    resume_filename: Mapped[str] = mapped_column(String(255), default="")
    score: Mapped[int] = mapped_column(Integer, default=0)
    report_text: Mapped[str] = mapped_column(Text)
    report_file: Mapped[str] = mapped_column(String(500), default="")
    history_json: Mapped[str] = mapped_column(Text, default="[]")
    interview_state_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class InterviewTask(Base):
    """面试任务与执行状态。"""
    __tablename__ = "interview_tasks"

    id: Mapped[int] = mapped_column(primary_key=True)
    candidate_user_id: Mapped[int] = mapped_column(ForeignKey("platform_users.id"), index=True)
    interviewer_user_id: Mapped[int | None] = mapped_column(ForeignKey("platform_users.id"), nullable=True, index=True)
    organization_id: Mapped[int | None] = mapped_column(ForeignKey("organizations.id"), nullable=True, index=True)
    conversation_id: Mapped[str | None] = mapped_column(ForeignKey("conversations.id"), nullable=True, index=True)
    role_name: Mapped[str] = mapped_column(String(120))
    status: Mapped[str] = mapped_column(String(30), default="pending", index=True)
    score: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class InterviewQuestion(Base):
    """面试问题与引用证据。"""
    __tablename__ = "interview_questions"

    id: Mapped[int] = mapped_column(primary_key=True)
    task_id: Mapped[int] = mapped_column(ForeignKey("interview_tasks.id"), index=True)
    sequence: Mapped[int] = mapped_column(Integer)
    dimension: Mapped[str] = mapped_column(String(120), default="")
    question_text: Mapped[str] = mapped_column(Text)
    evidence_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)


class InterviewAnswer(Base):
    """候选人回答及评估结果。"""
    __tablename__ = "interview_answers"

    id: Mapped[int] = mapped_column(primary_key=True)
    question_id: Mapped[int] = mapped_column(ForeignKey("interview_questions.id"), index=True)
    answer_text: Mapped[str] = mapped_column(Text)
    score: Mapped[float] = mapped_column(Float, default=0.0)
    evaluation_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)


class InterviewReport(Base):
    """面试报告与综合评分。"""
    __tablename__ = "interview_reports"

    id: Mapped[int] = mapped_column(primary_key=True)
    task_id: Mapped[int] = mapped_column(ForeignKey("interview_tasks.id"), unique=True, index=True)
    report_text: Mapped[str] = mapped_column(Text)
    report_file: Mapped[str] = mapped_column(String(500), default="")
    citations_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
