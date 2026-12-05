"""加载所有业务模型，统一注册数据库迁移所需的表。"""
from models.base import Base
from models.auth import Organization, PlatformUser, UserSession
from models.workspace import WorkspaceSnapshot, WorkspaceProject, Conversation, Message, ResumeRecord
from models.interview import LegacyInterviewRecord, InterviewTask, InterviewQuestion, InterviewAnswer, InterviewReport
from models.knowledge import KnowledgeFolder, KnowledgeDocument
from models.configuration import InterviewTemplate, QuestionBankItem, PromptVersion
from models.observability import AgentRun, AgentRunEvent, EvaluationResult
