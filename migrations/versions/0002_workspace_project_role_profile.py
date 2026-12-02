"""Add role profile and default resume fields to workspace projects."""

from alembic import op
import sqlalchemy as sa


revision = "0002_workspace_project_role_profile"
down_revision = "0002_knowledge_folders"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("workspace_projects", sa.Column("role_name", sa.String(length=120), server_default="未设置岗位", nullable=False))
    op.add_column("workspace_projects", sa.Column("company", sa.String(length=120), server_default="", nullable=False))
    op.add_column("workspace_projects", sa.Column("city", sa.String(length=80), server_default="", nullable=False))
    op.add_column("workspace_projects", sa.Column("jd_text", sa.Text(), nullable=True))
    op.add_column("workspace_projects", sa.Column("resume_text", sa.Text(), nullable=True))
    op.add_column("workspace_projects", sa.Column("resume_filename", sa.String(length=255), server_default="", nullable=False))


def downgrade() -> None:
    op.drop_column("workspace_projects", "resume_filename")
    op.drop_column("workspace_projects", "resume_text")
    op.drop_column("workspace_projects", "jd_text")
    op.drop_column("workspace_projects", "city")
    op.drop_column("workspace_projects", "company")
    op.drop_column("workspace_projects", "role_name")
