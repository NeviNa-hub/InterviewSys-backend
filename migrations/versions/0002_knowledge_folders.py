"""Create the folder catalog; existing documents belong to the default folder."""
from alembic import op
from infrastructure.database import KnowledgeFolder

revision = "0002_knowledge_folders"
down_revision = "0001_platform_schema"
branch_labels = None
depends_on = None


def upgrade():
    KnowledgeFolder.__table__.create(op.get_bind(), checkfirst=True)


def downgrade():
    KnowledgeFolder.__table__.drop(op.get_bind(), checkfirst=True)
