"""add database indexes

Revision ID: 801d4a199bfd
Revises: 069e111cfd1c
Create Date: 2026-12-15 18:34:35.528014

"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "801d4a199bfd"
down_revision: str | Sequence[str] | None = "069e111cfd1c"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.execute("CREATE INDEX IF NOT EXISTS ix_sources_system_id ON sources (system_id)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_videos_source_id ON videos (source_id)")
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_systems_updated_at ON systems (updated_at)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_sources_updated_at ON sources (updated_at)"
    )
    op.execute("CREATE INDEX IF NOT EXISTS ix_videos_status ON videos (status)")


def downgrade() -> None:
    """Downgrade schema."""
    op.execute("DROP INDEX IF EXISTS ix_videos_status")
    op.execute("DROP INDEX IF EXISTS ix_sources_updated_at")
    op.execute("DROP INDEX IF EXISTS ix_systems_updated_at")
    op.execute("DROP INDEX IF EXISTS ix_videos_source_id")
    op.execute("DROP INDEX IF EXISTS ix_sources_system_id")
