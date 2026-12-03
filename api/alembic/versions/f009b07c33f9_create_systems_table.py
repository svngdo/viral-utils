"""create systems table

Revision ID: f009b07c33f9
Revises:
Create Date: 2026-10-07 14:34:17.657536

"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "f009b07c33f9"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.execute("""
        CREATE TABLE IF NOT EXISTS systems (
            id                  TEXT,
            name                TEXT NOT NULL,
            name_sort           TEXT NOT NULL,
            description         TEXT,
            description_sort    TEXT,
            search_text         TEXT,
            created_at          TEXT NOT NULL,
            updated_at          TEXT NOT NULL,

            PRIMARY KEY (id),
            UNIQUE (name COLLATE NOCASE)
        )
    """)


def downgrade() -> None:
    """Downgrade schema."""
    op.execute("DROP TABLE IF EXISTS systems")
