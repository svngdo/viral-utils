"""create videos table

Revision ID: 069e111cfd1c
Revises: 695a0dc27862
Create Date: 2026-11-21 01:08:38.221197

"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "069e111cfd1c"
down_revision: str | Sequence[str] | None = "695a0dc27862"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.execute("""
        CREATE TABLE IF NOT EXISTS videos (
            id                  TEXT,
            source_id           INTEGER NOT NULL,
            external_id         TEXT NOT NULL,
            title_original      TEXT,
            title_translated    TEXT,
            description         TEXT,
            duration            INTEGER,
            like_count          INTEGER NOT NULL DEFAULT 0,
            video_url           TEXT,
            published_at        INTEGER,
            status              TEXT NOT NULL DEFAULT 'pending',
            created_at          TEXT NOT NULL,
            updated_at          TEXT NOT NULL,

            PRIMARY KEY (id),
            FOREIGN KEY (source_id)
                REFERENCES video_sources(id)
                ON UPDATE CASCADE
                ON DELETE CASCADE,
            CHECK (status IN ('pending', 'downloaded', 'failed')),
            UNIQUE (
                source_id COLLATE NOCASE,
                external_id COLLATE NOCASE
            )
        )
    """)


def downgrade() -> None:
    """Downgrade schema."""
    op.execute("DROP TABLE videos")
