"""create sources table

Revision ID: 695a0dc27862
Revises: f009b07c33f9
Create Date: 2026-11-20 20:39:51.244511

"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "695a0dc27862"
down_revision: str | Sequence[str] | None = "f009b07c33f9"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.execute("""
        CREATE TABLE IF NOT EXISTS sources (
            id              TEXT,
            system_id       TEXT,
            platform        TEXT NOT NULL,
            external_id     TEXT NOT NULL,
            name_original   TEXT,
            name_translated TEXT,
            url             TEXT,
            topic           TEXT,
            niche           TEXT,
            note            TEXT,
            search_text     TEXT,
            last_fetched    INTEGER,
            created_at      TEXT NOT NULL,
            updated_at      TEXT NOT NULL,

            PRIMARY KEY (id),
            FOREIGN KEY (system_id)
                REFERENCES systems(id)
                ON UPDATE CASCADE
                ON DELETE CASCADE,
            CHECK (platform IN ('douyin', 'facebook', 'youtube', 'tiktok')),
            UNIQUE(
                platform COLLATE NOCASE,
                external_id COLLATE NOCASE
            )
        )
    """)


def downgrade() -> None:
    """Downgrade schema."""
    op.execute("DROP TABLE sources")
