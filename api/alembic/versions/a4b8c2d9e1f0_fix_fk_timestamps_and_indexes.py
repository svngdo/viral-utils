"""fix source fk, timestamp types, and add indexes

Revision ID: a4b8c2d9e1f0
Revises: 069e111cfd1c
Create Date: 2026-12-07 03:30:00.000000

"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "a4b8c2d9e1f0"
down_revision: str | Sequence[str] | None = "069e111cfd1c"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema:
    - Change sources.system_id FK to ON DELETE SET NULL
    - Change sources.last_fetched and videos.published_at from INTEGER to TEXT
    - Add indexes on systems(name_sort), sources(system_id), and videos(source_id)
    """
    op.execute("PRAGMA foreign_keys=OFF")

    # Rebuild sources table
    op.execute("""
        CREATE TABLE sources_new (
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
            last_fetched    TEXT,
            created_at      TEXT NOT NULL,
            updated_at      TEXT NOT NULL,

            PRIMARY KEY (id),
            FOREIGN KEY (system_id)
                REFERENCES systems(id)
                ON UPDATE CASCADE
                ON DELETE SET NULL,
            CHECK (platform IN ('douyin', 'facebook', 'youtube', 'tiktok')),
            UNIQUE(
                platform COLLATE NOCASE,
                external_id COLLATE NOCASE
            )
        )
    """)
    op.execute("""
        INSERT INTO sources_new (
            id, system_id, platform, external_id,
            name_original, name_translated, url,
            topic, niche, note, search_text,
            last_fetched, created_at, updated_at
        )
        SELECT
            id, system_id, platform, external_id,
            name_original, name_translated, url,
            topic, niche, note, search_text,
            CASE
                WHEN typeof(last_fetched) = 'integer'
                    THEN datetime(last_fetched, 'unixepoch')
                ELSE last_fetched
            END,
            created_at, updated_at
        FROM sources
    """)
    op.execute("DROP TABLE sources")
    op.execute("ALTER TABLE sources_new RENAME TO sources")

    # Rebuild videos table
    op.execute("""
        CREATE TABLE videos_new (
            id                  TEXT,
            source_id           TEXT NOT NULL,
            external_id         TEXT NOT NULL,
            title_original      TEXT,
            title_translated    TEXT,
            description         TEXT,
            duration            INTEGER,
            like_count          INTEGER NOT NULL DEFAULT 0,
            video_url           TEXT,
            published_at        TEXT,
            status              TEXT NOT NULL DEFAULT 'pending',
            created_at          TEXT NOT NULL,
            updated_at          TEXT NOT NULL,

            PRIMARY KEY (id),
            FOREIGN KEY (source_id)
                REFERENCES sources(id)
                ON UPDATE CASCADE
                ON DELETE CASCADE,
            CHECK (status IN ('pending', 'downloaded', 'failed')),
            UNIQUE (
                source_id COLLATE NOCASE,
                external_id COLLATE NOCASE
            )
        )
    """)
    op.execute("""
        INSERT INTO videos_new (
            id, source_id, external_id,
            title_original, title_translated, description,
            duration, like_count, video_url,
            published_at, status, created_at, updated_at
        )
        SELECT
            id, source_id, external_id,
            title_original, title_translated, description,
            duration, like_count, video_url,
            CASE
                WHEN typeof(published_at) = 'integer'
                    THEN datetime(published_at, 'unixepoch')
                ELSE published_at
            END,
            status, created_at, updated_at
        FROM videos
    """)
    op.execute("DROP TABLE videos")
    op.execute("ALTER TABLE videos_new RENAME TO videos")

    # Indexes
    op.execute("CREATE INDEX IF NOT EXISTS idx_systems_name_sort ON systems(name_sort)")
    op.execute("CREATE INDEX IF NOT EXISTS idx_sources_system_id ON sources(system_id)")
    op.execute("CREATE INDEX IF NOT EXISTS idx_videos_source_id ON videos(source_id)")

    op.execute("PRAGMA foreign_keys=ON")


def downgrade() -> None:
    """Downgrade schema."""
    op.execute("PRAGMA foreign_keys=OFF")

    op.execute("DROP INDEX IF EXISTS idx_videos_source_id")
    op.execute("DROP INDEX IF EXISTS idx_sources_system_id")
    op.execute("DROP INDEX IF EXISTS idx_systems_name_sort")

    op.execute("""
        CREATE TABLE sources_old (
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
    op.execute("""
        INSERT INTO sources_old (
            id, system_id, platform, external_id,
            name_original, name_translated, url,
            topic, niche, note, search_text,
            last_fetched, created_at, updated_at
        )
        SELECT
            id, system_id, platform, external_id,
            name_original, name_translated, url,
            topic, niche, note, search_text,
            last_fetched, created_at, updated_at
        FROM sources
    """)
    op.execute("DROP TABLE sources")
    op.execute("ALTER TABLE sources_old RENAME TO sources")

    op.execute("""
        CREATE TABLE videos_old (
            id                  TEXT,
            source_id           TEXT NOT NULL,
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
                REFERENCES sources(id)
                ON UPDATE CASCADE
                ON DELETE CASCADE,
            CHECK (status IN ('pending', 'downloaded', 'failed')),
            UNIQUE (
                source_id COLLATE NOCASE,
                external_id COLLATE NOCASE
            )
        )
    """)
    op.execute("""
        INSERT INTO videos_old (
            id, source_id, external_id,
            title_original, title_translated, description,
            duration, like_count, video_url,
            published_at, status, created_at, updated_at
        )
        SELECT
            id, source_id, external_id,
            title_original, title_translated, description,
            duration, like_count, video_url,
            published_at, status, created_at, updated_at
        FROM videos
    """)
    op.execute("DROP TABLE videos")
    op.execute("ALTER TABLE videos_old RENAME TO videos")

    op.execute("PRAGMA foreign_keys=ON")
