from pathlib import Path

from src.core.config import Settings


def test_settings_ignores_extra_env_keys(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "DATABASE_URL=sqlite+aiosqlite:///test.db\nUNRELATED_EXTRA_KEY=hello\n",
        encoding="utf-8",
    )

    assert Settings.model_config["env_file"] == ".env"
    settings = Settings(_env_file=env_file)
    assert settings.database_url == "sqlite+aiosqlite:///test.db"
