from pathlib import Path

from src.core.config import Settings


def test_settings_env_file_anchored_to_api_dir():
    expected_env_file = Path(__file__).resolve().parents[2] / ".env"
    assert Settings.model_config["env_file"] == expected_env_file


def test_settings_ignores_extra_env_keys(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "DATABASE_URL=sqlite+aiosqlite:///test.db\nUNRELATED_EXTRA_KEY=hello\n",
        encoding="utf-8",
    )

    settings = Settings(_env_file=env_file)
    assert settings.database_url == "sqlite+aiosqlite:///test.db"
