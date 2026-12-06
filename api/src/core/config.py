from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

_API_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    port: int = 8000
    database_dialect: str = "sqlite"
    database_driver: str = "aiosqlite"
    database_path: str = "./viral-utils.db"
    cors_origins: list[str] = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:3001",
        "http://127.0.0.1:3001",
        "http://localhost:3003",
        "http://127.0.0.1:3003",
    ]

    model_config = SettingsConfigDict(
        env_file=(_API_DIR / ".env", _API_DIR / ".env.prod"),
        extra="ignore",
    )

    @property
    def async_database_url(self) -> str:
        return f"{self.database_dialect}+{self.database_driver}:///{self.database_path}"

    @property
    def sync_database_url(self) -> str:
        return f"{self.database_dialect}:///{self.database_path}"


@lru_cache
def get_settings() -> Settings:
    return Settings()
