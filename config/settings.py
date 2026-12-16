"""Environment-driven settings for SleepMind."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    llm_provider: str = os.getenv("LLM_PROVIDER", "groq").strip().lower()
    groq_api_key: str = os.getenv("GROQ_API_KEY", "").strip()
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "").strip()
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
    dataset_path: str = os.getenv(
        "SLEEPMIND_DATASET_PATH",
        str(ROOT_DIR / "data" / "raw" / "sleep_deprivation_openml_46754.csv"),
    )
    models_dir: Path = ROOT_DIR / "artifacts" / "models"
    max_feedback_retries: int = 2

    @property
    def has_llm_key(self) -> bool:
        if self.llm_provider == "groq":
            return bool(self.groq_api_key)
        if self.llm_provider == "openai":
            return bool(self.openai_api_key)
        return False


def get_settings() -> Settings:
    """Return a fresh Settings instance."""
    return Settings()
