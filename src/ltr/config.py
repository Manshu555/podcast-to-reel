"""Runtime configuration via pydantic-settings (env vars + .env).

All settings use the `LTR_` prefix except third-party SDK vars (AWS_*, HF_TOKEN,
provider API keys) which keep their conventional names so LiteLLM/boto3 pick them up.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="LTR_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM provider layer (LiteLLM model strings)
    llm_default_model: str = "ollama/qwen3.5:9b"
    llm_quality_model: str = ""
    llm_fallbacks: str = "ollama/llama3.1:8b"

    # Pipeline knobs
    whisper_model: str = "distil-large-v3"
    max_clips: int = 20
    clip_min_sec: float = 15.0
    clip_max_sec: float = 90.0
    device: str = "cuda"

    # Paths (under data/)
    data_dir: Path = PROJECT_ROOT / "data"

    @property
    def inputs_dir(self) -> Path:
        return self.data_dir / "inputs"

    @property
    def work_dir(self) -> Path:
        return self.data_dir / "work"

    @property
    def outputs_dir(self) -> Path:
        return self.data_dir / "outputs"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "app.db"

    @property
    def fallback_list(self) -> list[str]:
        return [m.strip() for m in self.llm_fallbacks.split(",") if m.strip()]

    def ensure_dirs(self) -> None:
        for d in (self.inputs_dir, self.work_dir, self.outputs_dir, self.models_dir):
            d.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
