from functools import lru_cache

from pydantic import BaseModel, ConfigDict
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

from src.config import paths


class StrictSyntax(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LLMConfig(StrictSyntax):
    url: str
    model: str | None = None
    api_key: str
    max_tokens: int
    temperature: float
    timeout: float
    context_window: int
    max_retries: int


class EmbeddingConfig(StrictSyntax):
    url: str
    model: str | None = None
    api_key: str
    embed_dim: int
    timeout: float
    max_retries: int


class RerankerConfig(StrictSyntax):
    url: str
    model: str | None = None
    api_key: str
    top_n: int
    timeout: float
    max_retries: int


class Settings(BaseSettings):
    mock_mode: bool

    llm: LLMConfig
    embedding: EmbeddingConfig
    reranker: RerankerConfig

    model_config = SettingsConfigDict(
        env_file=paths.ENV_PATH,
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        env_ignore_empty=True,
        extra="ignore",
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            YamlConfigSettingsSource(settings_cls, yaml_file=paths.MODELS_YAML_PATH),
        )

    @property
    def is_llm_mock(self) -> bool:
        return self.mock_mode or not self.llm.model

    @property
    def is_embedding_mock(self) -> bool:
        return self.mock_mode or not self.embedding.model

    @property
    def is_reranker_mock(self) -> bool:
        return self.mock_mode or not self.reranker.model


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
