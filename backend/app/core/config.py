from pathlib import Path

from pydantic import Field, SecretStr, model_validator

from pydantic_settings import BaseSettings, SettingsConfigDict

from typing import Literal


BACKEND_DIR = Path(__file__).resolve().parents[2]

ROOT_DIR = BACKEND_DIR.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(ROOT_DIR / ".env", BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        hide_input_in_errors=True,
    )

    # Application configuration
    app_name: str = "AI Knowledge Assistant"

    app_description: str = "Document-grounded AI assistant powered by RAG"

    app_version: str = "0.1.0"

    app_env: str = "development"

    debug: bool = False

    # Authentication and security

    jwt_secret_key: SecretStr = Field(min_length=32)

    jwt_algorithm: Literal["HS256"] = "HS256"

    jwt_issuer: str = "ai-knowledge-assistant"

    jwt_audience: str = "ai-knowledge-assistant-api"

    access_token_expire_minutes: int = Field(default=15, gt=0)

    refresh_token_expire_days: int = Field(default=7, gt=0)

    # API documentation configuration
    api_docs_enabled: bool = True

    # Database configuration

    db_host: str = "127.0.0.1"

    db_port: int = Field(default=5432, ge=1, le=65535)

    db_name: str = "rag_db"

    db_user: str = "rag_user"

    postgres_password: SecretStr = Field(min_length=1)

    db_connect_timeout: int = Field(default=5, gt=0)

    db_pool_size: int = Field(default=5, gt=0)

    db_max_overflow: int = Field(default=10, ge=0)

    db_pool_timeout: int = Field(default=30, gt=0)

    db_pool_recycle: int = Field(default=1800, gt=0)

    db_pool_pre_ping: bool = True

    # Gemini configuration

    gemini_api_key: SecretStr = Field(min_length=1)

    gemini_timeout_ms: int = Field(default=60000, gt=0)

    embedding_batch_size: int = Field(default=20, gt=0)

    embedding_max_retries: int = Field(default=5, ge=0)

    generation_max_retries: int = Field(default=3, ge=0)

    retry_initial_delay: float = Field(default=10.0, gt=0)

    retry_max_delay: float = Field(default=60.0, gt=0)

    embedding_model: str = "gemini-embedding-001"

    embedding_dimensions: int = Field(default=768, gt=0)

    generation_model: str = "gemini-3.5-flash-lite"

    generation_temperature: float = Field(default=0.2, ge=0, le=2)

    generation_max_output_tokens: int = Field(default=2048, gt=0)

    # Document processing configuration

    chunk_size: int = Field(default=500, gt=0)

    chunk_overlap: int = Field(default=100, ge=0)

    # Retrieval configuration

    top_k: int = Field(default=5, gt=0)

    candidate_k: int = Field(default=10, gt=0)

    rrf_k: int = Field(default=60, gt=0)

    similarity_threshold: float = Field(default=0.65, ge=0, le=1)

    query_rewriting_enabled: bool = True

    rewrite_threshold: float = Field(default=0.67, ge=0, le=1)

    hnsw_ef_search: int = Field(default=40, ge=1, le=1000)

    # File storage configuration

    data_dir: Path = BACKEND_DIR / "data"

    # Cross-field validation

    @model_validator(mode="after")
    def validate_configuration(self):

        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size")

        if self.candidate_k < self.top_k:
            raise ValueError("candidate_k must be greater than or equal to top_k")

        if self.rewrite_threshold < self.similarity_threshold:
            raise ValueError(
                "rewrite_threshold must be greater "
                "than or equal to similarity_threshold"
            )

        if self.embedding_dimensions != 768:
            raise ValueError(
                "Embedding dimensions must match the existing VECTOR(768) schema"
            )

        if self.hnsw_ef_search < self.candidate_k:
            raise ValueError(
                "hnsw_ef_search must be greater than or equal to candidate_k"
            )

        if self.retry_initial_delay > self.retry_max_delay:
            raise ValueError(
                "retry_initial_delay must be less than or equal to retry_max_delay"
            )

        return self


settings = Settings()
