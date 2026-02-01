"""
Configuration module using environment variables.

Uses pydantic-settings for type-safe configuration with lazy initialization
to avoid side effects on import.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings from environment variables"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        env_prefix="DEEP_PARSER_",  # Prefix all env vars
    )

    # Qwen3 VL Configuration (Updated for 2026)
    qwen_vl_endpoint: str = Field(
        default="http://localhost:8000/v1/chat/completions",
        description="Qwen3 VL API endpoint URL",
    )
    qwen_vl_model: str = Field(
        default="qwen3-vl-7b-instruct",
        description="Qwen3 VL model name (instruct/fast model for extraction)",
    )
    # Qwen3 VL Reasoning (for classification/analysis)
    qwen_vl_reasoning_endpoint: str | None = Field(
        default=None,
        description="Qwen3 VL Reasoning API endpoint (uses qwen_vl_endpoint if None)",
    )
    qwen_vl_reasoning_model: str | None = Field(
        default=None,
        description="Qwen3 VL Reasoning model name (uses qwen_vl_model if None)",
    )
    qwen_vl_api_key: str | None = Field(
        default=None,
        description="Qwen3 VL API key (if required)",
    )
    qwen_vl_timeout: int = Field(
        default=120,
        ge=1,
        le=600,
        description="Qwen VL request timeout in seconds",
    )
    qwen_vl_max_retries: int = Field(
        default=3,
        ge=0,
        le=10,
        description="Maximum Qwen VL retry attempts",
    )
    qwen_vl_image_max_dim: int = Field(
        default=2048,
        ge=512,
        le=8192,
        description="Maximum image dimension for resizing",
    )
    qwen_vl_max_concurrent: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Maximum concurrent API requests (rate limiting)",
    )

    # AWS Bedrock Configuration
    aws_region: str = Field(
        default="us-east-1",
        description="AWS region for Bedrock",
    )
    aws_profile: str = Field(
        default="default",
        description="AWS profile name",
    )
    bedrock_model_id: str = Field(
        default="us.anthropic.claude-sonnet-4.5-20250514-v1:0",
        description="Bedrock model ID (Claude Sonnet 4.5)",
    )
    bedrock_max_concurrent: int = Field(
        default=10,
        ge=1,
        le=100,
        description="Maximum concurrent Bedrock API requests (rate limiting)",
    )

    # Output Configuration
    output_dir: str = Field(
        default="./output",
        description="Base output directory",
    )
    image_storage_dir: str = Field(
        default="./output/images",
        description="Image storage directory",
    )
    fail_fast: bool = Field(
        default=True,
        description="Stop processing on first error",
    )

    # Strategy Configuration
    vl_classification_enabled: bool = Field(
        default=True,
        description="Always classify pages with VL first",
    )
    traditional_only_for_simple: bool = Field(
        default=True,
        description="Only use traditional extraction for simple_text pages",
    )

    # Checkpoint Configuration
    checkpoint_enabled: bool = Field(
        default=True,
        description="Enable checkpoint/resume capability",
    )
    checkpoint_dir: str = Field(
        default="./output/.checkpoint",
        description="Checkpoint storage directory",
    )

    # Processing Configuration
    pdf_render_dpi: int = Field(
        default=150,
        ge=72,
        le=300,
        description="DPI for PDF rendering to images",
    )
    image_format: Literal["png", "jpeg", "webp"] = Field(
        default="png",
        description="Image format for rendered pages",
    )
    max_image_dimension: int = Field(
        default=2048,
        ge=1024,
        le=8192,
        description="Maximum dimension for resized images",
    )

    # Logging Configuration
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(
        default="INFO",
        description="Logging level",
    )
    log_file: str | None = Field(
        default=None,
        description="Log file path (if set, logs to file)",
    )
    log_format: str = Field(
        default="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        description="Log format string",
    )

    # Language Detection
    detect_language: bool = Field(
        default=True,
        description="Detect document language",
    )
    default_language: str = Field(
        default="en",
        description="Default language if detection fails",
    )

    # Conversion Configuration (2026)
    html_to_pdf_engine: Literal["weasyprint", "pdfkit", "none"] = Field(
        default="weasyprint",
        description="HTML to PDF conversion engine",
    )
    office_to_pdf_enabled: bool = Field(
        default=False,
        description="Enable Office to PDF conversion (requires LibreOffice)",
    )
    libreoffice_path: str | None = Field(
        default=None,
        description="Path to LibreOffice executable for Office conversion",
    )


# Global settings singleton - LAZY INITIALIZATION
# This avoids side effects on import
_settings: Settings | None = None


def get_settings() -> Settings:
    """
    Get settings singleton (lazy initialization).

    Returns:
        Settings instance
    """
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


# For backward compatibility - create on first access
# Note: This will NOT call setup_logging() automatically
def __getattr__(name: str):
    """Lazy attribute access for backward compatibility."""
    if name == "settings":
        return get_settings()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def setup_logging(
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] | None = None,
    log_file: str | None = None,
) -> None:
    """
    Configure logging based on settings or provided parameters.

    Args:
        level: Logging level (overrides settings if provided)
        log_file: Log file path (overrides settings if provided)
    """
    import logging
    import sys

    settings = get_settings()

    if level is None:
        level = settings.log_level

    handlers = [logging.StreamHandler(sys.stdout)]

    if log_file or settings.log_file:
        log_path = log_file or settings.log_file
        handlers.append(logging.FileHandler(log_path))

    logging.basicConfig(
        level=getattr(logging, level),
        format=settings.log_format,
        handlers=handlers,
        force=True,
    )
