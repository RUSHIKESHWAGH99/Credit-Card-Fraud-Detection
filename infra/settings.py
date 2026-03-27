"""Application settings powered by pydantic-settings.

All values can be overridden via environment variables prefixed with ``FRAUD_``.
Example: ``FRAUD_RANDOM_SEED=123 python ...``
"""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Runtime-tunable parameters for the fraud detection pipeline."""

    random_seed: int = 42
    test_size: float = 0.2

    model_config = {"env_prefix": "FRAUD_"}


settings = Settings()
