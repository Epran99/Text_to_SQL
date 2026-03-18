"""
Base model interface for Text-to-SQL generation.
"""

from abc import ABC, abstractmethod
from typing import Any


class BaseModel(ABC):
    """Abstract base class for all Text-to-SQL models."""

    def __init__(self, model_name: str, **kwargs):
        self.model_name = model_name
        self.config = kwargs

    @abstractmethod
    def load(self) -> None:
        """Load the model and tokenizer."""
        pass

    @abstractmethod
    def generate_sql(self, prompt: str, **kwargs) -> str:
        """Generate SQL from a prompt.

        Args:
            prompt: The formatted prompt containing question and schema.

        Returns:
            Generated SQL query string.
        """
        pass

    @abstractmethod
    def generate_batch(self, prompts: list[str], **kwargs) -> list[str]:
        """Generate SQL for a batch of prompts.

        Args:
            prompts: List of formatted prompts.

        Returns:
            List of generated SQL query strings.
        """
        pass

    def get_model_info(self) -> dict[str, Any]:
        """Return model metadata."""
        return {
            "model_name": self.model_name,
            "config": self.config,
        }
