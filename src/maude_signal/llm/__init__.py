"""Phase 4: LLM classifiers (zero-shot, few-shot, RAG) on free tiers, scored by `eval`."""

from .client import ChatClient, ModelConfig, QuotaExhausted
from .methods import LLMClassifier
from .prompts import METHODS, PROMPT_VERSION

__all__ = [
    "METHODS",
    "PROMPT_VERSION",
    "ChatClient",
    "LLMClassifier",
    "ModelConfig",
    "QuotaExhausted",
]
