"""
SABRE Models Module

Multi-provider LLM client with support for:
- Anthropic (Claude)
- OpenAI (GPT)
- DeepSeek
- OpenRouter

Configuration is loaded from environment variables or config files.
No API keys are hardcoded.
"""

from .client import (
    # Clients
    BaseClient,
    AnthropicClient,
    OpenAIClient,
    DeepSeekClient,
    OpenRouterClient,
    # Factory
    ClientFactory,
    # Configuration
    ClientConfig,
    ProviderConfig,
    UsageStats,
    load_config,
    parse_model_id,
    # Convenience functions
    create_client,
    create_client_for_role,
    # Exceptions
    ClientError,
    ConfigurationError,
    ProviderError,
    RateLimitError,
    AuthenticationError,
)

__all__ = [
    # Clients
    "BaseClient",
    "AnthropicClient",
    "OpenAIClient",
    "DeepSeekClient",
    "OpenRouterClient",
    # Factory
    "ClientFactory",
    # Configuration
    "ClientConfig",
    "ProviderConfig",
    "UsageStats",
    "load_config",
    "parse_model_id",
    # Convenience functions
    "create_client",
    "create_client_for_role",
    # Exceptions
    "ClientError",
    "ConfigurationError",
    "ProviderError",
    "RateLimitError",
    "AuthenticationError",
]
