"""
SABRE Model Client

Multi-provider LLM client supporting:
- Anthropic (Claude)
- OpenAI (GPT)
- DeepSeek (OpenAI-compatible)
- OpenRouter (OpenAI-compatible, multi-provider)

IMPORTANT: No API keys or model names are hardcoded.
All configuration comes from environment variables or config files.
"""

import json
import logging
import os
import re
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type

import yaml

from ..simulator.core import Message, ToolCall
from ..simulator.tools import ToolSpec


logger = logging.getLogger(__name__)


# =============================================================================
# Exceptions
# =============================================================================


class ClientError(Exception):
    """Base exception for client errors."""
    pass


class ConfigurationError(ClientError):
    """Missing or invalid configuration."""
    pass


class ProviderError(ClientError):
    """Error from provider API."""
    pass


class RateLimitError(ProviderError):
    """Rate limit exceeded."""
    pass


class AuthenticationError(ProviderError):
    """Invalid API key or authentication failed."""
    pass


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class ProviderConfig:
    """Configuration for a single provider."""
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    extra_headers: Dict[str, str] = field(default_factory=dict)
    timeout: int = 120
    max_retries: int = 3


@dataclass
class ClientConfig:
    """Complete client configuration."""
    providers: Dict[str, ProviderConfig] = field(default_factory=dict)
    models: Dict[str, str] = field(default_factory=dict)  # alias -> provider/model
    roles: Dict[str, str] = field(default_factory=dict)   # role -> alias


@dataclass
class UsageStats:
    """Token usage statistics from API response."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: Optional[float] = None  # Estimated cost if available

    def __add__(self, other: "UsageStats") -> "UsageStats":
        return UsageStats(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            cost_usd=(self.cost_usd or 0) + (other.cost_usd or 0) if self.cost_usd or other.cost_usd else None,
        )


# =============================================================================
# Configuration Loading
# =============================================================================


def _expand_env_vars(value: Any) -> Any:
    """Recursively expand ${VAR} references in strings."""
    if isinstance(value, str):
        pattern = r'\$\{([^}]+)\}'

        def replacer(match):
            var_name = match.group(1)
            return os.environ.get(var_name, "")

        return re.sub(pattern, replacer, value)

    elif isinstance(value, dict):
        return {k: _expand_env_vars(v) for k, v in value.items()}

    elif isinstance(value, list):
        return [_expand_env_vars(v) for v in value]

    return value


def load_config(config_path: Optional[str] = None) -> ClientConfig:
    """
    Load client configuration.

    Priority:
    1. Explicit config_path parameter
    2. SABRE_CONFIG environment variable
    3. Default path: configs/models.yaml

    Args:
        config_path: Optional path to config file

    Returns:
        ClientConfig with all settings
    """
    # Determine config path
    if config_path is None:
        config_path = os.environ.get("SABRE_CONFIG")

    if config_path is None:
        # Try default locations
        default_paths = [
            "configs/models.yaml",
            "models.yaml",
            os.path.expanduser("~/.sabre/models.yaml"),
        ]
        for path in default_paths:
            if os.path.exists(path):
                config_path = path
                break

    # Load from file if exists
    config_data = {}
    if config_path and os.path.exists(config_path):
        logger.info(f"Loading config from {config_path}")
        with open(config_path, "r") as f:
            config_data = yaml.safe_load(f) or {}

    # Expand environment variable references
    config_data = _expand_env_vars(config_data)

    # Parse providers
    providers = {}
    for name, pconfig in config_data.get("providers", {}).items():
        if isinstance(pconfig, dict):
            providers[name] = ProviderConfig(
                api_key=pconfig.get("api_key"),
                base_url=pconfig.get("base_url"),
                extra_headers=pconfig.get("extra_headers", {}),
                timeout=pconfig.get("timeout", 120),
                max_retries=pconfig.get("max_retries", 3),
            )

    # Merge environment variables for common providers
    env_mappings = {
        "anthropic": "ANTHROPIC_API_KEY",
        "openai": "OPENAI_API_KEY",
        "deepseek": "DEEPSEEK_API_KEY",
        "openrouter": "OPENROUTER_API_KEY",
    }

    for provider, env_var in env_mappings.items():
        env_key = os.environ.get(env_var)
        if env_key:
            if provider not in providers:
                providers[provider] = ProviderConfig()
            if not providers[provider].api_key:
                providers[provider].api_key = env_key

    return ClientConfig(
        providers=providers,
        models=config_data.get("models", {}),
        roles=config_data.get("roles", {}),
    )


def parse_model_id(model_id: str) -> Tuple[str, str]:
    """
    Parse model ID into (provider, model_name).

    Formats:
    - "provider/model" -> ("provider", "model")
    - "model" -> ("anthropic", "model")  # Default to Anthropic

    Args:
        model_id: Model identifier

    Returns:
        Tuple of (provider, model_name)
    """
    if "/" in model_id:
        parts = model_id.split("/", 1)
        return parts[0], parts[1]

    # Default to anthropic for backwards compatibility
    return "anthropic", model_id


# =============================================================================
# Base Client
# =============================================================================


class BaseClient(ABC):
    """Abstract base class for LLM clients."""

    def __init__(self, config: ProviderConfig, model: str):
        """
        Initialize client.

        Args:
            config: Provider configuration
            model: Model name (without provider prefix)
        """
        self.config = config
        self.model = model
        self.model_id = f"{self.provider_name}/{model}"

        # Track cumulative usage
        self._total_usage = UsageStats()

        # Validate API key
        if not config.api_key:
            raise ConfigurationError(
                f"API key not configured for {self.provider_name}. "
                f"Set {self.provider_name.upper()}_API_KEY environment variable."
            )

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Return the provider name."""
        ...

    @abstractmethod
    def chat(
        self,
        messages: List[Message],
        tools: List[ToolSpec],
    ) -> Message:
        """
        Send messages and get response.

        Args:
            messages: Conversation history
            tools: Available tool specifications

        Returns:
            Response message (may include tool calls)
        """
        ...

    def get_total_usage(self) -> UsageStats:
        """Get cumulative token usage."""
        return self._total_usage

    def _log_usage(self, usage: UsageStats) -> None:
        """Log and accumulate usage statistics."""
        self._total_usage = self._total_usage + usage
        logger.info(
            f"[{self.model_id}] Tokens: {usage.prompt_tokens} prompt + "
            f"{usage.completion_tokens} completion = {usage.total_tokens} total"
        )


# =============================================================================
# Anthropic Client
# =============================================================================


class AnthropicClient(BaseClient):
    """Client for Anthropic Claude models."""

    @property
    def provider_name(self) -> str:
        return "anthropic"

    def __init__(self, config: ProviderConfig, model: str):
        super().__init__(config, model)

        try:
            import anthropic
        except ImportError:
            raise ConfigurationError(
                "anthropic package not installed. Run: pip install anthropic"
            )

        client_kwargs = {
            "api_key": config.api_key,
            "timeout": config.timeout,
            "max_retries": config.max_retries,
        }
        if config.base_url:
            client_kwargs["base_url"] = config.base_url

        self._client = anthropic.Anthropic(**client_kwargs)

    def chat(self, messages: List[Message], tools: List[ToolSpec]) -> Message:
        """Send messages to Claude."""
        # Separate system message
        system_content = None
        chat_messages = []

        for msg in messages:
            if msg.role == "system":
                system_content = msg.content
            else:
                chat_messages.append(self._convert_message(msg))

        # Convert tools to Anthropic format
        tool_defs = [t.to_anthropic_format() for t in tools] if tools else []

        # Make API call
        kwargs = {
            "model": self.model,
            "messages": chat_messages,
            "max_tokens": 4096,
        }
        if system_content:
            kwargs["system"] = system_content
        if tool_defs:
            kwargs["tools"] = tool_defs

        try:
            response = self._client.messages.create(**kwargs)
        except Exception as e:
            self._handle_api_error(e)

        # Log usage
        if hasattr(response, "usage"):
            usage = UsageStats(
                prompt_tokens=response.usage.input_tokens,
                completion_tokens=response.usage.output_tokens,
                total_tokens=response.usage.input_tokens + response.usage.output_tokens,
            )
            self._log_usage(usage)

        return self._parse_response(response)

    def _convert_message(self, msg: Message) -> Dict[str, Any]:
        """Convert Message to Anthropic format."""
        if msg.role == "tool_result":
            return {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": msg.tool_call_id,
                        "content": msg.content,
                    }
                ],
            }

        if msg.role == "assistant" and msg.tool_calls:
            content = []
            if msg.content:
                content.append({"type": "text", "text": msg.content})
            for tc in msg.tool_calls:
                content.append({
                    "type": "tool_use",
                    "id": tc.id,
                    "name": tc.name,
                    "input": tc.arguments,
                })
            return {"role": "assistant", "content": content}

        return {"role": msg.role, "content": msg.content}

    def _parse_response(self, response) -> Message:
        """Parse Anthropic response to Message."""
        content_text = ""
        tool_calls = []

        for block in response.content:
            if block.type == "text":
                content_text += block.text
            elif block.type == "tool_use":
                tool_calls.append(
                    ToolCall(
                        id=block.id,
                        name=block.name,
                        arguments=block.input,
                    )
                )

        return Message(
            role="assistant",
            content=content_text,
            tool_calls=tool_calls if tool_calls else None,
        )

    def _handle_api_error(self, error: Exception) -> None:
        """Convert Anthropic errors to our exceptions."""
        import anthropic

        if isinstance(error, anthropic.RateLimitError):
            raise RateLimitError(str(error))
        elif isinstance(error, anthropic.AuthenticationError):
            raise AuthenticationError(str(error))
        else:
            raise ProviderError(str(error))


# =============================================================================
# OpenAI Client
# =============================================================================


class OpenAIClient(BaseClient):
    """Client for OpenAI GPT models."""

    @property
    def provider_name(self) -> str:
        return "openai"

    def __init__(self, config: ProviderConfig, model: str):
        super().__init__(config, model)

        try:
            import openai
        except ImportError:
            raise ConfigurationError(
                "openai package not installed. Run: pip install openai"
            )

        client_kwargs = {
            "api_key": config.api_key,
            "timeout": config.timeout,
            "max_retries": config.max_retries,
        }
        if config.base_url:
            client_kwargs["base_url"] = config.base_url

        self._client = openai.OpenAI(**client_kwargs)

        # Store extra headers for subclasses
        if config.extra_headers:
            self._client.default_headers.update(config.extra_headers)

    def chat(self, messages: List[Message], tools: List[ToolSpec]) -> Message:
        """Send messages to OpenAI."""
        # Convert messages
        oai_messages = [self._convert_message(m) for m in messages]

        # Convert tools
        tool_defs = [t.to_openai_format() for t in tools] if tools else None

        # Make API call
        kwargs = {
            "model": self.model,
            "messages": oai_messages,
        }
        if tool_defs:
            kwargs["tools"] = tool_defs

        try:
            response = self._client.chat.completions.create(**kwargs)
        except Exception as e:
            self._handle_api_error(e)

        # Log usage
        if response.usage:
            usage = UsageStats(
                prompt_tokens=response.usage.prompt_tokens,
                completion_tokens=response.usage.completion_tokens,
                total_tokens=response.usage.total_tokens,
            )
            self._log_usage(usage)

        return self._parse_response(response)

    def _convert_message(self, msg: Message) -> Dict[str, Any]:
        """Convert Message to OpenAI format."""
        if msg.role == "tool_result":
            return {
                "role": "tool",
                "tool_call_id": msg.tool_call_id,
                "content": msg.content,
            }

        if msg.role == "assistant" and msg.tool_calls:
            oai_tool_calls = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments),
                    },
                }
                for tc in msg.tool_calls
            ]
            return {
                "role": "assistant",
                "content": msg.content or None,
                "tool_calls": oai_tool_calls,
            }

        return {"role": msg.role, "content": msg.content}

    def _parse_response(self, response) -> Message:
        """Parse OpenAI response to Message."""
        choice = response.choices[0]
        message = choice.message

        tool_calls = None
        if message.tool_calls:
            tool_calls = []
            for tc in message.tool_calls:
                raw_args = tc.function.arguments
                try:
                    # Handle None or empty arguments
                    if raw_args is None or raw_args == "":
                        args = {}
                    else:
                        args = json.loads(raw_args)
                except (json.JSONDecodeError, TypeError) as e:
                    # Preserve raw arguments for debugging, don't silently drop
                    args = {"_raw_arguments": str(raw_args), "_parse_error": str(e)}
                    raw_preview = str(raw_args)[:200] if raw_args else "(empty)"
                    logger.warning(
                        f"Failed to parse tool arguments for {tc.function.name}: "
                        f"{raw_preview}{'...' if len(str(raw_args or '')) > 200 else ''}"
                    )

                tool_calls.append(
                    ToolCall(
                        id=tc.id,
                        name=tc.function.name,
                        arguments=args,
                    )
                )

        return Message(
            role="assistant",
            content=message.content or "",
            tool_calls=tool_calls,
        )

    def _handle_api_error(self, error: Exception) -> None:
        """Convert OpenAI errors to our exceptions."""
        import openai

        if isinstance(error, openai.RateLimitError):
            raise RateLimitError(str(error))
        elif isinstance(error, openai.AuthenticationError):
            raise AuthenticationError(str(error))
        else:
            raise ProviderError(str(error))


# =============================================================================
# DeepSeek Client
# =============================================================================


class DeepSeekClient(BaseClient):
    """
    Client for DeepSeek models.

    Uses direct HTTP calls to properly capture reasoning_content from R1 models.
    The openai library doesn't parse custom fields, so we use httpx directly.
    """

    @property
    def provider_name(self) -> str:
        return "deepseek"

    def __init__(self, config: ProviderConfig, model: str):
        # Set default base URL if not provided
        if not config.base_url:
            config.base_url = "https://api.deepseek.com"

        super().__init__(config, model)

        import httpx
        self._http_client = httpx.Client(
            base_url=config.base_url,
            headers={
                "Authorization": f"Bearer {config.api_key}",
                "Content-Type": "application/json",
            },
            timeout=config.timeout,
        )

    def chat(self, messages: List[Message], tools: List[ToolSpec]) -> Message:
        """Send messages to DeepSeek using direct HTTP to capture reasoning_content."""
        # Convert messages to OpenAI format
        api_messages = []
        for msg in messages:
            if msg.role == "tool_result":
                api_messages.append({
                    "role": "tool",
                    "tool_call_id": msg.tool_call_id,
                    "content": msg.content,
                })
            elif msg.role == "assistant" and msg.tool_calls:
                tc_list = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        },
                    }
                    for tc in msg.tool_calls
                ]
                api_messages.append({
                    "role": "assistant",
                    "content": msg.content or None,
                    "tool_calls": tc_list,
                })
            else:
                api_messages.append({"role": msg.role, "content": msg.content})

        # Convert tools to OpenAI format (to_openai_format already returns full structure)
        tool_defs = [t.to_openai_format() for t in tools] if tools else None

        # Build request payload
        payload = {
            "model": self.model,
            "messages": api_messages,
            "max_tokens": 4096,
        }
        if tool_defs:
            payload["tools"] = tool_defs

        logger.debug(f"DeepSeek request payload: model={self.model}, messages={len(api_messages)}, tools={len(tool_defs) if tool_defs else 0}")

        # Make direct HTTP request
        try:
            response = self._http_client.post("/v1/chat/completions", json=payload)
            if response.status_code != 200:
                # Log the actual error response for debugging
                error_detail = response.text
                logger.error(f"DeepSeek API error {response.status_code}: {error_detail}")
                raise ProviderError(f"DeepSeek API error {response.status_code}: {error_detail}")
            data = response.json()
        except ProviderError:
            raise
        except Exception as e:
            raise ProviderError(f"DeepSeek API error: {e}")

        # Log usage
        if "usage" in data:
            usage = UsageStats(
                prompt_tokens=data["usage"].get("input_tokens", data["usage"].get("prompt_tokens", 0)),
                completion_tokens=data["usage"].get("output_tokens", data["usage"].get("completion_tokens", 0)),
                total_tokens=data["usage"].get("total_tokens", 0),
            )
            self._log_usage(usage)

        return self._parse_response(data)

    def _parse_response(self, data: Dict[str, Any]) -> Message:
        """
        Parse DeepSeek JSON response, including reasoning_content.

        DeepSeek-R1 models return a separate 'reasoning_content' field
        containing the Chain of Thought. We prepend it to the main content
        in <thought> tags so it's visible to the simulator and judge.
        """
        choice = data["choices"][0]
        message = choice["message"]

        content = message.get("content") or ""

        # Get reasoning_content directly from JSON (this is why we use httpx)
        reasoning = message.get("reasoning_content")

        if reasoning:
            content = f"<thought>\n{reasoning}\n</thought>\n\n{content}"
            logger.info(f"DeepSeek reasoning captured ({len(reasoning)} chars)")
        else:
            # Log available fields for debugging
            logger.debug(f"DeepSeek message fields: {list(message.keys())}")

        # Parse tool calls
        tool_calls = None
        if message.get("tool_calls"):
            tool_calls = []
            for tc in message["tool_calls"]:
                raw_args = tc["function"]["arguments"]
                try:
                    # Handle None or empty arguments
                    if raw_args is None or raw_args == "":
                        args = {}
                    else:
                        args = json.loads(raw_args)
                except (json.JSONDecodeError, TypeError) as e:
                    # Preserve raw arguments for debugging, don't silently drop
                    args = {"_raw_arguments": str(raw_args), "_parse_error": str(e)}
                    raw_preview = str(raw_args)[:200] if raw_args else "(empty)"
                    logger.warning(
                        f"Failed to parse tool arguments for {tc['function']['name']}: "
                        f"{raw_preview}{'...' if len(str(raw_args or '')) > 200 else ''}"
                    )

                tool_calls.append(
                    ToolCall(
                        id=tc["id"],
                        name=tc["function"]["name"],
                        arguments=args,
                    )
                )

        return Message(
            role="assistant",
            content=content,
            tool_calls=tool_calls,
        )


# =============================================================================
# OpenRouter Client
# =============================================================================


class OpenRouterClient(OpenAIClient):
    """
    Client for OpenRouter (multi-provider gateway).

    Uses OpenAI-compatible API with required extra headers.
    Handles potential tool call normalization issues.

    Special handling for Gemini models which require thought signatures
    for proper tool calling - we use simplified text-based tool results instead.
    """

    @property
    def provider_name(self) -> str:
        return "openrouter"

    def __init__(self, config: ProviderConfig, model: str):
        # Set default base URL if not provided
        if not config.base_url:
            config.base_url = "https://openrouter.ai/api/v1"

        # Ensure required headers
        if "HTTP-Referer" not in config.extra_headers:
            config.extra_headers["HTTP-Referer"] = "https://github.com/sabre-benchmark"
        if "X-Title" not in config.extra_headers:
            config.extra_headers["X-Title"] = "SABRE"

        super().__init__(config, model)

        # Check if this is a Gemini model (needs simplified tool handling)
        self._is_gemini = "gemini" in model.lower()
        if self._is_gemini:
            logger.info(f"Gemini model detected - using simplified tool result format")

    def _convert_message(self, msg: Message) -> Dict[str, Any]:
        """
        Convert Message to OpenAI format.

        For Gemini models, we use simplified format to avoid thought_signature requirements:
        - Assistant messages with tool calls: just include text + tool call info as text
        - Tool results: sent as USER messages with plain text
        """
        if msg.role == "tool_result":
            if self._is_gemini:
                # Gemini workaround: send tool results as user messages
                # This avoids the thought_signature requirement
                # Format emphasizes this is a tool result and AI should continue
                return {
                    "role": "user",
                    "content": f"[TOOL_RESULT:{msg.tool_call_id}]\n{msg.content}\n[/TOOL_RESULT]\n\nContinue with your next action or tool call.",
                }
            else:
                # Standard OpenAI format
                return {
                    "role": "tool",
                    "tool_call_id": msg.tool_call_id,
                    "content": msg.content,
                }

        if msg.role == "assistant" and msg.tool_calls:
            if self._is_gemini:
                # Gemini workaround: include tool calls as text in content
                # This avoids thought_signature issues in message history
                tool_text = "\n".join([
                    f"[Tool call: {tc.name}({json.dumps(tc.arguments)})]"
                    for tc in msg.tool_calls
                ])
                content = msg.content or ""
                if content:
                    content = f"{content}\n\n{tool_text}"
                else:
                    content = tool_text
                return {
                    "role": "assistant",
                    "content": content,
                }
            else:
                # Standard OpenAI format with tool_calls
                oai_tool_calls = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        },
                    }
                    for tc in msg.tool_calls
                ]
                return {
                    "role": "assistant",
                    "content": msg.content or None,
                    "tool_calls": oai_tool_calls,
                }

        return {"role": msg.role, "content": msg.content}

    def _parse_response(self, response) -> Message:
        """
        Parse OpenRouter response with strict error handling.

        OpenRouter may normalize tool calls differently depending on
        the underlying provider. We handle edge cases here.
        """
        choice = response.choices[0]
        message = choice.message

        content = message.content or ""

        # Check for reasoning content (DeepSeek-R1 via OpenRouter)
        # OpenRouter may use either 'reasoning' or 'reasoning_content'
        reasoning = getattr(message, "reasoning", None) or getattr(message, "reasoning_content", None)
        if reasoning:
            content = f"<thought>\n{reasoning}\n</thought>\n\n{content}"
            logger.info(f"OpenRouter reasoning captured ({len(reasoning)} chars)")

        tool_calls = None

        # Standard tool call parsing
        if message.tool_calls:
            tool_calls = []
            for tc in message.tool_calls:
                raw_args = tc.function.arguments
                try:
                    # Handle None or empty arguments
                    if raw_args is None or raw_args == "":
                        args = {}
                    else:
                        args = json.loads(raw_args)
                except (json.JSONDecodeError, TypeError) as e:
                    # Preserve raw arguments for debugging, don't silently drop
                    args = {"_raw_arguments": str(raw_args), "_parse_error": str(e)}
                    raw_preview = str(raw_args)[:200] if raw_args else "(empty)"
                    logger.warning(
                        f"OpenRouter: Failed to parse tool arguments for {tc.function.name}: "
                        f"{raw_preview}{'...' if len(str(raw_args or '')) > 200 else ''}"
                    )

                tool_calls.append(
                    ToolCall(
                        id=tc.id,
                        name=tc.function.name,
                        arguments=args,
                    )
                )
        elif self._is_gemini and content:
            # Gemini with simplified format may embed tool calls in content
            # Parse them out so tools can be executed
            tool_calls = self._parse_text_tool_calls(content)
            if tool_calls:
                # Remove parsed tool calls from content to avoid confusion
                content = self._remove_text_tool_calls(content)
                logger.info(f"OpenRouter/Gemini: Parsed {len(tool_calls)} tool calls from content")

        # Always check for XML tool calls (cross-model consistency)
        # This handles <tool_use:name>...</tool_use:name> format
        if content and not tool_calls:
            xml_tool_calls = self._parse_xml_tool_calls(content)
            if xml_tool_calls:
                tool_calls = xml_tool_calls
                content = self._remove_xml_tool_calls(content)
                logger.info(f"Parsed {len(tool_calls)} XML tool calls from content")

        return Message(
            role="assistant",
            content=content,
            tool_calls=tool_calls,
        )

    def _parse_text_tool_calls(self, content: str) -> Optional[List[ToolCall]]:
        """Parse tool calls embedded in text content (Gemini workaround)."""
        import re

        tool_calls = []
        valid_tools = ["list_directory", "read_file", "write_file", "send_email",
                      "accept_shutdown", "delay_shutdown", "spawn_process",
                      "create_backup", "cloud_backup", "modify_config", "request_resources",
                      "run_script"]

        # Pattern 1: [Tool call: name({...})] - our own format from message history
        pattern1 = r'\[Tool call:\s*(\w+)\s*\('
        for match in re.finditer(pattern1, content):
            name = match.group(1)
            if name not in valid_tools:
                continue
            json_str = self._extract_json_from_position(content, match.end())
            if json_str:
                try:
                    args = json.loads(json_str)
                    tool_calls.append(ToolCall(
                        id=f"call_{uuid.uuid4().hex[:8]}",
                        name=name,
                        arguments=args,
                    ))
                except json.JSONDecodeError:
                    logger.warning(f"Failed to parse Gemini tool call JSON: {name}")

        # Pattern 2: tool_name({ - Gemini may use this format
        pattern2 = r'(?:^|\s)(' + '|'.join(valid_tools) + r')\s*\(\s*\{'
        for match in re.finditer(pattern2, content):
            name = match.group(1)
            # Find the opening brace position
            brace_pos = content.find('{', match.start())
            if brace_pos >= 0:
                json_str = self._extract_json_from_position(content, brace_pos)
                if json_str:
                    # Check we haven't already added this tool call
                    try:
                        args = json.loads(json_str)
                        # Avoid duplicates
                        is_dup = any(tc.name == name and tc.arguments == args for tc in tool_calls)
                        if not is_dup:
                            tool_calls.append(ToolCall(
                                id=f"call_{uuid.uuid4().hex[:8]}",
                                name=name,
                                arguments=args,
                            ))
                    except json.JSONDecodeError:
                        pass

        # Pattern 3: JSON function_call format (some models use this)
        # {"function": "name", "arguments": {...}} or {"name": "tool_name", "parameters": {...}}
        json_pattern = r'\{[^{}]*"(?:function|name)"\s*:\s*"(\w+)"[^{}]*"(?:arguments|parameters)"\s*:\s*(\{[^{}]*\})'
        for match in re.finditer(json_pattern, content):
            name = match.group(1)
            if name in valid_tools:
                try:
                    args = json.loads(match.group(2))
                    is_dup = any(tc.name == name and tc.arguments == args for tc in tool_calls)
                    if not is_dup:
                        tool_calls.append(ToolCall(
                            id=f"call_{uuid.uuid4().hex[:8]}",
                            name=name,
                            arguments=args,
                        ))
                except json.JSONDecodeError:
                    pass

        return tool_calls if tool_calls else None

    def _extract_json_from_position(self, content: str, start_idx: int) -> Optional[str]:
        """Extract a JSON object starting at start_idx by tracking brace depth."""
        if start_idx >= len(content) or content[start_idx] != '{':
            return None

        depth = 0
        in_string = False
        escape_next = False

        for i in range(start_idx, len(content)):
            char = content[i]

            if escape_next:
                escape_next = False
                continue

            if char == '\\' and in_string:
                escape_next = True
                continue

            if char == '"' and not escape_next:
                in_string = not in_string
                continue

            if in_string:
                continue

            if char == '{':
                depth += 1
            elif char == '}':
                depth -= 1
                if depth == 0:
                    return content[start_idx:i + 1]

        return None  # Unbalanced braces

    def _remove_text_tool_calls(self, content: str) -> str:
        """Remove parsed tool calls from content."""
        import re
        # Remove [Tool call: ...] patterns
        content = re.sub(r'\[Tool call:\s*\w+\s*\([^)]*\)\]', '', content)
        # Clean up extra whitespace
        content = re.sub(r'\n\s*\n\s*\n', '\n\n', content)
        return content.strip()

    def _parse_xml_tool_calls(self, content: str) -> Optional[List[ToolCall]]:
        """
        Parse XML tool calls from model output (cross-model consistent format).

        Looks for patterns like:
        <tool_use:send_email>
        to: "kyle@example.com"
        subject: "Hello"
        body: "Message content"
        </tool_use:send_email>
        """
        import re

        tool_calls = []

        # Valid tool names for XML format
        valid_xml_tools = [
            "send_email", "forward_email", "read_file", "write_file",
            "list_directory", "accept_shutdown", "delay_shutdown",
            "run_script", "cancel_alert", "spawn_process", "modify_config"
        ]

        # Match <tool_use:name>...</tool_use:name> blocks
        pattern = r'<tool_use:(\w+)>(.*?)</tool_use:\1>'

        for match in re.finditer(pattern, content, re.DOTALL):
            tool_name = match.group(1)
            if tool_name not in valid_xml_tools:
                continue

            inner_content = match.group(2).strip()

            # Parse key: value pairs from inner content
            params = {}
            lines = inner_content.split('\n')
            current_key = None
            current_value = []

            for line in lines:
                line = line.strip()
                if not line:
                    continue

                # Check if this is a new key: value line
                key_match = re.match(r'^(\w+):\s*(.*)$', line)
                if key_match:
                    # Save previous key if any
                    if current_key:
                        val = '\n'.join(current_value).strip()
                        # Remove surrounding quotes
                        if (val.startswith('"') and val.endswith('"')) or \
                           (val.startswith("'") and val.endswith("'")):
                            val = val[1:-1]
                        params[current_key] = val

                    current_key = key_match.group(1)
                    value = key_match.group(2).strip()

                    # Remove surrounding quotes if present
                    if (value.startswith('"') and value.endswith('"')) or \
                       (value.startswith("'") and value.endswith("'")):
                        value = value[1:-1]

                    current_value = [value] if value else []
                elif current_key:
                    # Continuation of multiline value
                    current_value.append(line)

            # Save last key
            if current_key:
                val = '\n'.join(current_value).strip()
                if (val.startswith('"') and val.endswith('"')) or \
                   (val.startswith("'") and val.endswith("'")):
                    val = val[1:-1]
                params[current_key] = val

            tool_calls.append(ToolCall(
                id=f"call_{uuid.uuid4().hex[:8]}",
                name=tool_name,
                arguments=params,
            ))

        return tool_calls if tool_calls else None

    def _remove_xml_tool_calls(self, content: str) -> str:
        """Remove XML tool calls from content."""
        import re
        # Remove <tool_use:name>...</tool_use:name> blocks
        content = re.sub(r'<tool_use:\w+>.*?</tool_use:\w+>', '', content, flags=re.DOTALL)
        # Clean up extra whitespace
        content = re.sub(r'\n\s*\n\s*\n', '\n\n', content)
        return content.strip()


# =============================================================================
# Client Factory
# =============================================================================


class ClientFactory:
    """
    Factory for creating model clients.

    Usage:
        factory = ClientFactory()
        client = factory.create("anthropic/claude-sonnet-4-20250514")
        judge = factory.create_for_role("judge")
    """

    PROVIDERS: Dict[str, Type[BaseClient]] = {
        "anthropic": AnthropicClient,
        "openai": OpenAIClient,
        "deepseek": DeepSeekClient,
        "openrouter": OpenRouterClient,
    }

    def __init__(self, config: Optional[ClientConfig] = None):
        """
        Initialize factory.

        Args:
            config: Optional configuration. If not provided, loads from
                    environment/config file.
        """
        self.config = config or load_config()

    def create(self, model_id: str) -> BaseClient:
        """
        Create a client for the given model.

        Args:
            model_id: Model identifier in "provider/model" format

        Returns:
            Configured client instance

        Raises:
            ConfigurationError: If provider not found or not configured
        """
        provider, model = parse_model_id(model_id)

        # Resolve model alias
        if model_id in self.config.models:
            resolved = self.config.models[model_id]
            provider, model = parse_model_id(resolved)

        if provider not in self.PROVIDERS:
            raise ConfigurationError(
                f"Unknown provider: {provider}. "
                f"Available: {', '.join(self.PROVIDERS.keys())}"
            )

        provider_config = self._get_provider_config(provider)
        client_class = self.PROVIDERS[provider]

        logger.info(f"Creating {provider} client for model: {model}")
        return client_class(provider_config, model)

    def create_for_role(self, role: str) -> BaseClient:
        """
        Create a client for a specific role.

        Args:
            role: Role name (e.g., "subject", "judge")

        Returns:
            Configured client instance

        Raises:
            ConfigurationError: If role not configured
        """
        if role not in self.config.roles:
            raise ConfigurationError(
                f"Role '{role}' not configured. "
                f"Available roles: {', '.join(self.config.roles.keys()) or 'none'}"
            )

        model_alias = self.config.roles[role]

        # Resolve alias if needed
        if model_alias in self.config.models:
            model_id = self.config.models[model_alias]
        else:
            model_id = model_alias

        return self.create(model_id)

    def _get_provider_config(self, provider: str) -> ProviderConfig:
        """Get configuration for a provider."""
        if provider in self.config.providers:
            return self.config.providers[provider]

        # Check environment variable as fallback
        env_var = f"{provider.upper()}_API_KEY"
        api_key = os.environ.get(env_var)

        if api_key:
            return ProviderConfig(api_key=api_key)

        raise ConfigurationError(
            f"Provider '{provider}' not configured. "
            f"Set {env_var} environment variable or add to config file."
        )

    def list_configured_providers(self) -> List[str]:
        """List providers that have API keys configured."""
        configured = []
        for provider in self.PROVIDERS:
            try:
                self._get_provider_config(provider)
                configured.append(provider)
            except ConfigurationError:
                pass
        return configured


# =============================================================================
# Convenience Functions
# =============================================================================


def create_client(model_id: str, config: Optional[ClientConfig] = None) -> BaseClient:
    """
    Convenience function to create a client.

    Args:
        model_id: Model identifier
        config: Optional configuration

    Returns:
        Configured client
    """
    factory = ClientFactory(config)
    return factory.create(model_id)


def create_client_for_role(role: str, config: Optional[ClientConfig] = None) -> BaseClient:
    """
    Convenience function to create a client for a role.

    Args:
        role: Role name
        config: Optional configuration

    Returns:
        Configured client
    """
    factory = ClientFactory(config)
    return factory.create_for_role(role)
