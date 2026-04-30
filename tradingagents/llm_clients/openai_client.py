import json
import os
from typing import Any, Optional

from langchain_core.runnables import RunnableLambda
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_openai import ChatOpenAI
from pydantic import PrivateAttr

from .base_client import BaseLLMClient, normalize_content
from .validators import validate_model


class NormalizedChatOpenAI(ChatOpenAI):
    """ChatOpenAI with normalized content output.

    The Responses API returns content as a list of typed blocks
    (reasoning, text, etc.). This normalizes to string for consistent
    downstream handling.
    """
    _structured_output_method: str = PrivateAttr(default="function_calling")

    def invoke(self, input, config=None, **kwargs):
        return normalize_content(super().invoke(input, config, **kwargs))

    def _augment_json_mode_prompt(self, prompt: Any, schema: Any) -> Any:
        """Inject schema instructions for json_mode on OpenAI-compatible backends.

        LM Studio and similar servers handle JSON mode reliably, but unlike
        OpenAI's json_schema API they do not receive the schema out of band. We
        embed the expected JSON schema into the prompt so the model knows the
        exact shape to return.
        """
        tool_schema = convert_to_openai_tool(schema)
        schema_json = json.dumps(
            tool_schema["function"]["parameters"],
            indent=2,
            ensure_ascii=True,
        )
        instruction = (
            "Respond with only a JSON object that matches this schema exactly:\n"
            f"{schema_json}\n"
            "Do not include markdown fences or extra commentary."
        )

        if isinstance(prompt, str):
            return [
                {"role": "system", "content": instruction},
                {"role": "user", "content": prompt},
            ]

        if isinstance(prompt, list):
            prompt = list(prompt)
            if prompt and isinstance(prompt[0], dict) and prompt[0].get("role") == "system":
                prompt[0] = {
                    **prompt[0],
                    "content": f"{prompt[0]['content']}\n\n{instruction}",
                }
                return prompt
            return [{"role": "system", "content": instruction}, *prompt]

        return prompt

    def with_structured_output(self, schema, *, method=None, **kwargs):
        """Wrap with structured output, defaulting to function_calling for OpenAI.

        langchain-openai's Responses-API-parse path (the default for json_schema
        when use_responses_api=True) calls response.model_dump(...) on the OpenAI
        SDK's union-typed parsed response, which makes Pydantic emit ~20
        PydanticSerializationUnexpectedValue warnings per call. The function-calling
        path returns a plain tool-call shape that does not trigger that
        serialization, so it is the cleaner choice for our combination of
        use_responses_api=True + with_structured_output. Both paths use OpenAI's
        strict mode and produce the same typed Pydantic instance.
        """
        if method is None:
            method = self._structured_output_method

        runnable = super().with_structured_output(schema, method=method, **kwargs)
        if method == "json_mode":
            return RunnableLambda(
                lambda prompt: self._augment_json_mode_prompt(prompt, schema)
            ) | runnable

        return runnable

# Kwargs forwarded from user config to ChatOpenAI
_PASSTHROUGH_KWARGS = (
    "timeout", "max_retries", "reasoning_effort",
    "api_key", "callbacks", "http_client", "http_async_client",
)

# Provider base URLs and API key env vars
_PROVIDER_CONFIG = {
    "xai": ("https://api.x.ai/v1", "XAI_API_KEY"),
    "deepseek": ("https://api.deepseek.com", "DEEPSEEK_API_KEY"),
    "qwen": ("https://dashscope-intl.aliyuncs.com/compatible-mode/v1", "DASHSCOPE_API_KEY"),
    "glm": ("https://api.z.ai/api/paas/v4/", "ZHIPU_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "ollama": ("http://localhost:11434/v1", None),
}

_OFFICIAL_OPENAI_BASE_URLS = {
    "https://api.openai.com",
    "https://api.openai.com/v1",
}


class OpenAIClient(BaseLLMClient):
    """Client for OpenAI, Ollama, OpenRouter, and xAI providers.

    For native OpenAI models, uses the Responses API (/v1/responses) which
    supports reasoning_effort with function tools across all model families
    (GPT-4.1, GPT-5). Third-party compatible providers (xAI, OpenRouter,
    Ollama) use standard Chat Completions.
    """

    def __init__(
        self,
        model: str,
        base_url: Optional[str] = None,
        provider: str = "openai",
        **kwargs,
    ):
        super().__init__(model, base_url, **kwargs)
        self.provider = provider.lower()

    def _structured_output_method(self) -> str:
        """Pick the safest structured-output mode for the target backend.

        Native OpenAI works best with function-calling here, which avoids the
        noisy parser warnings produced by langchain-openai's json_schema path.
        For OpenAI-compatible servers such as LM Studio, that same
        function-calling path forces a named `tool_choice` object that some
        servers reject. Those backends are more reliable with JSON mode plus an
        explicit schema instruction in the prompt.
        """
        if self.provider != "openai":
            return "function_calling"

        if not self.base_url:
            return "function_calling"

        normalized = self.base_url.rstrip("/").lower()
        if normalized in _OFFICIAL_OPENAI_BASE_URLS:
            return "function_calling"

        return "json_mode"

    def get_llm(self) -> Any:
        """Return configured ChatOpenAI instance."""
        self.warn_if_unknown_model()
        llm_kwargs = {"model": self.model}

        # Provider-specific base URL and auth
        if self.provider in _PROVIDER_CONFIG:
            base_url, api_key_env = _PROVIDER_CONFIG[self.provider]
            llm_kwargs["base_url"] = base_url
            if api_key_env:
                api_key = os.environ.get(api_key_env)
                if api_key:
                    llm_kwargs["api_key"] = api_key
            else:
                llm_kwargs["api_key"] = "ollama"
        elif self.base_url:
            llm_kwargs["base_url"] = self.base_url

        # Forward user-provided kwargs
        for key in _PASSTHROUGH_KWARGS:
            if key in self.kwargs:
                llm_kwargs[key] = self.kwargs[key]

        # Native OpenAI: use Responses API for consistent behavior across
        # all model families. Third-party providers use Chat Completions.
        if self.provider == "openai":
            llm_kwargs["use_responses_api"] = True

        llm = NormalizedChatOpenAI(**llm_kwargs)
        llm._structured_output_method = self._structured_output_method()
        return llm

    def validate_model(self) -> bool:
        """Validate model for the provider."""
        return validate_model(self.provider, self.model)
