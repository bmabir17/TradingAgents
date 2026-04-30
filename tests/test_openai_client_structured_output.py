import warnings

import pytest
from pydantic import BaseModel

from tradingagents.agents.utils.structured import invoke_structured_or_freetext
from tradingagents.llm_clients.openai_client import OpenAIClient


class _DummySchema(BaseModel):
    answer: str


@pytest.mark.unit
def test_native_openai_defaults_to_function_calling():
    llm = OpenAIClient(model="gpt-5.4", provider="openai").get_llm()
    assert getattr(llm, "_structured_output_method") == "function_calling"


@pytest.mark.unit
def test_openai_compatible_base_url_defaults_to_json_mode():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        llm = OpenAIClient(
            model="qwen/qwen3.5-9b",
            provider="openai",
            base_url="http://host.docker.internal:1234/v1",
        ).get_llm()
    assert llm._structured_output_method == "json_mode"


@pytest.mark.unit
def test_structured_invoke_suppresses_known_pydantic_serializer_warning():
    class StructuredLLM:
        def invoke(self, prompt):
            warnings.warn(
                "Pydantic serializer warnings:\n  Expected parsed field",
                UserWarning,
                stacklevel=1,
            )
            return _DummySchema(answer="OK")

    class PlainLLM:
        def invoke(self, prompt):
            raise AssertionError("plain fallback should not be used")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = invoke_structured_or_freetext(
            structured_llm=StructuredLLM(),
            plain_llm=PlainLLM(),
            prompt="ignored",
            render=lambda parsed: parsed.answer,
            agent_name="Test Agent",
        )

    assert result == "OK"
    assert caught == []
