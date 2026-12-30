import pytest
from langchain_tests.integration_tests import ChatModelIntegrationTests

from llama_langchain_chatmodel import LlamaChatModel


class TestLlamaModel(ChatModelIntegrationTests):
    @property
    def chat_model_class(self):
        return LlamaChatModel

    @property
    def chat_model_params(self) -> dict:
        return {
            "model": "bartowski/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M",
            "temperature": 0,
        }

    @pytest.mark.parametrize("stream", [False, True])
    @pytest.mark.parametrize("multiple", [False, True])
    def test_required_tool_choice_selection(self, model, stream, multiple) -> None:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": {"type": "object", "properties": {}},
                },
            }
            for name, description in (
                ("lookup", "Look up information."),
                ("IterationReport", "Report the completed iteration."),
            )
        ]
        bound = model.bind_tools(tools, tool_choice="required")
        prompt = (
            "Call lookup and IterationReport, each exactly once."
            if multiple
            else "The iteration is complete. Call IterationReport only, not lookup."
        )

        if stream:
            chunks = list(bound.stream(prompt))
            response = chunks[0]
            for chunk in chunks[1:]:
                response += chunk
        else:
            response = bound.invoke(prompt)

        expected = ["IterationReport", "lookup"] if multiple else ["IterationReport"]
        assert sorted(call["name"] for call in response.tool_calls) == expected
        assert all(call["args"] == {} for call in response.tool_calls)
        assert not response.invalid_tool_calls
        assert response.content == ""
