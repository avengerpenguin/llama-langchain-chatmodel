import json

import pytest

from llama_langchain_chatmodel import LlamaChatModel


def test_parse_native_tool_call_with_json_string_arguments() -> None:
    arguments = json.dumps({"a": 1, "b": 2})
    payload = json.dumps({"name": "my_tool", "arguments": arguments})

    content, calls = LlamaChatModel._parse_native_tool_calls(
        f"<tool_call>{payload}</tool_call>"
    )

    assert content == ""
    assert len(calls) == 1
    assert calls[0]["name"] == "my_tool"
    assert calls[0]["args"] == {"a": 1, "b": 2}


def test_parse_native_tool_call_rejects_malformed_argument_json() -> None:
    payload = json.dumps({"name": "my_tool", "arguments": "not-json"})

    with pytest.raises(ValueError, match="Malformed JSON in Qwen tool-call arguments"):
        LlamaChatModel._parse_native_tool_calls(f"<tool_call>{payload}</tool_call>")
