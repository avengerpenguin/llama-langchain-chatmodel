import json
from unittest.mock import Mock, patch

import pytest
from langchain_core.messages import HumanMessage
from llama_cpp import Llama, LlamaGrammar
from llama_cpp.llama_grammar import json_schema_to_gbnf

from llama_langchain_chatmodel import LlamaChatModel

TOOLS = [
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


@pytest.fixture
def model() -> LlamaChatModel:
    return LlamaChatModel(llm=Mock(spec=Llama))


@pytest.mark.parametrize("tool_choice", [True, "any", "required"])
def test_required_tool_choice_preserves_all_tools(model, tool_choice) -> None:
    bound = model.bind_tools(TOOLS, tool_choice=tool_choice)

    assert bound.kwargs["tool_choice"] == "required"
    assert bound.kwargs["tools"] == TOOLS


@pytest.mark.parametrize("tool_choice", [True, "any", "required"])
def test_required_tool_choice_rejects_empty_tools(model, tool_choice) -> None:
    with pytest.raises(ValueError, match="requires at least one tool"):
        model.bind_tools([], tool_choice=tool_choice)


@pytest.mark.parametrize(
    ("tool_choice", "expected"),
    [
        (
            "IterationReport",
            {"type": "function", "function": {"name": "IterationReport"}},
        ),
        (
            {"type": "function", "function": {"name": "lookup"}},
            {"type": "function", "function": {"name": "lookup"}},
        ),
        ("auto", "auto"),
        ("none", "none"),
        (False, "none"),
    ],
)
def test_other_tool_choices_are_preserved(model, tool_choice, expected) -> None:
    bound = model.bind_tools(TOOLS, tool_choice=tool_choice)

    assert bound.kwargs["tool_choice"] == expected


def test_unspecified_tool_choice_is_omitted(model) -> None:
    assert "tool_choice" not in model.bind_tools(TOOLS).kwargs


@pytest.mark.parametrize("tool_choice", [True, "any", "required"])
@pytest.mark.parametrize("stream", [False, True])
def test_required_tool_choice_allows_later_tool(model, tool_choice, stream) -> None:
    call = {
        "id": "call_report",
        "type": "function",
        "function": {"name": "IterationReport", "arguments": "{}"},
    }
    if stream:
        model.llm.create_chat_completion.return_value = iter(
            [{"choices": [{"delta": {"tool_calls": [{"index": 0, **call}]}}]}]
        )
    else:
        model.llm.create_chat_completion.return_value = {
            "choices": [{"message": {"content": None, "tool_calls": [call]}}]
        }
    bound = model.bind_tools(TOOLS, tool_choice=tool_choice)
    messages = [HumanMessage(content="Report the completed iteration.")]

    if stream:
        chunks = list(bound.stream(messages))
        response = chunks[0]
        for chunk in chunks[1:]:
            response += chunk
    else:
        response = bound.invoke(messages)

    kwargs = model.llm.create_chat_completion.call_args.kwargs
    assert kwargs["tool_choice"] == "required"
    assert kwargs["tools"] == TOOLS
    instruction = kwargs["messages"][0]["content"]
    assert (
        "You must call at least one of these tools: lookup, IterationReport."
        in instruction
    )
    assert "You must call the lookup tool" not in instruction
    assert "<tool_call>" in instruction
    grammar = kwargs["grammar"]
    assert isinstance(grammar, LlamaGrammar)
    assert '"<tool_call>"' in grammar._grammar
    assert '"</tool_call>"' in grammar._grammar
    for tool in TOOLS:
        assert json.dumps(json.dumps(tool["function"]["name"])) in grammar._grammar
    assert [call["name"] for call in response.tool_calls] == ["IterationReport"]


@pytest.mark.parametrize("stream", [False, True])
def test_required_tool_choice_parses_multiple_native_calls(model, stream) -> None:
    content = "\n".join(
        f"<tool_call>{json.dumps({'name': name, 'arguments': {}})}</tool_call>"
        for name in ("IterationReport", "lookup")
    )
    if stream:
        model.llm.create_chat_completion.return_value = iter(
            {"choices": [{"delta": {"content": content[index : index + 3]}}]}
            for index in range(0, len(content), 3)
        )
    else:
        model.llm.create_chat_completion.return_value = {
            "choices": [{"message": {"content": content}}]
        }
    bound = model.bind_tools(TOOLS, tool_choice="required")

    if stream:
        chunks = list(bound.stream("Call both tools."))
        response = chunks[0]
        for chunk in chunks[1:]:
            response += chunk
    else:
        response = bound.invoke("Call both tools.")

    assert response.content == ""
    assert [call["name"] for call in response.tool_calls] == [
        "IterationReport",
        "lookup",
    ]
    grammar = model.llm.create_chat_completion.call_args.kwargs["grammar"]._grammar
    root = next(line for line in grammar.splitlines() if line.startswith("root ::="))
    assert root.endswith(")+")
    assert '"</tool_call>" tool-space' in root
    assert r"tool-space ::= [ \t\n\r]*" in grammar


@pytest.mark.parametrize("tool_choice", [None, "auto", "none", "IterationReport"])
def test_other_tool_choices_do_not_add_native_grammar(model, tool_choice) -> None:
    model.llm.create_chat_completion.return_value = {
        "choices": [{"message": {"content": "Hello!"}}]
    }

    model.bind_tools(TOOLS, tool_choice=tool_choice).invoke("Hello!")

    assert "grammar" not in model.llm.create_chat_completion.call_args.kwargs


def test_required_tool_grammar_preserves_schemas_and_local_refs(model) -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": name,
                "parameters": {
                    "$defs": {
                        "Payload": {
                            "type": "array",
                            "items": {"type": value_type},
                        }
                    },
                    "type": "object",
                    "properties": {"payload": {"$ref": "#/$defs/Payload"}},
                    "required": ["payload"],
                    "additionalProperties": False,
                },
            },
        }
        for name, value_type in (("lookup", "integer"), ("IterationReport", "string"))
    ]
    original = json.loads(json.dumps(tools))
    with patch(
        "llama_langchain_chatmodel.json_schema_to_gbnf", wraps=json_schema_to_gbnf
    ) as convert:
        grammar = model._required_tool_grammar(tools)

    schema = json.loads(convert.call_args.args[0])
    assert tools == original
    assert isinstance(grammar, LlamaGrammar)
    assert len(schema["oneOf"]) == len(tools)
    for index, tool in enumerate(tools):
        reference = f"#/$defs/arguments-{index}"
        alternative = schema["oneOf"][index]
        assert alternative["properties"]["name"] == {"const": tool["function"]["name"]}
        assert alternative["properties"]["arguments"] == {"$ref": reference}
        assert alternative["required"] == ["name", "arguments"]
        assert alternative["additionalProperties"] is False
        parameters = schema["$defs"][f"arguments-{index}"]
        assert parameters["required"] == ["payload"]
        assert parameters["properties"]["payload"] == {
            "$ref": f"{reference}/$defs/Payload"
        }
        assert parameters["$defs"] == tool["function"]["parameters"]["$defs"]
