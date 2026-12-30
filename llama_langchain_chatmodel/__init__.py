import fnmatch
import json
import re
import threading
import uuid
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from llama_cpp import Llama, LlamaGrammar
from llama_cpp.llama_grammar import json_schema_to_gbnf
from pydantic import Field

_TOOL_CALL_PATTERN = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_SPLIT_SHARD_PATTERN = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


class LlamaChatModel(BaseChatModel):
    model: str | None = None
    llm: Llama | None = Field(default=None, exclude=True)
    temperature: float = 0.0
    max_tokens: int = 512
    repeat_penalty: float = 1.2
    seed: int = 42
    n_ctx: int = 4096
    inference_lock: Any = Field(default_factory=threading.Lock, exclude=True)

    def model_post_init(self, __context: Any) -> None:
        if self.llm is not None:
            return
        if self.model is None:
            raise ValueError("Either model or llm must be provided")
        object.__setattr__(self, "llm", self._load_model(self.model, self.n_ctx))

    @staticmethod
    def _select_gguf(
        filenames: Sequence[str], selector: str | None = None
    ) -> tuple[str, list[str]]:
        gguf_files = sorted(
            filename for filename in filenames if filename.lower().endswith(".gguf")
        )
        if selector is not None:
            if any(character in selector for character in "*?["):
                candidates = [
                    filename
                    for filename in gguf_files
                    if fnmatch.fnmatchcase(filename, selector)
                    or fnmatch.fnmatchcase(Path(filename).name, selector)
                ]
            elif "/" in selector or selector.lower().endswith(".gguf"):
                candidates = [
                    filename
                    for filename in gguf_files
                    if filename == selector or Path(filename).name == selector
                ]
            else:
                candidates = [
                    filename
                    for filename in gguf_files
                    if selector.casefold() in Path(filename).name.casefold()
                ]
            if not candidates:
                raise ValueError(f"No GGUF file matches selector {selector!r}")
        else:
            candidates = []
            for preferred in ("Q4_K_M", "Q4_0"):
                candidates = [
                    filename
                    for filename in gguf_files
                    if preferred.casefold() in Path(filename).name.casefold()
                ]
                if candidates:
                    break
            if not candidates:
                candidates = gguf_files
            if not candidates:
                raise ValueError("Hugging Face repository contains no GGUF model files")

        candidate_groups: dict[str, str] = {}
        for filename in candidates:
            shard_match = _SPLIT_SHARD_PATTERN.match(filename)
            group_name = f"{shard_match.group(1)}.gguf" if shard_match else filename
            candidate_groups.setdefault(group_name, filename)
        if selector is not None and len(candidate_groups) > 1:
            raise ValueError(
                f"Multiple GGUF files match selector {selector!r}: "
                f"{sorted(candidate_groups)}"
            )

        candidate = candidate_groups[sorted(candidate_groups)[0]]
        shard_match = _SPLIT_SHARD_PATTERN.match(candidate)
        if shard_match:
            prefix, _, total = shard_match.groups()
            first_shard = f"{prefix}-00001-of-{total}.gguf"
            required_files = [
                f"{prefix}-{index:05d}-of-{total}.gguf"
                for index in range(1, int(total) + 1)
            ]
            missing = [
                filename for filename in required_files if filename not in gguf_files
            ]
            if missing:
                raise ValueError(
                    f"Incomplete split GGUF model; missing files: {missing}"
                )
            return first_shard, required_files

        return candidate, [candidate]

    @classmethod
    def _cached_model_path(
        cls, repo_id: str, selector: str | None, cache_root: Path
    ) -> Path | None:
        repo_cache = cache_root / f"models--{repo_id.replace('/', '--')}"
        main_ref = repo_cache / "refs" / "main"
        if not main_ref.is_file():
            return None
        snapshot = repo_cache / "snapshots" / main_ref.read_text().strip()
        if not snapshot.is_dir():
            return None
        filenames = sorted(
            str(path.relative_to(snapshot)) for path in snapshot.rglob("*.gguf")
        )
        if not filenames:
            return None
        try:
            selected, _ = cls._select_gguf(filenames, selector)
        except ValueError:
            return None
        model_path = snapshot / selected
        return model_path if model_path.is_file() else None

    @classmethod
    def _load_model(cls, model: str, n_ctx: int = 4096) -> Llama:
        model_path = Path(model)
        if model_path.is_file():
            return Llama(model_path=str(model_path), n_ctx=n_ctx)

        repo_id, separator, selector = model.partition(":")
        selector = (selector or None) if separator else None
        try:
            from huggingface_hub import HfApi, hf_hub_download
            from huggingface_hub.constants import HF_HUB_CACHE
        except ImportError as error:
            raise ImportError(
                "Loading Hugging Face models requires huggingface-hub"
            ) from error

        cached_path = cls._cached_model_path(repo_id, selector, Path(HF_HUB_CACHE))
        if cached_path is not None:
            return Llama(model_path=str(cached_path), n_ctx=n_ctx)

        filenames = HfApi().list_repo_files(repo_id, repo_type="model")
        selected, required_files = cls._select_gguf(filenames, selector)
        downloaded_paths = {
            filename: hf_hub_download(repo_id=repo_id, filename=filename)
            for filename in required_files
        }
        return Llama(model_path=downloaded_paths[selected], n_ctx=n_ctx)

    @property
    def _llm_type(self) -> str:
        return "llama-cpp-chat-agent"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: dict[str, Any] | str | bool | None = None,
        **kwargs: Any,
    ) -> Runnable:
        formatted_tools = [convert_to_openai_tool(tool) for tool in tools]

        if tool_choice is not None:
            if tool_choice is True or tool_choice in ("any", "required"):
                if not formatted_tools:
                    raise ValueError("A forced tool choice requires at least one tool")
                tool_choice = "required"
            elif tool_choice is False:
                tool_choice = "none"
            if isinstance(tool_choice, str) and tool_choice not in (
                "auto",
                "none",
                "required",
            ):
                tool_choice = {"type": "function", "function": {"name": tool_choice}}
            kwargs["tool_choice"] = tool_choice

        return self.bind(tools=formatted_tools, **kwargs)

    @staticmethod
    def _content(message: BaseMessage) -> str:
        if isinstance(message.content, str):
            return message.content
        if isinstance(message.content, list):
            text_parts = []
            for block in message.content:
                if isinstance(block, str):
                    text_parts.append(block)
                elif isinstance(block, dict) and block.get("type") == "text":
                    text = block.get("text")
                    if not isinstance(text, str):
                        raise TypeError("Text content blocks must contain string text")
                    text_parts.append(text)
                elif (
                    isinstance(block, dict)
                    and block.get("type") in ("tool_use", "tool_call")
                    and isinstance(message, AIMessage)
                    and message.tool_calls
                ):
                    continue
                else:
                    block_type = (
                        block.get("type")
                        if isinstance(block, dict)
                        else type(block).__name__
                    )
                    raise TypeError(
                        f"Unsupported {type(message).__name__} block: {block_type}"
                    )
            return "".join(text_parts)
        raise TypeError(
            f"{type(message).__name__} content must be text, "
            f"not {type(message.content).__name__}"
        )

    def _format_messages(self, messages: list[BaseMessage]) -> list[dict[str, Any]]:
        formatted: list[dict[str, Any]] = []
        for message in messages:
            content = self._content(message)
            if isinstance(message, SystemMessage):
                formatted.append({"role": "system", "content": content})
            elif isinstance(message, HumanMessage):
                formatted.append({"role": "user", "content": content})
            elif isinstance(message, AIMessage):
                entry: dict[str, Any] = {
                    "role": "assistant",
                    "content": content or None,
                }
                if message.tool_calls:
                    entry["tool_calls"] = [
                        {
                            "id": call["id"],
                            "type": "function",
                            "function": {
                                "name": call["name"],
                                "arguments": json.dumps(call["args"]),
                            },
                        }
                        for call in message.tool_calls
                    ]
                formatted.append(entry)
            elif isinstance(message, ToolMessage):
                formatted.append(
                    {
                        "role": "tool",
                        "tool_call_id": message.tool_call_id,
                        "content": content,
                    }
                )
            else:
                raise TypeError(f"Unsupported message type: {type(message).__name__}")
        return formatted

    @staticmethod
    def _apply_tool_choice(
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        tool_choice: Any,
    ) -> list[dict[str, Any]]:
        if not tools:
            return messages
        if isinstance(tool_choice, dict):
            function = tool_choice.get("function")
            forced_name = function.get("name") if isinstance(function, dict) else None
        elif tool_choice == "required":
            forced_name = None
        else:
            return messages

        if forced_name:
            instruction = (
                f"You must call the {forced_name} tool. Do not answer in natural "
                "language; return a tool call with valid arguments."
            )
        else:
            names = [
                tool.get("function", {}).get("name")
                for tool in tools
                if isinstance(tool.get("function"), dict)
            ]
            instruction = (
                f"You must call at least one of these tools: {', '.join(names)}. "
                "Do not answer in natural language; return a tool call with valid "
                "arguments. Return one or more calls in this format:\n"
                '<tool_call>{"name": "tool_name", "arguments": {}}</tool_call>\n'
                "Choose the appropriate tool name and fill in its arguments "
                "according to its schema. When multiple calls are requested, "
                "return a separate block for every requested call, for example:\n"
                '<tool_call>{"name": "tool_a", "arguments": {}}</tool_call>\n'
                '<tool_call>{"name": "tool_b", "arguments": {}}</tool_call>\n'
                "Include all requested calls before finishing."
            )

        formatted = [dict(message) for message in messages]
        for message in formatted:
            if message["role"] == "system":
                message["content"] = f"{message['content']}\n\n{instruction}"
                break
        else:
            formatted.insert(0, {"role": "system", "content": instruction})
        return formatted

    @staticmethod
    def _required_tool_grammar(tools: list[dict[str, Any]]) -> LlamaGrammar:
        def relocate_refs(value: Any, prefix: str) -> Any:
            if isinstance(value, dict):
                return {
                    key: prefix + item[1:]
                    if key == "$ref" and isinstance(item, str) and item.startswith("#")
                    else relocate_refs(item, prefix)
                    for key, item in value.items()
                }
            if isinstance(value, list):
                return [relocate_refs(item, prefix) for item in value]
            return value

        definitions = {}
        alternatives = []
        for index, tool in enumerate(tools):
            function = tool["function"]
            definition = f"arguments-{index}"
            reference = f"#/$defs/{definition}"
            definitions[definition] = relocate_refs(
                function.get("parameters", {"type": "object"}), reference
            )
            alternatives.append(
                {
                    "type": "object",
                    "properties": {
                        "name": {"const": function["name"]},
                        "arguments": {"$ref": reference},
                    },
                    "required": ["name", "arguments"],
                    "additionalProperties": False,
                }
            )
        grammar = json_schema_to_gbnf(
            json.dumps({"$defs": definitions, "oneOf": alternatives})
        )
        grammar = re.sub(
            r"^root ::= (.+)$",
            r'root ::= tool-space ("<tool_call>" tool-space '
            r'(\1) tool-space "</tool_call>" tool-space)+',
            grammar,
            flags=re.MULTILINE,
        )
        grammar += "\n" + r"tool-space ::= [ \t\n\r]*"
        return LlamaGrammar.from_string(grammar)

    @staticmethod
    def _make_tool_call(name: Any, arguments: Any) -> ToolCall:
        if not isinstance(name, str) or not name:
            raise ValueError("Tool call is missing a valid function name")
        if not isinstance(arguments, dict):
            raise ValueError(f"Tool call arguments for {name!r} must be a JSON object")
        return ToolCall(name=name, args=arguments, id=f"call_{uuid.uuid4().hex}")

    @classmethod
    def _parse_native_tool_calls(cls, content: str) -> tuple[str, list[ToolCall]]:
        matches = list(_TOOL_CALL_PATTERN.finditer(content))
        if content.count("<tool_call>") != len(matches) or content.count(
            "</tool_call>"
        ) != len(matches):
            raise ValueError("Malformed Qwen tool-call tags in model response")

        tool_calls = []
        for match in matches:
            try:
                payload = json.loads(match.group(1))
            except json.JSONDecodeError as error:
                raise ValueError("Malformed JSON in Qwen tool call") from error
            if not isinstance(payload, dict):
                raise ValueError("Qwen tool-call payload must be a JSON object")
            arguments = payload.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        "Malformed JSON in Qwen tool-call arguments"
                    ) from error
            tool_calls.append(cls._make_tool_call(payload.get("name"), arguments))

        return _TOOL_CALL_PATTERN.sub("", content).strip(), tool_calls

    @classmethod
    def _parse_openai_tool_calls(cls, calls: list[dict[str, Any]]) -> list[ToolCall]:
        parsed_calls = []
        for call in calls:
            function = call.get("function")
            if not isinstance(function, dict):
                raise ValueError("Tool call is missing its function object")
            raw_arguments = function.get("arguments", "{}")
            try:
                arguments = (
                    json.loads(raw_arguments)
                    if isinstance(raw_arguments, str)
                    else raw_arguments
                )
            except json.JSONDecodeError as error:
                raise ValueError("Malformed JSON in tool-call arguments") from error
            parsed_call = cls._make_tool_call(function.get("name"), arguments)
            if call.get("id"):
                parsed_call["id"] = call["id"]
            parsed_calls.append(parsed_call)
        return parsed_calls

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        formatted_messages = self._apply_tool_choice(
            self._format_messages(messages),
            kwargs.get("tools"),
            kwargs.get("tool_choice"),
        )
        call_kwargs: dict[str, Any] = {
            "messages": formatted_messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "repeat_penalty": self.repeat_penalty,
            "seed": self.seed,
            "stop": stop,
        }
        call_kwargs.update(kwargs)
        if kwargs.get("tool_choice") == "required" and kwargs.get("tools"):
            call_kwargs["grammar"] = self._required_tool_grammar(kwargs["tools"])

        with self.inference_lock:
            response = self.llm.create_chat_completion(**call_kwargs)

        raw_message = response["choices"][0]["message"]
        content = raw_message.get("content") or ""
        if not isinstance(content, str):
            raise TypeError("llama-cpp returned non-text assistant content")

        content, native_calls = self._parse_native_tool_calls(content)
        openai_calls = self._parse_openai_tool_calls(raw_message.get("tool_calls", []))
        if native_calls and openai_calls:
            raise ValueError(
                "Model returned tool calls in both native and OpenAI formats"
            )

        usage = response.get("usage")
        usage_metadata = None
        if isinstance(usage, dict):
            input_tokens = int(usage.get("prompt_tokens", 0))
            output_tokens = int(usage.get("completion_tokens", 0))
            usage_metadata = {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": int(
                    usage.get("total_tokens", input_tokens + output_tokens)
                ),
            }
        message = AIMessage(
            content=content,
            tool_calls=openai_calls or native_calls,
            usage_metadata=usage_metadata,
            response_metadata={"model_name": response.get("model") or self.model},
        )
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        call_kwargs: dict[str, Any] = {
            "messages": self._apply_tool_choice(
                self._format_messages(messages),
                kwargs.get("tools"),
                kwargs.get("tool_choice"),
            ),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "repeat_penalty": self.repeat_penalty,
            "seed": self.seed,
            "stop": stop,
            "stream": True,
        }
        call_kwargs.update(kwargs)
        call_kwargs["stream"] = True
        if kwargs.get("tool_choice") == "required" and kwargs.get("tools"):
            call_kwargs["grammar"] = self._required_tool_grammar(kwargs["tools"])

        tool_call_start = "<tool_call>"
        pending_text = ""
        native_tool_text: str | None = None
        output_tokens = 0
        seen_tool_names: set[int] = set()
        finish_reason = None
        model_name = self.model
        with self.inference_lock:
            response = self.llm.create_chat_completion(**call_kwargs)
            for response_chunk in response:
                choice = response_chunk["choices"][0]
                delta = choice.get("delta", {})
                content = delta.get("content") or ""
                if not isinstance(content, str):
                    raise TypeError("llama-cpp returned non-text assistant content")
                model_name = response_chunk.get("model") or model_name
                openai_tool_chunks = []
                for tool_call in delta.get("tool_calls") or []:
                    function = tool_call.get("function") or {}
                    tool_index = tool_call.get("index", 0)
                    tool_chunk: dict[str, Any] = {
                        "index": tool_index,
                        "type": "tool_call_chunk",
                    }
                    if tool_call.get("id"):
                        tool_chunk["id"] = tool_call["id"]
                    if function.get("name") and tool_index not in seen_tool_names:
                        tool_chunk["name"] = function["name"]
                        seen_tool_names.add(tool_index)
                    if function.get("arguments") is not None:
                        tool_chunk["args"] = function["arguments"]
                    openai_tool_chunks.append(tool_chunk)
                if openai_tool_chunks:
                    output_tokens += 1
                    chunk = ChatGenerationChunk(
                        message=AIMessageChunk(
                            content="",
                            tool_call_chunks=openai_tool_chunks,
                            response_metadata={"model_name": model_name},
                        )
                    )
                    if run_manager is not None:
                        run_manager.on_llm_new_token("", chunk=chunk)
                    yield chunk
                if content:
                    output_tokens += 1
                if native_tool_text is not None:
                    native_tool_text += content
                elif content:
                    pending_text += content
                    tag_index = pending_text.find(tool_call_start)
                    if tag_index >= 0:
                        visible_text = pending_text[:tag_index]
                        native_tool_text = (
                            tool_call_start
                            + pending_text[tag_index + len(tool_call_start) :]
                        )
                        pending_text = ""
                        if visible_text:
                            chunk = ChatGenerationChunk(
                                message=AIMessageChunk(
                                    content=visible_text,
                                    response_metadata={"model_name": model_name},
                                )
                            )
                            if run_manager is not None:
                                run_manager.on_llm_new_token(visible_text, chunk=chunk)
                            yield chunk
                    else:
                        pending_length = min(
                            len(pending_text), len(tool_call_start) - 1
                        )
                        while pending_length and not tool_call_start.startswith(
                            pending_text[-pending_length:]
                        ):
                            pending_length -= 1
                        visible_text = (
                            pending_text[:-pending_length]
                            if pending_length
                            else pending_text
                        )
                        pending_text = (
                            pending_text[-pending_length:] if pending_length else ""
                        )
                        if visible_text:
                            chunk = ChatGenerationChunk(
                                message=AIMessageChunk(
                                    content=visible_text,
                                    response_metadata={"model_name": model_name},
                                )
                            )
                            if run_manager is not None:
                                run_manager.on_llm_new_token(visible_text, chunk=chunk)
                            yield chunk
                finish_reason = choice.get("finish_reason") or finish_reason

            tool_call_chunks = None
            if native_tool_text is not None:
                pending_text, native_calls = self._parse_native_tool_calls(
                    native_tool_text
                )
                tool_call_chunks = [
                    {
                        "name": call["name"],
                        "args": json.dumps(call["args"]),
                        "id": call["id"],
                        "index": index,
                    }
                    for index, call in enumerate(native_calls)
                ]

            usage_metadata = None
            if finish_reason and isinstance(self.llm.n_tokens, int):
                total_tokens = self.llm.n_tokens
                usage_metadata = {
                    "input_tokens": max(total_tokens - output_tokens, 0),
                    "output_tokens": output_tokens,
                    "total_tokens": total_tokens,
                }
            generation_info = (
                {"finish_reason": finish_reason} if finish_reason else None
            )
            if pending_text or tool_call_chunks or generation_info or usage_metadata:
                chunk = ChatGenerationChunk(
                    message=AIMessageChunk(
                        content=pending_text,
                        tool_call_chunks=tool_call_chunks or [],
                        usage_metadata=usage_metadata,
                        response_metadata={"model_name": model_name},
                    ),
                    generation_info=generation_info,
                )
                if run_manager is not None:
                    run_manager.on_llm_new_token(pending_text, chunk=chunk)
                yield chunk
