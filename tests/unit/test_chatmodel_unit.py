from langchain_core.language_models import BaseChatModel
from langchain_tests.unit_tests import ChatModelUnitTests

from llama_langchain_chatmodel import LlamaChatModel


class TestLlamaModel(ChatModelUnitTests):
    @property
    def chat_model_class(self) -> type[BaseChatModel]:
        return LlamaChatModel

    @property
    def chat_model_params(self) -> dict:
        return {
            "model": "bartowski/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M",
            "temperature": 0,
        }
