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
