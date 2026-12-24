from pathlib import Path

import pytest

from llama_langchain_chatmodel import LlamaChatModel


def test_select_gguf_prefers_q4_k_m_then_q4_0() -> None:
    filenames = [
        "model-f16.gguf",
        "model-Q4_0.gguf",
        "model-Q4_K_M.gguf",
    ]

    assert LlamaChatModel._select_gguf(filenames)[0] == "model-Q4_K_M.gguf"
    assert LlamaChatModel._select_gguf(filenames[:2])[0] == "model-Q4_0.gguf"


def test_select_gguf_supports_quantization_and_file_selectors() -> None:
    filenames = ["Qwen/model-Q4_K_M.gguf", "Qwen/model-Q5_K_M.gguf"]

    assert LlamaChatModel._select_gguf(filenames, "Q5_K_M")[0] == filenames[1]
    assert (
        LlamaChatModel._select_gguf(filenames, "model-Q4_K_M.gguf")[0] == filenames[0]
    )


def test_select_gguf_reports_missing_and_ambiguous_selectors() -> None:
    with pytest.raises(ValueError, match="No GGUF file matches"):
        LlamaChatModel._select_gguf(["model-Q4_K_M.gguf"], "Q8_0")
    with pytest.raises(ValueError, match="Multiple GGUF files match"):
        LlamaChatModel._select_gguf(
            ["small-Q4_K_M.gguf", "large-Q4_K_M.gguf"], "Q4_K_M"
        )


def test_select_gguf_returns_all_split_shards() -> None:
    filenames = [
        "model-00001-of-00002.gguf",
        "model-00002-of-00002.gguf",
    ]

    assert LlamaChatModel._select_gguf(filenames) == (
        "model-00001-of-00002.gguf",
        filenames,
    )


def test_cached_model_path_uses_main_snapshot(tmp_path: Path) -> None:
    repo_cache = tmp_path / "models--bartowski--Qwen"
    snapshot = repo_cache / "snapshots" / "commit-id"
    model_file = snapshot / "Qwen-Q4_K_M.gguf"
    model_file.parent.mkdir(parents=True)
    model_file.touch()
    refs = repo_cache / "refs"
    refs.mkdir()
    (refs / "main").write_text("commit-id")

    assert (
        LlamaChatModel._cached_model_path("bartowski/Qwen", "Q4_K_M", tmp_path)
        == model_file
    )
