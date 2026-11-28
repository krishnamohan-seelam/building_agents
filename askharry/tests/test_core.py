from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from askharry.core.config import REPO_ROOT, load_config
from askharry.core.registry import Registry


def write(tmp_path, data):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_cfg_1_unknown_keys_and_wrong_types_fail(tmp_path, config_dict):
    assert load_config(write(tmp_path, config_dict)).retrieval.top_k == 5

    config_dict["retrieval"]["top_k"] = "5"
    with pytest.raises(ValidationError):
        load_config(write(tmp_path, config_dict))

    config_dict["retrieval"] = {"top_k": 5, "search": "similarity", "extra": 1}
    with pytest.raises(ValidationError):
        load_config(write(tmp_path, config_dict))


def test_cfg_2_relative_paths_resolve_against_repo_root(tmp_path, config_dict, monkeypatch):
    config_dict["paths"] = {"books_dir": "a/books", "chroma_dir": "a/chroma"}
    path = write(tmp_path, config_dict)
    monkeypatch.chdir(tmp_path)

    config = load_config(path)

    assert config.paths.books_dir == REPO_ROOT / "a" / "books"
    assert config.paths.chroma_dir == REPO_ROOT / "a" / "chroma"


def test_cfg_3_api_key_is_rejected_and_not_echoed(tmp_path, config_dict):
    config_dict["llm"]["api_key"] = "sk-not-a-real-key"
    with pytest.raises(ValidationError) as error:
        load_config(write(tmp_path, config_dict))
    assert "sk-not-a-real-key" not in str(error.value)


def test_shipped_config_is_valid():
    config = load_config(REPO_ROOT / "askharry" / "config.yaml")
    assert config.vectorstore.collection == "harry_potter"


def test_reg_1_unknown_name_lists_valid_names():
    registry = Registry("loader")
    registry.register("alpha")(object)
    registry.register("beta")(object)

    with pytest.raises(ValueError, match="alpha, beta"):
        registry.get("gamma")


def test_shipped_prompt_has_no_copyable_citation_placeholder():
    prompt = load_config(REPO_ROOT / "askharry" / "config.yaml").prompts.system
    assert "[book" not in prompt  # the model copied the word "book" into a real citation
    assert "exactly as it appears" in prompt
