"""Contract checks for the MathArena model config shipped for Limite 1B - Violetto."""

from __future__ import annotations

from pathlib import Path

import yaml

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs/matharena/limite_1b_violetto.yaml"


def test_matharena_violetto_config_matches_serving_and_matharena_contract() -> None:
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    assert isinstance(config, dict)
    assert config["model"] == "paradigma-inc/limite-1b-violetto"
    assert config["api"] == "custom"
    assert config["base_url"] == "http://localhost:8000/v1"
    assert config["max_tokens"] == 126976
    assert config["temperature"] == 0.6
    assert config["top_p"] == 0.95
    assert config["concurrent_requests"] > 0
    assert config["read_cost"] == 0.0
    assert config["write_cost"] == 0.0
    assert isinstance(config["human_readable_id"], str) and config["human_readable_id"]
    # MathArena's Runner.load_solver_config asserts `n` is never set in a model config.
    assert "n" not in config
    # Omitting api_key_env makes MathArena's custom API client default to "EMPTY" for local vLLM.
    assert "api_key_env" not in config
    other = config["other_params"]
    assert other["open"] is True
    assert other["creator"] == "Paradigma"
    assert other["huggingface_id"] == "paradigma-inc/limite-1b-violetto"
