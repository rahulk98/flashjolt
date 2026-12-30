from __future__ import annotations

import pytest

import flashjolt
import flashjolt.cli as cli
from flashjolt.integration import CompressedCacheConfig, CompressedKVCache


def test_flashjolt_import_resolves_lazily():
    assert "JoltCache" not in vars(flashjolt)
    assert "JoltConfig" not in vars(flashjolt)
    assert flashjolt.JoltCache is not None
    assert flashjolt.JoltConfig is not None


def test_joltcache_is_compressed_kv_cache_identity():
    assert flashjolt.JoltCache is CompressedKVCache


def test_joltconfig_is_compressed_cache_config_identity():
    assert flashjolt.JoltConfig is CompressedCacheConfig


def test_flashjolt_getattr_rejects_unknown_name():
    with pytest.raises(AttributeError, match="flashjolt"):
        flashjolt.this_attribute_does_not_exist


def test_packaging_is_a_declared_runtime_dependency():
    from importlib.metadata import requires

    import packaging

    reqs = requires("flashjolt") or []
    assert any(
        r.split(";")[0].strip().lower().startswith("packaging") for r in reqs
    )


@pytest.mark.parametrize("name", ["JoltGeneration", "generate", "make_cache", "model_kv_shape"])
def test_flashjolt_generation_names_resolve_lazily(name):
    assert getattr(flashjolt, name) is not None


def test_joltconfig_rejects_invalid_fused():
    with pytest.raises(ValueError, match="fused"):
        flashjolt.JoltConfig(target_compression_ratio=4.0, fused="bogus")


def test_joltconfig_auto_use_fused_decode_is_true():
    cfg = flashjolt.JoltConfig(target_compression_ratio=4.0, fused="auto")
    assert cfg.use_fused_decode is True


def test_joltconfig_require_use_fused_decode_is_true():
    cfg = flashjolt.JoltConfig(target_compression_ratio=4.0, fused="require")
    assert cfg.use_fused_decode is True


def test_joltconfig_off_use_fused_decode_is_false():
    cfg = flashjolt.JoltConfig(target_compression_ratio=4.0, fused="off")
    assert cfg.use_fused_decode is False


def test_joltconfig_off_is_the_default():
    cfg = flashjolt.JoltConfig(target_compression_ratio=4.0)
    assert cfg.fused == "off"
    assert cfg.use_fused_decode is False


def test_make_cache_builds_config_with_given_ratio():
    cache = flashjolt.make_cache(None, ratio=3.0)
    assert cache.config.target_compression_ratio == 3.0
    assert cache.config.fused == "off"


def test_make_cache_forwards_fused_and_decomposition_and_q_cap():
    cache = flashjolt.make_cache(
        None, ratio=5.0, fused="auto", decomposition="tucker2_partial", q_cap=None,
    )
    assert cache.config.target_compression_ratio == 5.0
    assert cache.config.fused == "auto"
    assert cache.config.decomposition == "tucker2_partial"


def test_make_cache_explicit_config_wins_over_keyword_args():
    explicit = flashjolt.JoltConfig(target_compression_ratio=7.0, fused="auto")
    cache = flashjolt.make_cache(None, ratio=1.0, fused="off", config=explicit)
    assert cache.config is explicit
    assert cache.config.target_compression_ratio == 7.0
    assert cache.config.fused == "auto"


def test_make_cache_invalid_fused_raises_before_any_model_use():
    with pytest.raises(ValueError, match="fused"):
        flashjolt.make_cache(None, ratio=4.0, fused="bogus")


def test_cli_parse_args_defaults():
    ns = cli._parse_args(["--model", "some/model", "--prompt", "hello"])
    assert ns.model == "some/model"
    assert ns.prompt == "hello"
    assert ns.ratio == 4.0
    assert ns.fused == "off"
    assert ns.max_new_tokens == 64
    assert ns.dtype == "auto"
    assert ns.device == "auto"


def test_cli_parse_args_full_vector_overrides_every_default():
    ns = cli._parse_args([
        "--model", "some/model",
        "--prompt", "hello world",
        "--ratio", "8.0",
        "--fused", "require",
        "--max-new-tokens", "32",
        "--dtype", "bfloat16",
        "--device", "cpu",
    ])
    assert ns.model == "some/model"
    assert ns.prompt == "hello world"
    assert ns.ratio == 8.0
    assert ns.fused == "require"
    assert ns.max_new_tokens == 32
    assert ns.dtype == "bfloat16"
    assert ns.device == "cpu"


def test_cli_parse_args_rejects_invalid_fused_choice():
    with pytest.raises(SystemExit):
        cli._parse_args(["--model", "m", "--prompt", "p", "--fused", "bogus"])


def test_cli_parse_args_requires_model_and_prompt():
    with pytest.raises(SystemExit):
        cli._parse_args([])


def test_cli_main_help_exits_zero_without_touching_a_model():
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["--help"])
    assert exc_info.value.code == 0
