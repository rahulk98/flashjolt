"""Tests for flashjolt's public surface: the top-level lazy-import shim
(`flashjolt.__getattr__` -> `JoltCache`/`JoltConfig`/`JoltGeneration`/
`generate`/`make_cache`/`model_kv_shape`), config validation reachable
without a model, and a CLI parser smoke test that never touches
`transformers` or a real model.

Run: .venv/bin/python -m pytest tests/test_public_api.py -v
"""

from __future__ import annotations

import pytest

import flashjolt
import flashjolt.cli as cli
from flashjolt.integration import CompressedCacheConfig, CompressedKVCache


# ------------------------------------------------------------- lazy imports


def test_flashjolt_import_resolves_lazily():
    """The bare `import flashjolt` must not eagerly import `integration`/
    `generation` (see `flashjolt/__init__.py`'s `__getattr__` docstring) --
    the attributes only resolve on first access. Confirmed indirectly: the
    module object itself has no `JoltCache`/`JoltConfig` in its `__dict__`
    until accessed (getattr triggers `__getattr__`, which caches nothing
    back onto the module by design -- it re-resolves via a fresh import each
    time, per the source).
    """
    assert "JoltCache" not in vars(flashjolt)
    assert "JoltConfig" not in vars(flashjolt)
    # Access triggers __getattr__ and must resolve without raising.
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
    """Pins the packaging declaration: tensorly 0.9.0's pytorch backend
    imports `packaging` without declaring it (neither do torch/numpy), so a
    bare core install broke without it; the CI wheel-and-boundary job guards
    the import, this guards the declaration."""
    from importlib.metadata import requires

    import packaging  # noqa: F401  - importable because flashjolt declares it

    reqs = requires("flashjolt") or []
    assert any(
        r.split(";")[0].strip().lower().startswith("packaging") for r in reqs
    )


@pytest.mark.parametrize("name", ["JoltGeneration", "generate", "make_cache", "model_kv_shape"])
def test_flashjolt_generation_names_resolve_lazily(name):
    assert getattr(flashjolt, name) is not None


# ------------------------------------------------------- config validation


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


# --------------------------------------------------------------- make_cache
# `make_cache` only needs a model to install capture hooks (`attach=True` +
# `model is not None`); with `model=None` (the default) `CompressedKVCache.
# __init__` skips hook install entirely and still returns a valid, if
# inert, cache object -- so the config-construction contract (the given
# ratio/fused/decomposition/q_cap actually land on `cache.config`) can be
# checked with no model, no transformers import, and no monkeypatching.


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
    """When `config=` is given, `make_cache` passes it through verbatim --
    the `ratio`/`fused`/`decomposition`/`q_cap` keywords are ignored (see
    `make_cache`'s docstring). Uses `fused="auto"`, not "require": this test
    passes `model=None`, and `CompressedKVCache.__init__` now raises
    `FusedFallbackError` at construction time for `fused="require"` combined
    with no model to install the fused adapter on (see
    `test_fused_gate.py`'s require-without-adapter tests) -- an orthogonal
    concern to what this test checks, so it is avoided here rather than
    worked around.
    """
    explicit = flashjolt.JoltConfig(target_compression_ratio=7.0, fused="auto")
    cache = flashjolt.make_cache(None, ratio=1.0, fused="off", config=explicit)
    assert cache.config is explicit
    assert cache.config.target_compression_ratio == 7.0
    assert cache.config.fused == "auto"


def test_make_cache_invalid_fused_raises_before_any_model_use():
    with pytest.raises(ValueError, match="fused"):
        flashjolt.make_cache(None, ratio=4.0, fused="bogus")


# ------------------------------------------------------------------- CLI
# `flashjolt.cli` builds an argparse parser and parses a full arg vector
# without invoking a model. `_parse_args` is the module's exposed argparse
# setup (no separate parser-builder function to import), so it is called
# directly here -- this never imports `transformers` or constructs a model.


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
    """`main(["--help"])` must exit 0 via argparse's own `--help` handling,
    which runs (and raises `SystemExit`) inside `_parse_args` -- the very
    first line of `main()` -- strictly BEFORE any `transformers` import or
    model construction. A full-monolithic-`main()` smoke test that stays
    model-free.
    """
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["--help"])
    assert exc_info.value.code == 0
