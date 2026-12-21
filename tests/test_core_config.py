from pathlib import Path

import pytest

from gammeldansk.core import config

ROOT = Path(__file__).parents[1]


def test_all_configs_load():
    paths = sorted((ROOT / "configs").glob("*.toml"))
    assert paths
    for p in paths:
        c = config.load(p)
        assert c.name and c.data.genres
        assert c.model.parameter_count() > 0


def test_unknown_key_rejected(tmp_path):
    p = tmp_path / "x.toml"
    p.write_text('name = "x"\n[model]\nwidht = 3\n')
    with pytest.raises(ValueError, match="widht"):
        config.load(p)


def test_recipe_hash_ignores_checks_but_not_model():
    c = config.from_dict({"name": "x"})
    other = config.replace(c, **{"checks.eval_every": 7})
    assert c.recipe_hash() == other.recipe_hash()
    assert c.recipe_hash() == config.replace(
        c, **{"budget.session_seconds": 9.0}).recipe_hash()
    assert c.recipe_hash() != config.replace(c, **{"model.width": 256}).recipe_hash()


def test_parameter_count_matches_formula():
    spec = config.ModelSpec(vocab=100, width=64, depth=1, heads=1, kv_heads=1,
                            head_dim=64, ff=128)
    expected = 100 * 64 + (2 * 64 + 3 * 64 * 64 + 64 * 64 + 2 * 64 + 3 * 64 * 128) + 64
    assert spec.parameter_count() == expected
