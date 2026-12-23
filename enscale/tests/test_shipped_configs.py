"""Smoke test: every shipped YAML config must still parse with the current ConfigV2 schema.

Catches renamed/removed config keys that were not propagated to the example and published configs.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config_v2 import ConfigV2
from load_config_v2 import load_config_v2

CONFIG_DIRS = ["config_examples", "configs_enscale_published", "configs_enscale-t_published", "configs_test", "tests/configs"]
CONFIG_FILES = sorted(p for d in CONFIG_DIRS for p in (ROOT / d).rglob("*.yaml"))


def test_config_files_found():
    assert CONFIG_FILES, f"no YAML configs found under {CONFIG_DIRS}"


@pytest.mark.parametrize("path", CONFIG_FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_shipped_config_loads(path):
    cfg = load_config_v2(str(path))
    assert isinstance(cfg, ConfigV2)
