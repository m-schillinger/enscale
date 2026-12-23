import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from load_config_v2 import ConfigInheritanceError, load_config_v2, load_train_and_inference_config_v2


def test_load_config_v2_supports_inheritance(tmp_path):
    base = tmp_path / "train_base.yaml"
    child = tmp_path / "train_child.yaml"

    base_doc = {
        "general": {"save_name": "base"},
        "data": {
            "type": "pattern",
            "variables": ["tas"],
            "variables_lr": ["tas"],
            "data_dir": "/tmp/data",
            "pattern": {
                "lr_pattern": "{root}/{folder}/{var}_lr{file_suffix}.nc",
                "hr_pattern": "{root}/{folder}/{var}_hr{file_suffix}.nc",
            },
            "train": {"folder": "train", "file_suffix": ""},
            "preprocessing": {
                "norm_method_input": "none",
                "norm_method_output": "none",
            },
        },
    }

    child_doc = {
        "inherits_from": str(base),
        "general": {"save_name": "child"},
        "inference": {
            "data_modes": {
                "test": {
                    "submodes": {
                        "historical": {"folder": "test/historical", "file_suffix": ""},
                        "future": {"folder": "test/future", "file_suffix": ""}
                    }
                }
            }
        },
    }

    base.write_text(yaml.safe_dump(base_doc))
    child.write_text(yaml.safe_dump(child_doc))

    cfg = load_config_v2(str(child))
    assert cfg.general.save_name == "child"
    assert cfg.inference.data_modes.test.submodes["future"].folder == "test/future"
    assert cfg.inference.data_modes.test.submodes["historical"].folder == "test/historical"


def test_load_train_and_inference_config_v2_merges_docs(tmp_path):
    train = tmp_path / "train.yaml"
    infer = tmp_path / "inference.yaml"

    train_doc = {
        "general": {"save_name": "train"},
        "data": {
            "type": "pattern",
            "variables": ["tas"],
            "variables_lr": ["tas"],
            "data_dir": "/tmp/data",
            "pattern": {
                "lr_pattern": "{root}/{folder}/{var}_lr{file_suffix}.nc",
                "hr_pattern": "{root}/{folder}/{var}_hr{file_suffix}.nc",
            },
            "train": {"folder": "train", "file_suffix": ""},
            "preprocessing": {
                "norm_method_input": "none",
                "norm_method_output": "none",
            },
        },
        "inference": {
            "split": "test",
            "submode": "custom_a",
            "data_modes": {
                "inference": {
                    "submodes": {
                        "custom_a": {"folder": "infer/custom_a", "file_suffix": ""}
                    }
                }
            },
        },
    }

    infer_doc = {
        "inherits_from": str(train),
        "inference": {
            "sample_size": 4,
            "split": "inference",
            "submode": "custom_a",
        },
    }

    train.write_text(yaml.safe_dump(train_doc))
    infer.write_text(yaml.safe_dump(infer_doc))

    cfg = load_train_and_inference_config_v2(str(train), str(infer))
    assert cfg.inference.split == "inference"
    assert cfg.inference.sample_size == 4
    assert cfg.inference.data_modes.inference.submodes["custom_a"].folder == "infer/custom_a"
    assert cfg.inference.submode == "custom_a"


def test_load_config_v2_resolves_hierarchical_stage_paths(tmp_path):
    train_cfg = tmp_path / "train_stage.yaml"
    infer_cfg = tmp_path / "hier_eval.yaml"

    train_doc = {
        "general": {"save_name": "stage"},
        "data": {
            "type": "pattern",
            "variables": ["tas"],
            "variables_lr": ["tas"],
            "data_dir": "/tmp/data",
            "pattern": {
                "lr_pattern": "{root}/{folder}/{var}_lr{file_suffix}.nc",
                "hr_pattern": "{root}/{folder}/{var}_hr{file_suffix}.nc",
            },
            "train": {"folder": "train", "file_suffix": ""},
            "preprocessing": {
                "norm_method_input": "none",
                "norm_method_output": "none",
            },
        },
    }
    train_cfg.write_text(yaml.safe_dump(train_doc))

    infer_doc = {
        "inherits_from": str(train_cfg),
        "inference": {
            "hierarchical": True,
            "sample_size": 3,
            "stages": [
                {
                    "name": "coarse",
                    "stage": "coarse",
                    "config_path": "train_stage.yaml",
                    "checkpoint_source": "train_output",
                    "epoch": 99,
                }
            ],
        },
    }
    infer_cfg.write_text(yaml.safe_dump(infer_doc))

    cfg = load_config_v2(str(infer_cfg))
    assert cfg.inference.hierarchical is True
    assert len(cfg.inference.stages) == 1
    assert cfg.inference.stages[0].config_path == str(train_cfg.resolve())
    assert cfg.inference.stages[0].epoch == 99


def test_load_config_v2_drops_removed_top_level_checkpoint_keys(tmp_path):
    # Saved run configs (results/**/config.yaml) still contain these removed keys.
    cfg_path = tmp_path / "saved_run.yaml"
    doc = {
        "general": {"save_name": "old"},
        "inference": {
            "checkpoint_source": None,
            "pretrained_checkpoints": {},
            "train_run_dir": None,
            "split": "test",
        },
    }
    cfg_path.write_text(yaml.safe_dump(doc))

    cfg = load_config_v2(str(cfg_path))
    assert cfg.inference.split == "test"
    for key in ("checkpoint_source", "pretrained_checkpoints", "train_run_dir"):
        assert not hasattr(cfg.inference, key)


def test_load_config_v2_accepts_supported_ensemble_encoding_scheme(tmp_path):
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump({"data": {"ensemble_encoding": {"enabled": True, "scheme": "rcm"}}}))

    cfg = load_config_v2(str(cfg_path))
    assert cfg.data.ensemble_encoding == {"enabled": True, "scheme": "rcm"}


def test_load_config_v2_rejects_unknown_ensemble_encoding_scheme(tmp_path):
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump({"data": {"ensemble_encoding": {"enabled": True, "scheme": "bogus"}}}))

    with pytest.raises(ValueError, match="ensemble_encoding.scheme"):
        load_config_v2(str(cfg_path))


def test_load_config_v2_rejects_legacy_ignore_one_hot_keys(tmp_path):
    # Replaced by data.ensemble_encoding; must not be silently ignored.
    cfg_path = tmp_path / "cfg_legacy.yaml"
    cfg_path.write_text(yaml.safe_dump({"data": {"ignore_one_hot_gcm": True}}))

    with pytest.raises(TypeError):
        load_config_v2(str(cfg_path))


def test_load_config_v2_relative_inherits_from_and_deep_merge(tmp_path):
    (tmp_path / "sub").mkdir()
    base = tmp_path / "base.yaml"
    child = tmp_path / "sub" / "child.yaml"
    base.write_text(yaml.safe_dump({"general": {"save_name": "base", "seed": 7}, "data": {"variables": ["tas", "pr"]}}))
    # relative to the child's directory, not the cwd
    child.write_text(yaml.safe_dump({"inherits_from": "../base.yaml", "general": {"save_name": "child"}}))

    cfg = load_config_v2(str(child))
    assert cfg.general.save_name == "child"
    assert cfg.general.seed == 7  # sibling key kept by deep merge
    assert cfg.data.variables == ["tas", "pr"]


def test_load_config_v2_detects_inheritance_cycle(tmp_path):
    a = tmp_path / "a.yaml"
    b = tmp_path / "b.yaml"
    a.write_text(yaml.safe_dump({"inherits_from": "b.yaml"}))
    b.write_text(yaml.safe_dump({"inherits_from": "a.yaml"}))

    with pytest.raises(ConfigInheritanceError):
        load_config_v2(str(a))
