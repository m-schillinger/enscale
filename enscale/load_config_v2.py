import os
from copy import deepcopy
from typing import Dict, Any

import yaml

from config_v2 import ConfigV2, DataPreprocessingV2


class ConfigInheritanceError(Exception):
    pass


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = deepcopy(base)
    for k, v in (override or {}).items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = deepcopy(v)
    return out


def _load_yaml_with_inheritance(path: str, visited=None) -> Dict[str, Any]:
    if visited is None:
        visited = set()

    abs_path = os.path.abspath(path)
    if abs_path in visited:
        raise ConfigInheritanceError(f"Cycle detected in config inheritance at: {abs_path}")
    visited.add(abs_path)

    with open(abs_path, "r") as f:
        doc = yaml.safe_load(f) or {}

    parent = doc.pop("inherits_from", None)
    if not parent:
        return doc

    if not os.path.isabs(parent):
        parent = os.path.join(os.path.dirname(abs_path), parent)

    parent_doc = _load_yaml_with_inheritance(parent, visited=visited)
    return _deep_merge(parent_doc, doc)


def _load_v2_doc(path: str) -> Dict[str, Any]:
    return _load_yaml_with_inheritance(path)


def _normalize_legacy_top_level_keys(doc: Dict[str, Any]) -> Dict[str, Any]:
    """Map legacy top-level keys into structured sections expected by ConfigV2."""
    out = deepcopy(doc)

    # Old names of the local-layers flag/section (configs saved before the rename).
    if "sparse_layers" in out:
        out.setdefault("local_layers", out["sparse_layers"])
        del out["sparse_layers"]
    model = out.get("model")
    if isinstance(model, dict) and "nicolai_layers" in model:
        model.setdefault("use_local_layers", model["nicolai_layers"])
        del model["nicolai_layers"]
    data = out.get("data")
    prep = data.get("preprocessing") if isinstance(data, dict) else None
    if isinstance(prep, dict) and "use_precomputed_hr" in prep:
        prep.setdefault("use_pre_normalized_hr", prep["use_precomputed_hr"])
        del prep["use_precomputed_hr"]

    # Removed top-level inference checkpoint keys (checkpoints are now selected per stage in
    # inference.stages). Saved run configs still contain them, so drop them silently.
    inference = out.get("inference")
    if isinstance(inference, dict):
        for key in ("checkpoint_source", "pretrained_checkpoints", "train_run_dir"):
            inference.pop(key, None)

    general = out.get("general")
    if general is None:
        general = {}
    if not isinstance(general, dict):
        raise TypeError(f"Config section 'general' must be a mapping, got {type(general).__name__}")

    legacy_general_keys = {
        "save_dir_pattern",
        "save_dir_root",
        "save_dir_root_local",
        "save_dir_root_server",
        "save_name",
        "server",
        "resume_epoch",
        "n_visual",
        "seed",
        "print_every_nepoch",
        "sample_every_nepoch",
    }
    for key in legacy_general_keys:
        if key in out:
            if key not in general:
                general[key] = out[key]
            del out[key]

    out["general"] = general
    return out


def _build_config_v2_from_doc(doc: Dict[str, Any]) -> ConfigV2:
    cfg = ConfigV2()
    valid_sections = set(cfg.__dataclass_fields__.keys())

    for section_name, section_values in doc.items():
        if section_name not in valid_sections:
            raise TypeError(f"Unknown v2 config section: {section_name}")

        section = getattr(cfg, section_name)
        section_cls = section.__class__

        if section_values is None:
            section_values = {}

        if isinstance(section_values, section_cls):
            setattr(cfg, section_name, section_values)
        elif isinstance(section_values, dict):
            setattr(cfg, section_name, section_cls(**section_values))
        else:
            raise TypeError(
                f"Config section '{section_name}' must be a mapping, got {type(section_values).__name__}"
            )

    return cfg


def _resolve_inference_stage_paths(doc: Dict[str, Any], config_path: str) -> Dict[str, Any]:
    out = deepcopy(doc)
    inference = out.get("inference")
    if not isinstance(inference, dict):
        return out

    base_dir = os.path.dirname(os.path.abspath(config_path))
    for key in ("stages", "stages_temporal"):
        stages = inference.get(key)
        if not isinstance(stages, list):
            continue
        resolved_stages = []
        for idx, stage in enumerate(stages):
            if not isinstance(stage, dict):
                raise TypeError(f"inference.{key}[{idx}] must be a mapping")
            stage_out = deepcopy(stage)
            config_ref = stage_out.get("config_path")
            if config_ref is not None:
                config_ref = str(config_ref)
                if not os.path.isabs(config_ref):
                    config_ref = os.path.abspath(os.path.join(base_dir, config_ref))
                stage_out["config_path"] = config_ref
            resolved_stages.append(stage_out)
        inference[key] = resolved_stages

    out["inference"] = inference
    return out


def load_config_v2(path: str) -> ConfigV2:
    d = _normalize_legacy_top_level_keys(_resolve_inference_stage_paths(_load_v2_doc(path), path))

    cfg = _build_config_v2_from_doc(d)

    if "preprocessing" in d:
        legacy = d.get("preprocessing") or {}
        if isinstance(legacy, DataPreprocessingV2):
            cfg.data.preprocessing = legacy
        else:
            cfg.data.preprocessing = DataPreprocessingV2(**legacy)

    cfg.preprocessing = cfg.data.preprocessing

    return cfg


def load_train_and_inference_config_v2(train_path: str, inference_path: str) -> ConfigV2:
    train_doc = _load_v2_doc(train_path)
    inference_doc = _resolve_inference_stage_paths(_load_v2_doc(inference_path), inference_path)

    merged = _normalize_legacy_top_level_keys(_deep_merge(train_doc, inference_doc))

    cfg = _build_config_v2_from_doc(merged)

    cfg.preprocessing = cfg.data.preprocessing
    return cfg
