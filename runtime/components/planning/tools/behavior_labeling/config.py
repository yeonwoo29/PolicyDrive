import importlib.util
from pathlib import Path
from typing import Any, Dict


def load_config(config_path: str) -> Dict[str, Any]:
    path = Path(config_path).resolve()
    spec = importlib.util.spec_from_file_location("behavior_labeling_config", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load config from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if hasattr(module, "get_config"):
        cfg = module.get_config()
    elif hasattr(module, "CONFIG"):
        cfg = module.CONFIG
    else:
        raise AttributeError(f"No CONFIG or get_config() in {path}")
    cfg = dict(cfg)
    cfg["_config_path"] = str(path)
    cfg["_repo_root"] = str(path.parents[1])
    return cfg
