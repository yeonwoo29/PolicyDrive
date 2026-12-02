import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np

from .io_utils import load_pickle
from .paths import PathResolver


@dataclass
class SplitBundle:
    split: str
    version: str
    info_path: Path
    infos: List[Dict]
    metadata: Dict


class NuScenesBehaviorDataset:
    def __init__(self, config: Dict, resolver: PathResolver):
        self.config = config
        self.resolver = resolver
        self._split_cache: Dict[str, SplitBundle] = {}
        self._raw_tables: Dict[str, Dict[str, Dict]] = {}

    def load_split(self, split: str) -> SplitBundle:
        if split in self._split_cache:
            return self._split_cache[split]
        info_path = self.resolver.resolve_info_path(split)
        payload = load_pickle(info_path)
        bundle = SplitBundle(
            split=split,
            version=self.config["split_versions"][split],
            info_path=info_path,
            infos=list(payload["infos"]),
            metadata=dict(payload.get("metadata", {})),
        )
        self._split_cache[split] = bundle
        return bundle

    def load_raw_tables(self, version: str) -> Dict[str, Dict]:
        if version in self._raw_tables:
            return self._raw_tables[version]
        root = self.resolver.dataset_root / version
        if not root.exists():
            raise FileNotFoundError(f"Raw nuScenes version path missing: {root}")
        table_names = [
            "sample",
            "scene",
            "log",
            "map",
            "sample_data",
            "ego_pose",
            "sample_annotation",
            "instance",
        ]
        tables: Dict[str, Dict] = {}
        for name in table_names:
            path = root / f"{name}.json"
            if not path.exists():
                continue
            with path.open("r", encoding="utf-8") as f:
                rows = json.load(f)
            tables[name] = {row["token"]: row for row in rows}
        self._raw_tables[version] = tables
        return tables

    def get_scene_name(self, version: str, scene_token: str) -> str:
        scene = self.load_raw_tables(version)["scene"].get(scene_token, {})
        return scene.get("name", "")

    def get_sample(self, version: str, sample_token: str) -> Dict:
        return self.load_raw_tables(version)["sample"][sample_token]

    def get_future_token_chain(
        self, version: str, sample_token: str, max_steps: int
    ) -> List[str]:
        sample_table = self.load_raw_tables(version)["sample"]
        tokens = []
        current = sample_table[sample_token]
        for _ in range(max_steps):
            nxt = current.get("next", "")
            if not nxt:
                break
            current = sample_table[nxt]
            tokens.append(current["token"])
        return tokens

    def get_future_time_deltas(
        self, version: str, sample_token: str, max_steps: int
    ) -> List[float]:
        sample_table = self.load_raw_tables(version)["sample"]
        current = sample_table[sample_token]
        current_timestamp = current["timestamp"]
        deltas = []
        for _ in range(max_steps):
            nxt = current.get("next", "")
            if not nxt:
                break
            current = sample_table[nxt]
            dt = (current["timestamp"] - current_timestamp) / 1e6
            deltas.append(float(dt))
            current_timestamp = current["timestamp"]
        return deltas

    def resolve_camera_path(self, path_like: str) -> Path:
        return self.resolver.resolve_repo_embedded_data_path(path_like)

    def resolve_lidar_path(self, path_like: str) -> Path:
        return self.resolver.resolve_repo_embedded_data_path(path_like)

    def get_split_sizes(self) -> Dict[str, Dict[str, int]]:
        sizes = {}
        for split in self.config["info_pkl_candidates"]:
            bundle = self.load_split(split)
            sizes[split] = {
                "samples": len(bundle.infos),
                "scenes": len({info["scene_token"] for info in bundle.infos}),
            }
        return sizes

    def get_timestamp_seconds(self, info: Dict) -> float:
        return float(info["timestamp"]) / 1e6

    def get_valid_ego_steps(self, info: Dict) -> int:
        if "gt_ego_fut_masks" not in info:
            return 0
        return int(np.sum(np.asarray(info["gt_ego_fut_masks"]) > 0.5))
