import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


def normalize_cross_platform_path(path_str: str) -> str:
    path_str = str(path_str)
    if os.name == "nt":
        if path_str.startswith("/mnt/") and len(path_str) > 6:
            drive = path_str[5]
            rest = path_str[6:]
            path_str = f"{drive.upper()}:{rest.replace('/', os.sep)}"
    else:
        if len(path_str) >= 3 and path_str[1:3] == ":\\":
            drive = path_str[0].lower()
            rest = path_str[2:].replace("\\", "/")
            path_str = f"/mnt/{drive}{rest}"
        elif len(path_str) >= 3 and path_str[1:3] == ":/":
            drive = path_str[0].lower()
            rest = path_str[2:]
            path_str = f"/mnt/{drive}{rest}"
    return path_str


class PathResolver:
    def __init__(self, config: Dict):
        self.config = config
        self.repo_root = Path(config["_repo_root"]).resolve()
        self.path_log: List[Dict[str, str]] = []
        self.dataset_root = self._resolve_existing(
            config["dataset_roots"], "dataset_root", required=True
        )
        self.output_root = self._resolve_output_root(config["output_roots"])
        self.subdirs = {
            name: self.output_root / rel
            for name, rel in config["subdirs"].items()
        }
        for path in self.subdirs.values():
            path.mkdir(parents=True, exist_ok=True)

    def _candidate_paths(self, candidates: Iterable[str]) -> List[Path]:
        paths = []
        for candidate in candidates:
            normalized = normalize_cross_platform_path(candidate)
            path = Path(normalized)
            if not path.is_absolute():
                path = (self.repo_root / path).resolve()
            paths.append(path)
        return paths

    def _resolve_existing(
        self,
        candidates: Iterable[str],
        label: str,
        required: bool = True,
    ) -> Optional[Path]:
        for path in self._candidate_paths(candidates):
            if path.exists():
                self.path_log.append(
                    {"label": label, "selected": str(path), "status": "exists"}
                )
                return path
        if required:
            raise FileNotFoundError(
                f"Unable to resolve {label} from candidates: {list(candidates)}"
            )
        self.path_log.append(
            {"label": label, "selected": "", "status": "missing"}
        )
        return None

    def _resolve_output_root(self, candidates: Iterable[str]) -> Path:
        for path in self._candidate_paths(candidates):
            try:
                path.mkdir(parents=True, exist_ok=True)
            except OSError:
                continue
            self.path_log.append(
                {"label": "output_root", "selected": str(path), "status": "created_or_exists"}
            )
            return path
        raise FileNotFoundError(
            f"Unable to resolve output root from candidates: {list(candidates)}"
        )

    def resolve_info_path(self, split: str) -> Path:
        return self._resolve_existing(
            self.config["info_pkl_candidates"][split],
            f"info_pkl_{split}",
            required=True,
        )

    def resolve_repo_embedded_data_path(self, path_like: str) -> Path:
        raw = normalize_cross_platform_path(path_like)
        raw_path = Path(raw)
        if raw_path.is_absolute() and raw_path.exists():
            return raw_path
        normalized = raw.replace("\\", "/")
        prefixes = [
            "./data/nuscenes/",
            "data/nuscenes/",
            "./data/nuscenes",
            "data/nuscenes",
        ]
        for prefix in prefixes:
            if normalized.startswith(prefix):
                rel = normalized[len(prefix):].lstrip("/")
                remapped = (self.dataset_root / rel).resolve()
                self.path_log.append(
                    {
                        "label": "embedded_repo_path",
                        "selected": str(remapped),
                        "status": f"remapped_from:{path_like}",
                    }
                )
                return remapped
        candidate = raw_path
        if not candidate.is_absolute():
            candidate = (self.repo_root / candidate).resolve()
        return candidate

    def resolve_output_subdir(self, key: str) -> Path:
        return self.subdirs[key]

    def as_report_rows(self) -> List[Tuple[str, str, str]]:
        return [
            (entry["label"], entry["selected"], entry["status"])
            for entry in self.path_log
        ]
