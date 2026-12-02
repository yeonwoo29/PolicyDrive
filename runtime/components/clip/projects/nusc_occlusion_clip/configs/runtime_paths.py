from pathlib import Path

# Edit only these four Linux / WSL paths for a new machine.
CLIP_REPO = Path("/workspace/multiview/CLIP")
CROP_DATASET_ROOT = Path("/data/nuscene/exports/vehicle_crops_trainval_6view")
NUSCENES_ROOT = Path("/data/nuscene")
OUTPUT_ROOT = Path("/workspace/clip")

PROJECT_ROOT = CLIP_REPO / "projects" / "nusc_occlusion_clip"
CONFIG_PATH = PROJECT_ROOT / "configs" / "occlusion_clip.yaml"


def runtime_paths() -> dict[str, str]:
    return {
        "clip_repo": str(CLIP_REPO),
        "crop_dataset_root": str(CROP_DATASET_ROOT),
        "nuscenes_root": str(NUSCENES_ROOT),
        "output_root": str(OUTPUT_ROOT),
        "project_root": str(PROJECT_ROOT),
        "config_path": str(CONFIG_PATH),
    }

