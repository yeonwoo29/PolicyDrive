$ErrorActionPreference = "Stop"

$Script = "/workspace/multiview/Perception/scripts/run_perception_kpaux_jsonl_fast100_train_only_wsl.sh"
wsl bash -lc "bash $Script"
