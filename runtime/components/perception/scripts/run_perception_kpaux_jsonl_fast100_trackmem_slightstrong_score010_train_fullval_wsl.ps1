$ErrorActionPreference = "Stop"

$Script = "/workspace/multiview/Perception/scripts/run_perception_kpaux_jsonl_fast100_trackmem_slightstrong_score010_train_fullval_wsl.sh"
wsl bash -lc "bash $Script"
