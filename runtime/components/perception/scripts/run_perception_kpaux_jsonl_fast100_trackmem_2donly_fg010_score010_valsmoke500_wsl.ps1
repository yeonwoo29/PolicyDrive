$ErrorActionPreference = "Stop"

$Script = "/workspace/multiview/Perception/scripts/run_perception_kpaux_jsonl_fast100_trackmem_2donly_fg010_score010_valsmoke500_wsl.sh"
wsl bash -lc "bash $Script"
