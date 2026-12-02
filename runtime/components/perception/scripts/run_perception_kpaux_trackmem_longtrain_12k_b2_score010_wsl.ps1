$ErrorActionPreference = "Stop"

$Script = "/workspace/multiview/Perception/scripts/run_perception_kpaux_trackmem_longtrain_12k_b2_score010_wsl.sh"
wsl bash -lc "bash $Script"
