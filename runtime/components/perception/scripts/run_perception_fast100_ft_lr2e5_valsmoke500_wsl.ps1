$ErrorActionPreference = "Stop"

$Script = "/workspace/multiview/Perception/scripts/run_perception_fast100_ft_lr2e5_valsmoke500_wsl.sh"
wsl bash -lc "bash $Script"
