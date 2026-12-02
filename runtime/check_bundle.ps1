$ErrorActionPreference = "Stop"

$RuntimeRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$ComponentRoot = Join-Path $RuntimeRoot "components"
$Required = @(
    "keypoint\two_stage_keypoint.py",
    "clip\clip\clip.py",
    "clip\scripts\clip_gated_autoencoder\pipeline_core.py",
    "clip\scripts\clip_gated_autoencoder\train_clip_gated_vehicle_keypoint_autoencoder.py",
    "Perception\tools\build_2ddet_clip_kp_aux_cache.py",
    "Perception\mmdet3d\models\necks\keypoint_cross_attention.py",
    "Perception\tools\train.py",
    "Perception\tools\test.py",
    "Planning\tools\train.py",
    "Planning\projects\mmdet3d_plugin\models\external_det_adapter.py",
)

foreach ($Relative in $Required) {
    $Path = Join-Path $ComponentRoot $Relative
    if (-not (Test-Path -LiteralPath $Path)) {
        throw "Missing bundle source: $Path"
    }
}

Write-Host "[ok] Required source and execution entry points are present."
Write-Host "[info] Configure runtime\bundle_config.env inside WSL before execution."
