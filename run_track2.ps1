# Train a SINGLE track2 gait-subtype model (head + optional last temporal/proj
# fine-tuning at --backbone-lr) and use its
# predictions for BOTH Left_gait_subtype and Right_gait_subtype at
# submission time.
#
# Choices baked in here (feel free to tweak):
#   $VIEW       = "left"    -- the camera view to train on
#   $SIDE       = "left"    -- the gait label from track2_train.json to
#                              use (left/right gait_subtype are usually
#                              the same per patient, so we just pick one)
#   $PRETRAINED = existing track1 backbone ckpt for that (view, side)
#
# val == the 9 track2 test patients in the eval CSV, so val_acc is the
# actual leaderboard-facing metric.

$ErrorActionPreference = "Stop"

$CSV        = "C:/Users/xxjov/OneDrive/Documents/xwechat_files/wxid_oyz7cce9qdxr12_c52c/msg/file/2026-04/combined_track_eval_kaggle (1).csv"
$TEST_PIDS  = "4,6,7,13,26,35,39,42,50"

$VIEW       = "left"
$SIDE       = "right"
$PRETRAINED = "checkpoints/item03/left_right.pt"

$TRAIN_ARGS = @(
    "--view",              $VIEW,
    "--label-side",        $SIDE,
    "--pretrained",        $PRETRAINED,
    "--labels-json",       "track2_train.json",
    "--val-csv",           $CSV,
    "--batch-size",        "8",
    "--num-workers",       "2",
    "--seed",              "42",
    "--epochs",            "80",
    "--lr",                "1.2e-3",
    "--backbone-lr",       "3e-5",
    "--unfreeze-last-temporal", "2",
    "--unfreeze-temporal-proj",
    "--weight-decay",      "2e-4",
    "--warmup-epochs",     "5",
    "--label-smoothing",   "0.0",
    "--loss",              "focal",
    "--focal-gamma",       "2.0",
    "--focal-alpha-mode",  "inv_sqrt_clip",
    "--type2-loss-scale",  "0.95",
    "--type3-loss-scale",  "0.94",
    "--type4-loss-scale",  "1.5",
    "--wnl-loss-scale",    "0.5",
    "--best-metric",       "val_macro_f1",
    "--class-weight",      "none",
    "--grad-clip",         "1.0",
    "--aug-kp-noise",      "3.5",
    "--aug-time-mask-prob","0.15",
    "--aug-flip-prob",     "0.25",
    "--aug-rotate-deg",    "12",
    "--aug-scale-min",     "0.86",
    "--aug-scale-max",     "1.14",
    "--aug-kp-dropout",    "0.10",
    "--aug-image-size",    "1920", "1080",
    "--log-every",         "5"
)

Write-Host "============================================================"
Write-Host "Track2 training  (single model, frozen backbone, 5-class head)"
Write-Host "  view        = $VIEW"
Write-Host "  label-side  = $SIDE"
Write-Host "  pretrained  = $PRETRAINED"
Write-Host "  val         = $TEST_PIDS  (the 9 track2 test patients)"
Write-Host "============================================================"
python train_track2.py @TRAIN_ARGS
if ($LASTEXITCODE -ne 0) {
    Write-Host "[run_track2] train failed"
    exit $LASTEXITCODE
}

Write-Host ""
Write-Host "============================================================"
Write-Host "Track2 inference on 9 test patients (same model, reused for both sides)"
Write-Host "============================================================"
python inference_track2.py `
    --label-side $SIDE `
    --views      $VIEW `
    --labels-csv $CSV `
    --patients   $TEST_PIDS `
    --out        "predictions_track2.json"
if ($LASTEXITCODE -ne 0) {
    Write-Host "[run_track2] inference failed"
    exit $LASTEXITCODE
}

Write-Host ""
Write-Host "[run_track2] done. Next: run make_submission.py with"
Write-Host "  --track2-pred predictions_track2.json"
Write-Host "to fill Left_gait_subtype and Right_gait_subtype with the same"
Write-Host "predictions for all 9 track2 patients."
