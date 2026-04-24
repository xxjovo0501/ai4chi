$CSV  = "C:\Users\xxjov\OneDrive\Documents\xwechat_files\wxid_oyz7cce9qdxr12_c52c\msg\file\2026-04\combined_track_eval_kaggle (1).csv"
$VAL  = "4,5,18,26,28,40,42,43,47,48,53,54,72,78,83,85"

# -------- item -> (camera view, label side) pairs to train --------
# Every (view, side) combination is saved as its own checkpoint:
#     checkpoints/item{NN}/{view}_{side}.pt
#
# Side items (1,2,3,6,7,9,10,11,12,13,15,16): camera view and body-side are
# MIRRORED (right-cam sees patient's LEFT side, and vice versa), so:
#     right-cam/left-label  ->  predicts L{item}
#     left-cam /right-label ->  predicts R{item}
#
# FB items (4, 5, 8, 14, 17): one camera view (backward for 4,
# forward for the rest) but still TWO label sides, so we train
#     {view}_left.pt  -> predicts L{item}
#     {view}_right.pt -> predicts R{item}
# using the same camera view but different GT.
$SIDE_ITEMS    = @(1,2,3,6,7,9,10,11,12,13,15,16)
$FB_BACK_ITEMS = @(4)
$FB_FWD_ITEMS  = @(5,8,14,17)
$ALL_ITEMS     = 1..17

function Get-PairsForItem($item) {
    if ($SIDE_ITEMS -contains $item) {
        return @(
            @{view="right"; side="left"},
            @{view="left";  side="right"}
        )
    }
    elseif ($FB_BACK_ITEMS -contains $item) {
        return @(
            @{view="backward"; side="left"},
            @{view="backward"; side="right"}
        )
    }
    elseif ($FB_FWD_ITEMS -contains $item) {
        return @(
            @{view="forward"; side="left"},
            @{view="forward"; side="right"}
        )
    }
    else { throw "unknown item $item" }
}

$COMMON = @(
    "--val-csv", $CSV,
    "--loss", "bce",
    "--balance-sampler",
    "--aug-kp-noise", "0.5",
    "--aug-time-mask-prob", "0.0",
    "--n-layers-t", "3",
    "--n-layers-s", "2",
    "--d-temporal", "192",
    "--d-spatial", "48",
    "--dropout", "0.2",
    "--weight-decay", "5e-4",
    "--epochs", "40",
    "--warmup-epochs", "3",
    "--lr", "1.5e-4"
)

# -------- train all items --------
foreach ($ITEM in $ALL_ITEMS) {
    Write-Host "`n================ TRAIN item=$ITEM ================" -ForegroundColor Cyan
    $PAIRS = Get-PairsForItem $ITEM
    foreach ($p in $PAIRS) {
        python train.py --view $p.view --label-side $p.side --item $ITEM @COMMON
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "item=$ITEM view=$($p.view) side=$($p.side) FAILED (exit $LASTEXITCODE)"
        }
    }
}

# -------- inference: all items, one pass per body-side --------
foreach ($ITEM in $ALL_ITEMS) {
    Write-Host "`n================ INFER item=$ITEM ================" -ForegroundColor Green
    foreach ($s in @("left", "right")) {
        python inference.py --item $ITEM `
            --label-side $s `
            --labels-csv $CSV --patients $VAL `
            --out "predictions_item${ITEM}_$s.json"
    }
}
