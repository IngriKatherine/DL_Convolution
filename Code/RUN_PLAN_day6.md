# Day 6 plan: getting the leaderboard above 0.93

The new `train_Matthew.py` / `test_Matthew.py` in this folder are drop-in replacements for the Day 5
scripts. The shared block is still identical between the two, the 15 existing models still load
unchanged (architecture ids were only appended), and the deliverables keep the same format. Copy both
files into `Code/` on the EC2 machine, next to `model_Matthew1..15.pt` and `oof_Matthew1..15.npz`.

## What the analysis showed (out-of-fold predictions of models 1-10, 13,030 train images)

| Change | OOF f1_micro |
|---|---|
| Current, threshold 0.5 (groups A+B) | 0.92777 |
| Per-class thresholds, cross-validated | 0.92698 (worse) |
| Global threshold 0.40 / 0.45 / 0.55 / 0.60 | 0.9278 / 0.9283 / 0.9262 / 0.9240 |
| Decode to the 12 label combinations that exist | 0.9282 to 0.9287 |
| 12-class logistic stacker | 0.9281 to 0.9287 |

Post-processing is worth about 0.001 at most, and that small gain is not consistent. Threshold 0.5 is
already right for f1_micro, so the remaining gain has to come from the models themselves.

Where the 2,033 wrong OOF labels come from: class1 33%, class2 30%, class6 25%, class5 8%,
classes 3 and 4 4% together. About 470 of those errors are confident (p > 0.9 or p < 0.1), which
looks like label noise.

The leaderboard ("validate") has scored about 0.007 below the test split every day:
0.9278 vs 0.9211 and 0.9295 vs 0.9226. Clearing 0.93 on the leaderboard probably needs
about 0.937 on the test split.

## Night 1 (about 4 h): ConvNeXt V2-Tiny, ImageNet-22k, 640x960

    python3 train_Matthew.py --arch convnextv2_tiny_22k --hw 640,960 --first 16 --epochs 10 --soft_labels 0.3 --cutmix 0.5

This uses the same recipe and input size as your best group (convnext_tiny@640x960, OOF f1 0.9282).
The only difference is the backbone, so the finalize printout shows the gain from the backbone alone.
The run trains models 16-20, then finalizes all 20 models. The printout shows each group's weight and a
"without X" line for each group that tells you how much that group adds.

## Night 2 (about 4.5 h for 3 folds, about 7.5 h for 5): ConvNeXt V2-Base, ImageNet-22k, 512x768

    python3 train_Matthew.py --arch convnextv2_base_22k --hw 512,768 --first 21 --epochs 9 --soft_labels 0.3 --cutmix 0.5 --folds 0,1,2

- After epoch 1, the TIMING line gives the real duration. If it is too long, restart with `--hw 448,672`.
- If the GPU runs out of memory, the script turns on `--grad_ckpt` by itself, which is about 25% slower.
- Alternatives: `convnext_small_22k` (about 2x the cost of tiny) and `convnext_base_22k`.

## Optional: full-data refit (each fold model sees only 80% of the train rows)

Run this after the cross-validated run of the same architecture and size, so the group keeps its OOF-based weight:

    python3 train_Matthew.py --arch convnextv2_tiny_22k --hw 640,960 --full --seeds 1 --first 26 --epochs 8 --soft_labels 0.3 --cutmix 0.5

For `--epochs`, use about the best epoch the fold runs reached, plus one.

## Not on by default: `--use_test`

This option also trains on the 2,793 labelled test-split images (21% more data). The exam PDF says
"Use the 'train' to create your model and 'test' to tested", so ask the instructor before using it.
Once models have trained on it, the test-split score is no longer meaningful.

## Practical notes

- Pretrained weights come from dl.fbaipublicfiles.com (official). If that fails, the script falls back to
  the timm copy on huggingface.co. They are downloaded once on first use: about 110 MB for tiny and
  350 MB for base. If neither source works, download the file by hand and pass `--weights_file`.
  The test script never downloads anything.
- Test-script time: Day 5 took 20 min for 15 models. Each new group adds time. If the total grows too
  large, re-finalize with `python3 train_Matthew.py --finalize_only --tta 1`, or move a low-weight group
  (convnext_tiny@512x768 has weight 0.10) out of the folder.
- Model numbers must not collide. Models 1-15 already exist, so new runs start at `--first 16`.
- Citations for the report: ConvNeXt (Liu et al. 2022, https://github.com/facebookresearch/ConvNeXt) and
  ConvNeXt V2 (Woo et al. 2023, https://github.com/facebookresearch/ConvNeXt-V2). Both are already
  cited in the code comments.
