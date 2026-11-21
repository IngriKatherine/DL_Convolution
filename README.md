# DL_Convolution: Multi-Label Leaf Image Classification

The goal is to use a neural network to tell all the types of images present in each frame, which is a **multi-label classification** problem. Each photo of a leaf can show several of six classes at once, so the target is a 6-element 0/1 vector in the order `[class1, class2, class3, class4, class5, class6]`, trained with **binary cross-entropy (BCE)**. For example, an image with class1 and class3 has the target `[1, 0, 1, 0, 0, 0]`.

The exam instructions are in [`Exam2_v8.pdf`](Exam2_v8.pdf). The full write-up is in [`Exam_report/report_Matthew.pdf`](Exam_report/report_Matthew.pdf).

## Results

The final model is an ensemble of **10 networks**: five ConvNeXt-Tiny CNNs at 640 × 960 and five EVA-02 Base models at 448 × 672 (one per fold of a 5-fold cross-validation), blended 30/70.

| Measure | Micro-F1 |
|---|---|
| Out-of-fold, 13,030 "train" images | **0.9362** |
| Local "test" split, 2,793 images | **0.9327** |
| Leaderboard (hidden set, final submission 11/19) | **0.9294** |
| First valid model (own CNN from scratch, 11/14), for comparison | 0.9128 test / 0.9080 board |

On the test split the final ensemble also reaches macro-F1 0.9263 and a 2.43% wrong-label rate. Class1, the weakest class, improved from F1 0.767 to 0.801.

Two decisions drove most of the gain:

1. **Fine-tuning a pretrained CNN instead of training from scratch** (+0.012 on the test split in one day).
2. **Choosing the last model by how different its mistakes were** from the existing models, not by how strong it looked on paper.

## Data

| | |
|---|---|
| Images | 15,823 JPEG photos of leaves, mostly 4000 × 2672 px (`Data/`) |
| Labels | `excel/plant_pathology_exam2_student.xlsx` (columns `id`, `target`, `split`, `target_class`) |
| Split | 13,030 "train" / 2,793 "test" rows; the leaderboard scores a third, hidden set |
| Label structure | Only 12 label combinations occur; 7.3% of images have more than one class |
| Imbalance | class6 is on 30.7% of images, class4 on 6.8% |

### How progress was measured

- **5-fold cross-validation** on the "train" rows, stratified on the label combination, with the same folds for every model. Every training image gets an out-of-fold (OOF) prediction from a model that never saw it, and **all decisions were made on these OOF predictions**.
- The **"test" rows were only ever predicted**, never trained or tuned on, so they stayed an honest check.
- **Micro-F1 at a 0.5 threshold** is the metric the daily boards report, so epochs and ensembles were chosen by it.
- The leaderboard consistently landed 0.005–0.007 below the local test split, so about 0.937 locally was needed to clear 0.93 on the board.

## Day-by-day progress

| Day | What changed | Local test | Leaderboard |
|---|---|---|---|
| 11/13 | Own CNN from scratch (residual + squeeze-excitation blocks, 11.4M weights) at 320 × 480; 5-fold ensemble; two bugs in the sample code fixed | – | Rejected (missing per-model summary files; test file mismatch) |
| 11/14 | Same models; one summary file per model; the test script reads images exactly like the training cache | 0.9128 | 0.9080 |
| 11/15 | ImageNet-pretrained ConvNeXt-Tiny at 512 × 768; layer-wise LRs, AdamW, warm-up + cosine, EMA; stronger augmentation | 0.9245 | 0.9192 (3rd that day) |
| 11/16 | +5 ConvNeXt-Tiny at 640 × 960 with soft labels, CutMix, 10 epochs; epochs chosen by micro-F1 | 0.9278 | 0.9211 |
| 11/17 | +5 ViT-B/16 at 448 × 672 on background-removed images; grayscale, blur, noise, JPEG and MixUp augmentation | 0.9295 | 0.9226 |
| 11/18 | +5 ConvNeXt V2-Tiny (ImageNet-22k) at 640 × 960; run stopped early and tested before finalizing | 0.9252 | Rejected (test file mismatch) |
| 11/19 | EVA-02 Base (5 folds), lighting augmentation, sharper zoom crops; final ensemble = ConvNeXt-Tiny 640 + EVA-02 | **0.9327** | **0.9294** |

Highlights of each phase:

- **Fix the pipeline first.** The sample code used `torch.reshape` to go from (H, W, C) to (C, H, W), which scrambles pixels (`permute(2, 0, 1)` is correct). It also thresholded raw logits at 0.5 instead of sigmoid probabilities. Training and testing now share one image-loading function, and the training script ends by running the test script and comparing the two outputs label by label.
- **Imbalance and thresholds.** Up-weighting rare classes only traded false positives for recall. Per-class thresholds tuned out-of-fold gave 3.21% wrong labels against 3.19% for a flat 0.5 (tested over 200 random half-splits), so the tuning was fitting noise. Every class uses 0.5 with plain BCE.
- **Overfitting and noisy labels.** On 11/15 the validation BCE bottomed out at epoch 6 while the training loss kept falling, and 42% of class1-only images were misclassified out-of-fold. Soft labels (self-distillation from earlier models' OOF predictions), CutMix/MixUp and fewer epochs addressed both.
- **Diversity over strength.** The OOF errors of the ConvNeXt groups correlated at 0.91–0.94 with each other, while the ViT's correlated at only 0.85–0.87. That made the ViT the weakest model alone but the most useful addition. 58% of the remaining wrong labels were shared by all four groups, which motivated picking a strong *and* different final model: EVA-02 (0.9355 OOF alone, the best group).

## Final model

| | Group B: ConvNeXt-Tiny | Group E: EVA-02 Base/14 |
|---|---|---|
| Type | CNN: depthwise 7 × 7 convs, LayerNorm, inverted bottlenecks | Vision Transformer: 14 × 14 patches, rotary position embedding, SwiGLU |
| Pretraining | ImageNet-1k (torchvision) | Masked image modelling (EVA-CLIP teacher), then ImageNet-22k and 1k at 448 (timm) |
| Weights | 28M | 86.7M |
| Input | 640 × 960 | 448 × 672 (from a 672 × 1008 cache) |
| Files | `model_Matthew6–10.pt` (folds 0–4) | `model_Matthew21–25.pt` (folds 0–4) |
| OOF micro-F1 alone | 0.9282 | 0.9355 |
| Ensemble weight | 0.30 (0.06 per model) | 0.70 (0.14 per model) |

At test time, each model predicts the image and its left-right flip. The 10 models' probabilities are averaged with the weights above (chosen by the lowest OOF BCE of the blend), and every class uses threshold 0.5. An image with no predicted class gets its most likely class when that is the better bet.

A 20-model ensemble (all four groups) scored the same out-of-fold (0.93621 vs 0.93625). The 10-model version was kept because the grader's run takes 22 minutes instead of 41, it doesn't need the background-removal network, and the upload is 1.15 GB instead of 2.3 GB.

### Training settings

| Setting | Value |
|---|---|
| Loss | `BCEWithLogitsLoss` on 6 outputs |
| Targets | Soft: 0.7 (B) or 0.8 (E) × label + the rest × OOF prediction of earlier models |
| Optimizer | AdamW; LR 1e-4 (B) / 5e-5 (E); weight decay 0.05; layer-wise LR decay 0.8 (B) / 0.75 (E) |
| Schedule | Warm-up for 10% of steps, then cosine; 10 epochs; batch 16; mixed precision |
| Regularization | EMA of weights (0.999); stochastic depth 0.1; gradient clipping at norm 5 |
| Mixing | CutMix 0.5 (B) or CutMix 0.3 + MixUp 0.2 (E), off for the last 2 epochs |
| Augmentation | Zoom crop, rotation ±30°, aspect ±15%, flips, colour jitter; (E) also grayscale, blur, noise, JPEG, lighting (colour cast, gamma, shading) |
| Epoch kept | Best OOF micro-F1 at 0.5 for each fold |
| Cross-validation | 5 folds stratified on the label combination, same folds for every model |

## Repository layout

```
DL_Convolution/
├── Exam2_v8.pdf            # exam instructions
├── Exam_report/            # final report (report_Matthew.pdf / .docx)
├── Data/                   # 15,823 leaf images (not tracked)
├── excel/                  # plant_pathology_exam2_student.xlsx: ids, labels, split
├── Code/                   # working folder: train/test scripts, image cache, models, OOF files, logs
│   ├── train_Matthew.py
│   ├── test_Matthew.py
│   ├── logs/               # training and test run logs
│   └── archive/            # original sample code (train_example._pytorch.py, test_to_do_pytorch.py)
├── Final_Scripts/          # final submission: the two scripts + the 10 ensemble models (6–10, 21–25)
├── All Submissions/        # snapshot of each daily submission, day1 (11/13) … day7 (11/19)
├── groupA/                 # models 1–5:   ConvNeXt-Tiny 512 × 768 (11/15)
├── groupC/                 # models 11–15: ViT-B/16 448 × 672, background removed (11/17)
├── groupD/                 # models 16–20: ConvNeXt V2-Tiny 22k 640 × 960 (11/18)
└── results/                # daily boards and leaderboards (.xlsx)
```

Model weights (`*.pt`), OOF predictions (`*.npz`) and images (`*.jpg`) are excluded by `.gitignore`.

## How to run

**Requirements:** Python 3 with a CUDA build of PyTorch and torchvision, plus `opencv-python`, `pandas`, `openpyxl`, `scikit-learn`, `numpy` and `tqdm`. Both scripts install `timm==1.0.31` on their own when an EVA-02 model is used. The final models were trained on a 24 GB GPU.

The scripts expect `Data/` and `excel/` in the parent folder of the directory they run from.

### Test (reproduce the submission)

From the folder that holds the model files (e.g. `Final_Scripts/`):

```bash
python3 test_Matthew.py --path /path/to/DL_Convolution --split test
```

This loads every `model_Matthew*.pt` in the current folder, averages their predictions with the ensemble weights stored in each file, and writes `results_Matthew.xlsx` plus one `summary_MatthewN.txt` per model.

### Train

From inside `Code/`. Model numbers are set with `--first`: fold *k* is saved as `model_Matthew<first+k>.pt`.

```bash
# Group A: ConvNeXt-Tiny 512 × 768, models 1–5 (also provides the soft-label teacher)
python3 train_Matthew.py

# Group B: ConvNeXt-Tiny 640 × 960, models 6–10
python3 train_Matthew.py --arch convnext_tiny --hw 640,960 --first 6 --epochs 10 --soft_labels 0.3 --cutmix 0.5

# Group E: EVA-02 Base/14 448 × 672, models 21–25
python3 train_Matthew.py --arch eva02_base_448 --first 21 --soft_labels 0.2 --cutmix 0.3 --mixup 0.2 --photo 0.3 --cache_scale 1.5

# Re-tune ensemble weights and rewrite results for the models in the folder
python3 train_Matthew.py --finalize_only
```

Other options: `--arch cnn` (own CNN from scratch), `vit_b_16` with `--bg` (background removal), `convnextv2_tiny_22k`, `dinov2_vitb14`, and more. Run `python3 train_Matthew.py --help` for the full list.

A model saved during training gets ensemble weight 0 until the finalize step assigns one, so an interrupted run can't take over the ensemble. The test script warns if the weights don't add up to 1.

## What didn't work

| Idea | Result | Decision |
|---|---|---|
| Own CNN from scratch, 40 epochs | Board 0.9080 vs 0.9192 for a pretrained CNN the next day | Pretrained backbones |
| Up-weighting rare classes in the loss | More false positives; every wrong label costs the same | Plain BCE |
| Per-class thresholds tuned OOF | 3.21% wrong labels vs 3.19% for 0.5 on held-out halves | Flat 0.5 |
| Restricting to the 12 observed label combinations; stacking a second model | At most +0.001, not consistent | Not used |
| ConvNeXt V2-Tiny pretrained on ImageNet-22k | 0.9268 alone, below ConvNeXt-Tiny (0.9282); 10.9 hours to train | Not in the final ensemble |
| ConvNeXt-Tiny 512 × 768 in the ensemble | 0.9316 with it, 0.9319 without | Removed |
| Ensemble weights tuned for micro-F1 | No better than equal weights on held-out folds | Weights by BCE |
| 20 models instead of 10 | 0.93621 vs 0.93625 OOF; 41 vs 22 minutes | 10 models |
| Background removal (ViT group) | Weakest group alone (0.9237); needs U²-Net on the grader | Its role (diversity) taken by EVA-02 |

## Lessons

1. **Check the pipeline before tuning the network.** Two silent bugs in the sample code and a train/test pixel mismatch would each have cost more than any architecture change.
2. **Read the out-of-fold predictions before deciding.** They revealed the overfitting epochs, the class1 problem, the redundant group, and that tuned thresholds were noise.
3. **Diversity beats a stronger copy.** The weakest model (ViT) helped more than a better-pretrained version of the models already in the ensemble.
4. **Make the process safe, not only the model.** Two submissions lost points to process issues, so the final code checks itself: ensemble weights, file versions, and a label-by-label comparison with the test script.

## Key references

- Liu et al. (2022). *A ConvNet for the 2020s* (ConvNeXt). CVPR.
- Fang et al. (2023). *EVA-02: A visual representation for neon genesis*. arXiv:2303.11331.
- Dosovitskiy et al. (2021). *An image is worth 16x16 words* (ViT). ICLR.
- Woo et al. (2023). *ConvNeXt V2*. CVPR.
- Hinton, Vinyals & Dean (2015). *Distilling the knowledge in a neural network*. arXiv:1503.02531.
- Yun et al. (2019). *CutMix*. ICCV. Zhang et al. (2018). *mixup*. ICLR.
- Qin et al. (2020). *U²-Net*. Pattern Recognition.
- Wightman (2019). *PyTorch Image Models (timm)*.

The full reference list is in the report. `train_Matthew.py` and `test_Matthew.py` are based on the course sample code (`train_example._pytorch.py`, `test_to_do_pytorch.py`). Parts of the code, the OOF analysis and the report were developed with assistance from Claude (Anthropic).
