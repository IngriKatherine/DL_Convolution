# train_Matthew.py
# Based on the course sample code train_example._pytorch.py (LAST UPDATED 11/10/2021, lsdr).
# Changes relative to the sample (bug fixes, caching, augmentation, thresholds, fine-tuning recipe,
# K-fold ensembling, GPU settings) were developed with AI assistance (Claude, Anthropic).
# Pretrained ImageNet weights come from torchvision (https://github.com/pytorch/vision).
#
# Run from inside the Code folder (same convention as the sample):
#   python3 train_Matthew.py                                  # pretrained ConvNeXt-Tiny, 5 folds (default)
#   python3 train_Matthew.py --arch efficientnet_v2_s --first 6   # add 5 more models to the ensemble
#   python3 train_Matthew.py --arch cnn                       # own CNN trained from scratch
#   python3 train_Matthew.py --finalize_only                  # re-tune weights/thresholds, rewrite results
#
# Day 5 additions (with AI assistance, Claude, Anthropic):
#   * more augmentation: grayscale copies (--gray), blur, noise, jpeg re-compression, MixUp (--mixup),
#     random crops keep at least --min_area of the image
#   * background removal (--bg): U^2-Net (Qin et al. 2020, https://github.com/xuebinqin/U-2-Net) with the
#     weights released by rembg (https://github.com/danielgatis/rembg), run in PyTorch on the GPU
#   * vision transformers: vit_b_16 (torchvision, SWAG weights, Singh et al. 2022) and swin_v2_s / swin_v2_b
#     (Liu et al. 2022, arXiv:2111.09883)
#   python3 train_Matthew.py --arch vit_b_16 --hw 448,672 --first 11 --bg --soft_labels 0.2 --cutmix 0.3 --mixup 0.2
#   python3 train_Matthew.py --arch swin_v2_s --hw 640,960 --first 16 --bg --soft_labels 0.2 --cutmix 0.3 --mixup 0.2
#
# Day 4 recipe (adds 5 models, numbers 6-10, to the models 1-5 already in this folder):
#   python3 train_Matthew.py --arch convnext_tiny --hw 640,960 --first 6 --epochs 10 --soft_labels 0.3 --cutmix 0.5
#     --hw 640,960      larger input (a 640x960 image cache is built once)
#     --soft_labels 0.3 self-distillation: target = 0.7 * label + 0.3 * out-of-fold prediction of the
#                       earlier models (oof_Matthew*.npz). Idea: 1st place solution of the Kaggle
#                       Plant Pathology 2020 competition (soft labels against label noise).
#     --cutmix 0.5      CutMix on half of the batches (Yun et al. 2019, arXiv:1905.04899), switched off
#                       for the last --cutmix_off epochs so training ends on clean images.
#
# Day 6 additions (with AI assistance, Claude, Anthropic):
#   * ConvNeXt V1 / V2 pre-trained on ImageNet-22k (official checkpoints of Liu et al. 2022,
#     https://github.com/facebookresearch/ConvNeXt, and Woo et al. 2023, https://github.com/facebookresearch/ConvNeXt-V2;
#     timm copies on the Hugging Face hub as fallback) loaded into a plain-PyTorch ConvNeXt (class ConvNeXt22k)
#     --arch convnextv2_tiny_22k | convnextv2_base_22k | convnext_tiny_22k | convnext_small_22k | convnext_base_22k
#   * --full: train on every train row (no validation fold) after a cross-validated run of the same model
#   * --grad_ckpt (less GPU memory), --weights_file (local checkpoint), --use_test (only if the rules allow it)
#   python3 train_Matthew.py --arch convnextv2_tiny_22k --hw 640,960 --first 16 --epochs 10 --soft_labels 0.3 --cutmix 0.5
#   python3 train_Matthew.py --arch convnextv2_base_22k --hw 512,768 --first 21 --epochs 9 --soft_labels 0.3 --cutmix 0.5
#
# Day 7 (with AI assistance, Claude, Anthropic):
#   * bug fixes: models saved during training have ensemble weight 0 until finalized (an interrupted run can
#     no longer take over the ensemble); Ctrl+C finalizes the models saved so far; ConvNeXt V2 GRN layer
#     without float32 copies (it ran out of GPU memory); finalize runs the test script once (--check for both)
#   * DINOv2 ViT-B/14 (Oquab et al. 2023, arXiv:2304.07193, https://github.com/facebookresearch/dinov2):
#     self-supervised transformer, official weights loaded into a plain-PyTorch copy (class DINOv2)
#   * EVA-02 Base/14 (Fang et al. 2023, arXiv:2303.11331, https://github.com/baaivision/EVA) through timm
#     (https://github.com/huggingface/pytorch-image-models, installed on demand by both scripts): --arch eva02_base_448
#   * augmentation: --photo P (colour cast, gamma, shading, each with probability P) and --cache_scale S
#     (image cache S times the input size, so zoomed crops are reduced, not enlarged, and keep lesion detail)
#   python3 train_Matthew.py --arch eva02_base_448 --first 21 --soft_labels 0.2 --cutmix 0.3 --mixup 0.2 --photo 0.3 --cache_scale 1.5
#   python3 train_Matthew.py --arch dinov2_vitb14  --first 21 --soft_labels 0.2 --cutmix 0.3 --mixup 0.2 --photo 0.3 --cache_scale 1.5
import random
import math
import re
import sys
import gc
import shutil
import subprocess
import copy
import time
import argparse
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.model_selection import StratifiedKFold
import cv2
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, hamming_loss, cohen_kappa_score, matthews_corrcoef
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils import data
from torchvision import transforms
from torchvision import models
from tqdm import tqdm
import os

## folder "Data" images
## folder "excel" excel file , whatever is there is the file
## get the classes from the excel file

OR_PATH = os.getcwd()                 # the Code folder: all output files are left here
PATH = os.path.dirname(OR_PATH)       # the parent directory (holds Data and excel)
DATA_DIR = PATH + os.path.sep + 'Data' + os.path.sep
sep = os.path.sep

SEED = 42
SAVE_MODEL = True
RUN_INFO = {'folds_left': 0, 'printed': False}
mlb = MultiLabelBinarizer()

# Per-architecture training recipe.
#   hw    = (height, width) the network sees         cache = size of the pre-shrunk images it reads
#   llrd  = layer-wise learning-rate decay: each earlier stage of a pretrained backbone gets
#           lr * llrd, so generic low-level filters move less than the new task-specific layers
PRE = dict(hw=(512, 768), cache=(512, 768), epochs=12)
CFG = {
    'cnn':               dict(hw=(320, 480), cache=(384, 576), bs=64, lr=2e-3, wd=2e-2, epochs=40, llrd=1.0),
    'resnet18':          dict(PRE, bs=32, lr=3e-4, wd=1e-2, llrd=1.0),
    'resnet50':          dict(PRE, bs=16, lr=3e-4, wd=1e-2, llrd=1.0),
    'densenet121':       dict(PRE, bs=12, lr=3e-4, wd=1e-2, llrd=1.0),
    'efficientnet_v2_s': dict(PRE, bs=12, lr=3e-4, wd=1e-2, llrd=0.9),
    'efficientnet_v2_m': dict(PRE, bs=8,  lr=3e-4, wd=1e-2, llrd=0.9),
    'convnext_tiny':     dict(PRE, bs=16, lr=1e-4, wd=5e-2, llrd=0.8),
    'convnext_small':    dict(PRE, bs=10, lr=1e-4, wd=5e-2, llrd=0.8),
    'convnext_base':     dict(PRE, bs=8,  lr=8e-5, wd=5e-2, llrd=0.8),
    # Vision transformers. ViT-B/16: 448x672 = 28x42 = 1176 patches (input must be a multiple of 16).
    # Swin-V2 (windowed attention, cost grows linearly with the image size) works at any size.
    'vit_b_16':          dict(hw=(448, 672), cache=(448, 672), epochs=10, bs=8, lr=5e-5, wd=5e-2, llrd=0.75),
    'swin_v2_s':         dict(PRE, epochs=10, bs=8, lr=1e-4, wd=5e-2, llrd=0.8),
    'swin_v2_b':         dict(PRE, epochs=10, bs=6, lr=8e-5, wd=5e-2, llrd=0.8),
    # Day 6: ImageNet-22k ConvNeXt V1 / V2 (official weights loaded into ConvNeXt22k, see the shared block)
    'convnext_tiny_22k':   dict(PRE, epochs=10, bs=16, lr=1e-4, wd=5e-2, llrd=0.8),
    'convnext_small_22k':  dict(PRE, epochs=10, bs=10, lr=8e-5, wd=5e-2, llrd=0.8),
    'convnext_base_22k':   dict(PRE, epochs=10, bs=8,  lr=6e-5, wd=5e-2, llrd=0.8),
    'convnextv2_tiny_22k': dict(PRE, epochs=10, bs=16, lr=1e-4, wd=5e-2, llrd=0.8),
    'convnextv2_base_22k': dict(PRE, epochs=10, bs=8,  lr=6e-5, wd=5e-2, llrd=0.8),
    # Day 7: DINOv2 ViT-B/14 at 448x672 = 32x48 = 1536 patches (input must be a multiple of 14)
    'dinov2_vitb14':       dict(hw=(448, 672), cache=(448, 672), epochs=10, bs=16, lr=5e-5, wd=5e-2, llrd=0.75),
    'eva02_base_448':      dict(hw=(448, 672), cache=(448, 672), epochs=10, bs=16, lr=5e-5, wd=5e-2, llrd=0.75),
}

# ======================= SHARED WITH test_Matthew.py (keep identical) =======================
NICKNAME = "Matthew"

device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
USE_AMP = device != 'cpu'                 # mixed precision on the GPU
NUM_WORKERS = min(8, os.cpu_count() or 1)  # g5.xlarge has 4 vCPUs -> 4 loader processes

# Architectures are stored in the .pt file as an index into this list: only ever APPEND to it.
ARCHS = ['cnn', 'resnet18', 'resnet50', 'efficientnet_v2_s', 'convnext_tiny', 'convnext_small', 'densenet121',
         'convnext_base', 'efficientnet_v2_m', 'vit_b_16', 'swin_v2_s', 'swin_v2_b',
         # Day 6: ConvNeXt V1 / V2 with ImageNet-22k pre-training (see ConvNeXt22k below)
         'convnext_tiny_22k', 'convnext_small_22k', 'convnext_base_22k', 'convnextv2_tiny_22k', 'convnextv2_base_22k',
         # Day 7: DINOv2 ViT-B/14 (see DINOv2 below) and EVA-02 Base (timm, see TIMM_SPECS)
         'dinov2_vitb14', 'eva02_base_448']
DROP_PATH = {'convnext_tiny': 0.1, 'convnext_small': 0.2, 'convnext_base': 0.3,    # stochastic depth
             'convnext_tiny_22k': 0.1, 'convnext_small_22k': 0.2, 'convnext_base_22k': 0.2,
             'convnextv2_tiny_22k': 0.1, 'convnextv2_base_22k': 0.2, 'dinov2_vitb14': 0.1,
             'eva02_base_448': 0.1}
# (Swin-V2 keeps torchvision's own stochastic depth: 0.3 for swin_v2_s, 0.5 for swin_v2_b)
VIT_PATCH = 16          # vit_b_16: input height and width must be multiples of 16

# Background removal: U^2-Net (Qin et al. 2020) with the weights released by rembg
# (https://github.com/danielgatis/rembg), re-implemented below in PyTorch so it runs on the GPU and
# needs no extra package. Models trained with --bg store bg_removed=1 in their .pt file; their images
# get the background blacked out, both when the training cache is built and in the test script.
# Older models (bg_removed=0) are unaffected.
BG_MIN_AREA = 0.05      # if less than 5% of the picture is kept, the mask failed: keep the whole image
BG_MARGIN = 0.02        # grow the mask by 2% of the image size so lesions on the leaf edge are never cut
BG_CHUNK = 4            # images per U^2-Net forward pass (memory)

OLD_CACHE_HW = (384, 576)   # models saved before the cache size was stored inside the .pt file
CACHE_JPEG_QUALITY = 97
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
TTA = True              # test-time augmentation: average flipped views (how many: stored in the .pt files)
FIX_EMPTY = True        # every image has at least one class: repair all-zero rows when that is the better bet


def as_source(hw):
    '''Image source key (height, width, background removed 0/1). Plain (h, w) means background kept.'''
    hw = tuple(int(v) for v in hw)
    return hw if len(hw) == 3 else hw + (0,)


_BG = {}


U2NET_URL = 'https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx'
U2NET_SHA256 = '8d10d2f3bb75ae3b6d527c77944fc5e7dcd94b29809d47a739a7a728a912b491'


class _ConvRelu(nn.Module):
    '''REBNCONV of U^2-Net with its batch norm folded into the convolution (as in the released file).'''
    def __init__(self, cin, cout, dil=1):
        super(_ConvRelu, self).__init__()
        self.conv = nn.Conv2d(cin, cout, 3, padding=dil, dilation=dil)

    def forward(self, x):
        return torch.relu(self.conv(x))


def _up(x, ref):
    return F.interpolate(x, size=ref.shape[2:], mode='bilinear', align_corners=False)


class _RSU(nn.Module):
    '''Residual U-block RSU-L (Qin et al. 2020). levels = L; dilated=True gives RSU-4F (no pooling).'''
    def __init__(self, levels, cin, mid, cout, dilated=False):
        super(_RSU, self).__init__()
        self.levels, self.dilated = levels, dilated
        self.cin = _ConvRelu(cin, cout)
        d = [1, 2, 4, 8] if dilated else [1] * (levels - 1) + [2]
        self.enc = nn.ModuleList([_ConvRelu(cout if i == 0 else mid, mid, d[i]) for i in range(levels)])
        self.dec = nn.ModuleList([_ConvRelu(mid * 2, cout if i == 0 else mid, d[i]) for i in range(levels - 1)])

    def forward(self, x):
        hxin = self.cin(x)
        hs, hx = [], hxin
        for i, layer in enumerate(self.enc):
            if i > 0 and not self.dilated and i < self.levels - 1:
                hx = F.max_pool2d(hx, 2, 2, ceil_mode=True)
            hx = layer(hx)
            hs.append(hx)
        hx = hs[-1]
        for i in range(self.levels - 2, -1, -1):
            hx = self.dec[i](torch.cat([hx, hs[i]], 1))
            if i > 0 and not self.dilated:
                hx = _up(hx, hs[i - 1])
        return hx + hxin


class U2Net(nn.Module):
    '''U^2-Net salient-object network (Qin et al. 2020, https://github.com/xuebinqin/U-2-Net), used for
    background removal with the weights released by rembg (https://github.com/danielgatis/rembg).
    Re-implemented in PyTorch so that it runs on the GPU and needs no extra package.'''
    def __init__(self):
        super(U2Net, self).__init__()
        self.stages = nn.ModuleList([_RSU(7, 3, 32, 64), _RSU(6, 64, 32, 128), _RSU(5, 128, 64, 256),
                                     _RSU(4, 256, 128, 512), _RSU(4, 512, 256, 512, True), _RSU(4, 512, 256, 512, True)])
        self.dstages = nn.ModuleList([_RSU(4, 1024, 256, 512, True), _RSU(4, 1024, 128, 256), _RSU(5, 512, 64, 128),
                                      _RSU(6, 256, 32, 64), _RSU(7, 128, 16, 64)])
        self.side = nn.ModuleList([nn.Conv2d(c, 1, 3, padding=1) for c in (64, 64, 128, 256, 512, 512)])
        self.outconv = nn.Conv2d(6, 1, 1)

    def forward(self, x):
        hs = []
        for i, st in enumerate(self.stages):
            if i > 0:
                x = F.max_pool2d(x, 2, 2, ceil_mode=True)
            x = st(x)
            hs.append(x)
        dec = [hs[5]]
        for j, st in enumerate(self.dstages):
            skip = hs[4 - j]
            x = st(torch.cat([_up(x, skip), skip], 1))
            dec.append(x)
        # dec = [hx6, hx5d, hx4d, hx3d, hx2d, hx1d]
        d1 = self.side[0](dec[5])
        sides = [d1] + [_up(self.side[k](dec[5 - k]), d1) for k in range(1, 6)]
        return torch.sigmoid(self.outconv(torch.cat(sides, 1)))


def _onnx_initializers(raw):
    '''Minimal reader for the weights of an .onnx file (protobuf), so that no onnx package is needed.
    Returns ({name: float32 array}, [(weight name, bias name) of every Conv node in graph order]).'''
    def varint(b, i):
        r = s = 0
        while True:
            c = b[i]
            i += 1
            r |= (c & 0x7F) << s
            s += 7
            if c < 0x80:
                return r, i

    def fields(b):
        i, n = 0, len(b)
        while i < n:
            key, i = varint(b, i)
            f, t = key >> 3, key & 7
            if t == 0:
                v, i = varint(b, i)
            elif t == 2:
                ln, i = varint(b, i)
                v, i = b[i:i + ln], i + ln
            elif t == 1:
                v, i = b[i:i + 8], i + 8
            elif t == 5:
                v, i = b[i:i + 4], i + 4
            else:
                raise ValueError('unsupported protobuf wire type')
            yield f, t, v

    graph = [v for f, t, v in fields(raw) if f == 7][0]              # ModelProto.graph
    tensors, convs = {}, []
    for f, t, v in fields(graph):
        if f == 5:                                                   # GraphProto.initializer (TensorProto)
            dims, name, data, fdata = [], None, None, []
            for g, tt, w in fields(v):
                if g == 1:
                    if tt == 0:
                        dims.append(w)
                    else:                                            # packed dims
                        j = 0
                        while j < len(w):
                            d, j = varint(w, j)
                            dims.append(d)
                elif g == 8:
                    name = w.decode()
                elif g == 9:
                    data = w
                elif g == 4:
                    fdata.append(w)
            arr = np.frombuffer(data, dtype='<f4') if data is not None else np.frombuffer(b''.join(fdata), dtype='<f4')
            tensors[name] = arr.reshape(dims).copy()
        elif f == 1:                                                 # GraphProto.node (NodeProto)
            ins, op = [], None
            for g, tt, w in fields(v):
                if g == 1:
                    ins.append(w.decode())
                elif g == 4:
                    op = w.decode()
            if op == 'Conv':
                convs.append((ins[1], ins[2] if len(ins) > 2 else None))
    return tensors, convs


def load_u2net():
    '''U^2-Net on the device: downloads the released weights once (checked by sha256) into the torch
    hub folder, copies them into the PyTorch module in execution order and checks every shape.'''
    if 'net' in _BG:
        return _BG['net']
    file = os.path.join(os.getcwd(), 'u2net.onnx')     # a copy next to the script is used first
    if not os.path.exists(file):
        folder = os.path.join(torch.hub.get_dir(), 'u2net')
        os.makedirs(folder, exist_ok=True)
        file = os.path.join(folder, 'u2net.onnx')
    if not os.path.exists(file):
        print('Downloading the U^2-Net background-removal weights (176 MB, once) to', file)
        torch.hub.download_url_to_file(U2NET_URL, file + '.part', hash_prefix=None, progress=True)
        os.replace(file + '.part', file)
    import hashlib
    with open(file, 'rb') as fh:
        raw = fh.read()
    if hashlib.sha256(raw).hexdigest() != U2NET_SHA256:
        os.remove(file)
        raise IOError('{} is damaged (checksum mismatch): it was deleted, run again to download it again'.format(file))
    tensors, conv_nodes = _onnx_initializers(raw)
    net = U2Net()
    order = []                                       # the module's convolutions in execution order
    hooks = [m.register_forward_hook(lambda m, i, o: order.append(m)) for m in net.modules() if isinstance(m, nn.Conv2d)]
    with torch.no_grad():
        net(torch.zeros(1, 3, 64, 64))
    for h in hooks:
        h.remove()
    if len(order) != len(conv_nodes):
        raise RuntimeError('U^2-Net: {} convolutions in the module, {} in the file'.format(len(order), len(conv_nodes)))
    with torch.no_grad():
        for m, (wn, bn) in zip(order, conv_nodes):
            w, b = torch.from_numpy(tensors[wn]), torch.from_numpy(tensors[bn])
            if w.shape != m.weight.shape or b.shape != m.bias.shape:
                raise RuntimeError('U^2-Net: weight shape mismatch {} vs {}'.format(tuple(w.shape), tuple(m.weight.shape)))
            m.weight.copy_(w)
            m.bias.copy_(b)
    _BG['net'] = net.to(device).eval()
    return _BG['net']


def background_masks(x):
    '''x: uint8 RGB batch (N, 3, H, W) on the device -> leaf mask (N, 1, H, W) in 0..1, computed like
    rembg does for U^2-Net (320x320 input, scaled by the image maximum, ImageNet normalisation,
    min-max scaled output), in float32 without TF32 so the same image always gives the same mask.'''
    net = load_u2net()
    n, _, h, w = x.shape
    with torch.no_grad(), torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True, allow_tf32=False):
        prev = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            z = F.interpolate(x.float(), size=(320, 320), mode='bilinear', align_corners=False, antialias=True)
            z = z / z.amax(dim=(1, 2, 3), keepdim=True).clamp_min(1.0)
            z = (z - torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)) / torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
            # 4 images at a time: U^2-Net keeps large full-resolution activations (about 1 GB per 4 images)
            p = torch.cat([net(z[i:i + BG_CHUNK]) for i in range(0, n, BG_CHUNK)])
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev
        lo = p.amin(dim=(1, 2, 3), keepdim=True)
        hi = p.amax(dim=(1, 2, 3), keepdim=True)
        p = (p - lo) / (hi - lo).clamp_min(1e-6)
        return F.interpolate(p, size=(h, w), mode='bilinear', align_corners=False).clamp(0, 1)


def remove_background_batch(x):
    '''x: uint8 RGB batch (N, 3, H, W) on the device -> same batch with everything but the leaf black.
    The mask is grown by BG_MARGIN of the image size (so lesions on the leaf edge are never cut) and
    softened; if the mask keeps less than BG_MIN_AREA of the picture it failed and the image is kept.'''
    m = background_masks(x)
    h, w = x.shape[2:]
    k = max(3, int(round(BG_MARGIN * max(h, w)))) | 1               # odd kernel size
    with torch.no_grad():
        m = (m > 0.5).float()                                           # leaf or not: no half-dimmed areas
        keep_all = (m.mean(dim=(1, 2, 3)) < BG_MIN_AREA).view(-1, 1, 1, 1)
        m = F.max_pool2d(m, k, 1, k // 2)                               # dilation
        m = F.avg_pool2d(F.pad(m, [k // 2] * 4, mode='replicate'), k, 1)  # soft edge
        m = torch.where(keep_all, torch.ones_like(m), m)
        return (x.float() * m + 0.5).clamp(0, 255).to(torch.uint8)


def jpeg_roundtrip(img_rgb):
    '''RGB uint8 -> the same image after one quality-CACHE_JPEG_QUALITY jpg encode/decode (as in the cache).'''
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    bgr = cv2.imdecode(cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, CACHE_JPEG_QUALITY])[1], cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def finish_background(xs, sources):
    '''Loader output for the test split -> model input. For each background-removed source the loader
    delivers the plain resized images; here the leaf is cut out on the GPU and the result goes through
    the same single jpg encode/decode as the training cache, so the model sees exactly the cached pixels.'''
    out = []
    for x, src in zip(xs, sources):
        if src[2]:
            y = remove_background_batch(x.to(device)).permute(0, 2, 3, 1).cpu().numpy()
            y = np.stack([jpeg_roundtrip(np.ascontiguousarray(im)) for im in y])
            x = torch.from_numpy(y).permute(0, 3, 1, 2).contiguous()
        out.append(x)
    return out


def load_images(file, hws, jpeg=True):
    '''Original jpg -> one RGB uint8 array per requested source (height, width[, background removed]).
    Used to build the training cache and by the test script, so both see identical pixels.
    For a background-removed source the image is returned resized only: the caller cuts out the leaf
    on the GPU (remove_background_batch) and then applies the jpg encode/decode (jpeg_roundtrip).'''
    reduced = cv2.imread(file, cv2.IMREAD_REDUCED_COLOR_2)      # decode at half size: about 2x faster
    full = None
    out = []
    for src in hws:
        src = as_source(src)
        hw = src[:2]
        img = reduced
        if img is None or min(img.shape[:2]) < hw[0]:
            if full is None:
                full = cv2.imread(file, cv2.IMREAD_COLOR)
            img = full
        if img is None:
            raise FileNotFoundError(file)
        if img.shape[0] > img.shape[1]:                         # portrait -> landscape
            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        img = cv2.resize(img, (hw[1], hw[0]), interpolation=cv2.INTER_AREA)
        if src[2]:
            # background removal runs on the GPU in the main process (remove_background_batch);
            # the loader only delivers the plain resized image for this source
            out.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            continue
        # The training cache stores this image as a quality-97 jpg. Do the same encode/decode here so
        # that the test script feeds the models exactly the pixels they were trained and tuned on.
        # (jpeg=False is used only when writing the cache file itself, which does the single encode.)
        if jpeg:
            img = cv2.imdecode(cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, CACHE_JPEG_QUALITY])[1], cv2.IMREAD_COLOR)
        out.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    return out


#---- Define the model ---- #

class SE(nn.Module):
    '''Squeeze-and-Excitation: lets the block re-weight its channels.'''
    def __init__(self, ch, r=8):
        super(SE, self).__init__()
        self.fc1 = nn.Conv2d(ch, ch // r, 1)
        self.fc2 = nn.Conv2d(ch // r, ch, 1)

    def forward(self, x):
        w = x.mean((2, 3), keepdim=True)
        w = torch.sigmoid(self.fc2(torch.relu(self.fc1(w))))
        return x * w


class Block(nn.Module):
    '''Residual block: two 3x3 convolutions + SE, with a skip connection.'''
    def __init__(self, cin, cout, stride):
        super(Block, self).__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.se = SE(cout)
        self.act = nn.ReLU(inplace=True)
        self.short = None
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(
                nn.AvgPool2d(stride, ceil_mode=True, count_include_pad=False) if stride != 1 else nn.Identity(),
                nn.Conv2d(cin, cout, 1, bias=False),
                nn.BatchNorm2d(cout))
        nn.init.zeros_(self.bn2.weight)     # each block starts as the identity: stabler training

    def forward(self, x):
        y = self.act(self.bn1(self.conv1(x)))
        y = self.se(self.bn2(self.conv2(y)))
        return self.act(y + (x if self.short is None else self.short(x)))


class CNN(nn.Module):
    '''Own CNN trained from scratch: 3-conv stem + 4 residual stages + avg/max pooled head.'''
    def __init__(self, outputs, widths=(64, 128, 256, 512), depths=(2, 2, 2, 2), drop=0.3):
        super(CNN, self).__init__()

        def cba(cin, cout, stride):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False),
                                 nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

        self.stem = nn.Sequential(cba(3, 32, 2), cba(32, 32, 1), cba(32, widths[0], 1))
        blocks = []
        cin = widths[0]
        for w, d in zip(widths, depths):
            for i in range(d):
                blocks.append(Block(cin, w, 2 if i == 0 else 1))
                cin = w
        self.stages = nn.Sequential(*blocks)
        self.drop = nn.Dropout(drop)
        self.linear = nn.Linear(2 * cin, outputs)

    def forward(self, x):
        x = self.stages(self.stem(x))
        x = torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1)
        return self.linear(self.drop(x))


class ViT(nn.Module):
    '''Vision Transformer ViT-B/16 (torchvision) for any rectangular input size.
    Pretrained weights: SWAG end-to-end (weakly supervised on Instagram images, fine-tuned on
    ImageNet at 384x384; Singh et al. 2022, arXiv:2201.08371). The image is cut into 16x16 patches
    (patch embedding = one 16x16 stride-16 convolution); the learned position embedding of the
    24x24 pretraining grid is resized (bicubic) to the grid of the image size used here.'''
    def __init__(self, outputs, img_hw, pretrained):
        super(ViT, self).__init__()
        gh, gw = int(img_hw[0]) // VIT_PATCH, int(img_hw[1]) // VIT_PATCH
        if pretrained:
            vit = models.vit_b_16(weights='IMAGENET1K_SWAG_E2E_V1')
            pe = vit.encoder.pos_embedding.data
            g = int(round(math.sqrt(pe.shape[1] - 1)))
            grid = pe[:, 1:].reshape(1, g, g, -1).permute(0, 3, 1, 2)
            grid = F.interpolate(grid, size=(gh, gw), mode='bicubic', align_corners=False)
            pe = torch.cat([pe[:, :1], grid.permute(0, 2, 3, 1).reshape(1, gh * gw, -1)], 1)
        else:
            vit = models.vit_b_16(weights=None)
            pe = torch.zeros(1, 1 + gh * gw, vit.hidden_dim)
        vit.encoder.pos_embedding = nn.Parameter(pe)
        vit.heads.head = nn.Linear(vit.hidden_dim, outputs)
        self.vit = vit

    def forward(self, x):
        v = self.vit
        x = v.conv_proj(x)                                  # (N, 768, H/16, W/16): patch embedding
        x = x.flatten(2).transpose(1, 2)                    # (N, tokens, 768)
        x = torch.cat([v.class_token.expand(x.shape[0], -1, -1), x], 1)
        x = v.encoder.dropout(x + v.encoder.pos_embedding)
        x = v.encoder.ln(v.encoder.layers(x))
        return v.heads(x[:, 0])                             # class token -> 6 outputs


# ---- ConvNeXt V1 / V2 with ImageNet-22k pre-training ----
# torchvision only ships ConvNeXt weights trained on ImageNet-1k (1.3M images). The official ConvNeXt
# (Liu et al. 2022, arXiv:2201.03545, https://github.com/facebookresearch/ConvNeXt) and ConvNeXt V2
# (Woo et al. 2023, arXiv:2301.00808, https://github.com/facebookresearch/ConvNeXt-V2) releases include
# models pre-trained on ImageNet-22k (14M images; V2 also FCMAE self-supervised) and fine-tuned on
# ImageNet-1k at 384x384, which transfer better to fine-grained images such as leaf lesions.
# The network below is written in plain PyTorch with the SAME parameter names as the official code, so
# those checkpoints load unchanged (timm-format copies of them, e.g. from the Hugging Face hub, are
# renamed on load). Weights are only downloaded for training; the test script reads them from the .pt.
# name: (version, blocks per stage, channels per stage, official checkpoint, timm / Hugging Face name)
CNX_SPECS = {
    'convnext_tiny_22k':   (1, (3, 3, 9, 3), (96, 192, 384, 768), 'convnext/convnext_tiny_22k_1k_384.pth',
                            'convnext_tiny.fb_in22k_ft_in1k_384'),
    'convnext_small_22k':  (1, (3, 3, 27, 3), (96, 192, 384, 768), 'convnext/convnext_small_22k_1k_384.pth',
                            'convnext_small.fb_in22k_ft_in1k_384'),
    'convnext_base_22k':   (1, (3, 3, 27, 3), (128, 256, 512, 1024), 'convnext/convnext_base_22k_1k_384.pth',
                            'convnext_base.fb_in22k_ft_in1k_384'),
    'convnextv2_tiny_22k': (2, (3, 3, 9, 3), (96, 192, 384, 768), 'convnext/convnextv2/im22k/convnextv2_tiny_22k_384_ema.pt',
                            'convnextv2_tiny.fcmae_ft_in22k_in1k_384'),
    'convnextv2_base_22k': (2, (3, 3, 27, 3), (128, 256, 512, 1024), 'convnext/convnextv2/im22k/convnextv2_base_22k_384_ema.pt',
                            'convnextv2_base.fcmae_ft_in22k_in1k_384'),
}
CNX_WEIGHTS_FILE = {}   # arch -> local checkpoint file (train script option --weights_file), else downloaded
from torchvision.ops import StochasticDepth     # per-image stochastic depth (drop path)
import torch.utils.checkpoint


class _LayerNorm2d(nn.LayerNorm):
    '''LayerNorm over the channels of an (N, C, H, W) tensor (the "channels_first" LayerNorm of ConvNeXt).'''
    def forward(self, x):
        return F.layer_norm(x.permute(0, 2, 3, 1), self.normalized_shape, self.weight, self.bias,
                            self.eps).permute(0, 3, 1, 2)


class _GRN(nn.Module):
    '''Global Response Normalization (ConvNeXt V2): each channel is scaled by its spatial L2 norm relative
    to the mean over channels. Input (N, H, W, C).
    out = gamma * (x * nx) + beta + x  is computed as  x * (1 + gamma * nx) + beta  (the same formula), with
    the norm accumulated in float32 (no fp16 overflow) but without float32 copies of x: the earlier version
    kept about 5x the size of x per block for the backward pass under mixed precision, which made
    convnextv2 run out of GPU memory at 640x960 and need the slower gradient checkpointing.'''
    def __init__(self, dim):
        super(_GRN, self).__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, dim))

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            gx = torch.linalg.vector_norm(x, ord=2, dim=(1, 2), keepdim=True, dtype=torch.float32)
            nx = gx / (gx.mean(dim=-1, keepdim=True) + 1e-6)              # (N, 1, 1, C): small
            scale = (1 + self.gamma.float() * nx).to(x.dtype)
            return x * scale + self.beta.to(x.dtype)


class _CNXBlock(nn.Module):
    '''ConvNeXt block: 7x7 depth-wise conv -> LayerNorm -> 1x1 (4x wider) -> GELU [-> GRN in V2] -> 1x1,
    [x layer scale in V1], stochastic depth, residual connection.'''
    def __init__(self, dim, drop_path, version):
        super(_CNXBlock, self).__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.grn = _GRN(4 * dim) if version == 2 else None
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(1e-6 * torch.ones(dim)) if version == 1 else None
        self.drop_path = StochasticDepth(drop_path, 'row')

    def forward(self, x):
        y = self.dwconv(x).permute(0, 2, 3, 1)          # (N, H, W, C)
        y = self.act(self.pwconv1(self.norm(y)))
        if self.grn is not None:
            y = self.grn(y)
        y = self.pwconv2(y)
        if self.gamma is not None:
            y = self.gamma * y
        return x + self.drop_path(y.permute(0, 3, 1, 2))


class ConvNeXt22k(nn.Module):
    '''ConvNeXt V1 / V2 (official layout and parameter names): stem (4x4 stride-4 conv + LayerNorm), then
    4 stages of blocks with a LayerNorm + 2x2 stride-2 conv between them, global average pool, LayerNorm,
    linear head (6 outputs here). Works at any input size.'''
    def __init__(self, arch, outputs, drop_path=0.0):
        super(ConvNeXt22k, self).__init__()
        version, depths, dims = CNX_SPECS[arch][:3]
        self.downsample_layers = nn.ModuleList(
            [nn.Sequential(nn.Conv2d(3, dims[0], kernel_size=4, stride=4), _LayerNorm2d(dims[0], eps=1e-6))] +
            [nn.Sequential(_LayerNorm2d(dims[i], eps=1e-6), nn.Conv2d(dims[i], dims[i + 1], kernel_size=2, stride=2))
             for i in range(3)])
        rates = torch.linspace(0, drop_path, sum(depths)).tolist()   # stochastic depth grows with depth
        self.stages, k = nn.ModuleList(), 0
        for i in range(4):
            self.stages.append(nn.Sequential(*[_CNXBlock(dims[i], rates[k + j], version) for j in range(depths[i])]))
            k += depths[i]
        self.norm = nn.LayerNorm(dims[-1], eps=1e-6)
        self.head = nn.Linear(dims[-1], outputs)
        self.grad_ckpt = False          # training option: recompute block activations (less GPU memory)

    def forward(self, x):
        for down, stage in zip(self.downsample_layers, self.stages):
            x = down(x)
            if self.grad_ckpt and self.training:
                for blk in stage:
                    x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = stage(x)
        return self.head(self.norm(x.mean((-2, -1))))


def _cnx_official_names(sd):
    '''Checkpoint state_dict (official or timm layout) -> official parameter names, without the
    1000-class ImageNet head.'''
    for key in ('model', 'state_dict', 'model_ema'):
        if key in sd and isinstance(sd[key], dict):
            sd = sd[key]
            break
    sd = {(k[7:] if k.startswith('module.') else k): v for k, v in sd.items()}
    timm_layout = 'stem.0.weight' in sd or 'head.fc.weight' in sd
    out = {}
    for k, v in sd.items():
        if timm_layout:                                              # timm layout -> official layout
            k = k.replace('stem.', 'downsample_layers.0.')
            k = re.sub(r'stages\.(\d+)\.downsample\.(\d+)\.', r'downsample_layers.\1.\2.', k)
            k = re.sub(r'stages\.(\d+)\.blocks\.(\d+)\.', r'stages.\1.\2.', k)
            k = k.replace('conv_dw', 'dwconv').replace('mlp.fc1', 'pwconv1').replace('mlp.fc2', 'pwconv2')
            if 'mlp.grn' in k:
                k = k.replace('mlp.grn.weight', 'grn.gamma').replace('mlp.grn.bias', 'grn.beta')
                v = v.reshape(1, 1, 1, -1)
            k = k.replace('head.norm.', 'norm.').replace('head.fc.', 'head.')
        if k.startswith('head.'):
            continue
        out[k] = v
    return out


def load_convnext22k_weights(net, arch):
    '''Copies the ImageNet-22k checkpoint of `arch` into `net` (every tensor except the head is checked).
    Source: the file given with --weights_file, else the official release (dl.fbaipublicfiles.com), else
    the timm copy on the Hugging Face hub. Downloads are kept in the torch hub folder.'''
    file = CNX_WEIGHTS_FILE.get(arch)
    if not file:
        folder = os.path.join(torch.hub.get_dir(), 'checkpoints')
        os.makedirs(folder, exist_ok=True)
        official, timm_name = CNX_SPECS[arch][3], CNX_SPECS[arch][4]
        hf = 'https://huggingface.co/timm/{}/resolve/main/'.format(timm_name)
        urls = [('https://dl.fbaipublicfiles.com/' + official, os.path.join(folder, os.path.basename(official))),
                (hf + 'pytorch_model.bin', os.path.join(folder, timm_name + '.bin')),
                (hf + 'model.safetensors', os.path.join(folder, timm_name + '.safetensors'))]
        errors = []
        for url, dst in urls:
            if os.path.exists(dst):
                file = dst
                break
            try:
                print('Downloading the ImageNet-22k weights of {} from {}'.format(arch, url))
                torch.hub.download_url_to_file(url, dst + '.part', progress=True)
                os.replace(dst + '.part', dst)
                file = dst
                break
            except Exception as e:                                   # try the next source
                errors.append('{}: {}'.format(url, e))
        if not file:
            raise IOError('Could not download the weights of {}:\n  {}\n  Download one of these files by hand and '
                          'pass it with --weights_file.'.format(arch, '\n  '.join(errors)))
    if file.endswith('.safetensors'):
        from safetensors.torch import load_file      # pip install safetensors (only needed for this source)
        sd = load_file(file)
    else:
        try:
            sd = torch.load(file, map_location='cpu', weights_only=True)
        except TypeError:                   # torch < 1.13 has no weights_only
            sd = torch.load(file, map_location='cpu')
        except Exception:                   # older checkpoints may pickle extra objects next to the weights
            sd = torch.load(file, map_location='cpu', weights_only=False)
    sd = _cnx_official_names(sd)
    own = net.state_dict()
    bad = [k for k, v in sd.items() if k not in own or tuple(own[k].shape) != tuple(v.shape)]
    missing = [k for k in own if k not in sd and not k.startswith('head.')]
    if bad or missing:
        raise RuntimeError('{} does not match {}: unexpected/mis-shaped {} ..., missing {} ...'.format(
            file, arch, bad[:5], missing[:5]))
    net.load_state_dict(sd, strict=False)
    print('Loaded ImageNet-22k weights for {} from {} ({} tensors)'.format(arch, file, len(sd)))


# ---- DINOv2 ViT-B/14 (Oquab et al. 2023, arXiv:2304.07193, https://github.com/facebookresearch/dinov2) ----
# Self-supervised Vision Transformer pre-trained on 142M curated images (LVD-142M). Its patch features are
# known to be strong for fine-grained detail, and as a transformer it makes different mistakes from the
# ConvNeXt models, which is what the ensemble needs. Written in plain PyTorch with the same parameter names
# as the official release (and timm), so the official checkpoint loads unchanged. Patch size 14: the input
# height and width must be multiples of 14 (448x672 = 32x48 = 1536 patches). Head: class token and the mean
# of the patch tokens (after the final LayerNorm), concatenated -> 6 outputs.
DINO_SPECS = {
    # name: (width, depth, heads, official checkpoint, timm / Hugging Face name)
    'dinov2_vitb14': (768, 12, 12, 'dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth', 'vit_base_patch14_dinov2.lvd142m'),
}
DINO_PATCH = 14


class _DinoPatchEmbed(nn.Module):
    def __init__(self, dim):
        super(_DinoPatchEmbed, self).__init__()
        self.proj = nn.Conv2d(3, dim, kernel_size=DINO_PATCH, stride=DINO_PATCH)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)              # (N, patches, dim)


class _DinoAttention(nn.Module):
    def __init__(self, dim, heads):
        super(_DinoAttention, self).__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        n, t, c = x.shape
        q, k, v = self.qkv(x).reshape(n, t, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        x = F.scaled_dot_product_attention(q, k, v)                 # flash / memory-efficient attention on the GPU
        return self.proj(x.transpose(1, 2).reshape(n, t, c))


class _DinoMlp(nn.Module):
    def __init__(self, dim):
        super(_DinoMlp, self).__init__()
        self.fc1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(4 * dim, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class _DinoLayerScale(nn.Module):
    def __init__(self, dim):
        super(_DinoLayerScale, self).__init__()
        self.gamma = nn.Parameter(1e-5 * torch.ones(dim))

    def forward(self, x):
        return x * self.gamma


class _DinoBlock(nn.Module):
    def __init__(self, dim, heads, drop_path):
        super(_DinoBlock, self).__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _DinoAttention(dim, heads)
        self.ls1 = _DinoLayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _DinoMlp(dim)
        self.ls2 = _DinoLayerScale(dim)
        self.drop_path = StochasticDepth(drop_path, 'row') if drop_path > 0 else nn.Identity()

    def forward(self, x):
        x = x + self.drop_path(self.ls1(self.attn(self.norm1(x))))
        return x + self.drop_path(self.ls2(self.mlp(self.norm2(x))))


class DINOv2(nn.Module):
    def __init__(self, arch, outputs, img_hw, drop_path=0.0):
        super(DINOv2, self).__init__()
        dim, depth, heads = DINO_SPECS[arch][:3]
        self.grid = (int(img_hw[0]) // DINO_PATCH, int(img_hw[1]) // DINO_PATCH)
        self.patch_embed = _DinoPatchEmbed(dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + self.grid[0] * self.grid[1], dim))
        rates = torch.linspace(0, drop_path, depth).tolist()
        self.blocks = nn.ModuleList([_DinoBlock(dim, heads, r) for r in rates])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.head = nn.Linear(2 * dim, outputs)
        self.grad_ckpt = False          # training option: recompute block activations (less GPU memory)

    def forward(self, x):
        x = self.patch_embed(x)
        x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], 1) + self.pos_embed
        for blk in self.blocks:
            if self.grad_ckpt and self.training:
                x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        x = self.norm(x)
        return self.head(torch.cat([x[:, 0], x[:, 1:].mean(1)], 1))


def load_dinov2_weights(net, arch):
    '''Copies the pre-trained DINOv2 checkpoint into `net` (every tensor except the new head is checked); the
    position embedding of the 37x37 pre-training grid is resized (bicubic) to the grid of the input size.
    Source: --weights_file, else the official release (dl.fbaipublicfiles.com), else the timm copy on the
    Hugging Face hub. Downloads are kept in the torch hub folder.'''
    file = CNX_WEIGHTS_FILE.get(arch)
    if not file:
        folder = os.path.join(torch.hub.get_dir(), 'checkpoints')
        os.makedirs(folder, exist_ok=True)
        official, timm_name = DINO_SPECS[arch][3], DINO_SPECS[arch][4]
        hf = 'https://huggingface.co/timm/{}/resolve/main/'.format(timm_name)
        urls = [('https://dl.fbaipublicfiles.com/' + official, os.path.join(folder, os.path.basename(official))),
                (hf + 'pytorch_model.bin', os.path.join(folder, timm_name + '.bin')),
                (hf + 'model.safetensors', os.path.join(folder, timm_name + '.safetensors'))]
        errors = []
        for url, dst in urls:
            if os.path.exists(dst):
                file = dst
                break
            try:
                print('Downloading the DINOv2 weights of {} from {}'.format(arch, url))
                torch.hub.download_url_to_file(url, dst + '.part', progress=True)
                os.replace(dst + '.part', dst)
                file = dst
                break
            except Exception as e:                                   # try the next source
                errors.append('{}: {}'.format(url, e))
        if not file:
            raise IOError('Could not download the weights of {}:\n  {}\n  Download one of these files by hand and '
                          'pass it with --weights_file.'.format(arch, '\n  '.join(errors)))
    if file.endswith('.safetensors'):
        from safetensors.torch import load_file      # pip install safetensors (only needed for this source)
        sd = load_file(file)
    else:
        try:
            sd = torch.load(file, map_location='cpu', weights_only=True)
        except TypeError:
            sd = torch.load(file, map_location='cpu')
    for key in ('model', 'state_dict', 'teacher'):
        if key in sd and isinstance(sd[key], dict):
            sd = sd[key]
            break
    sd = {(k[7:] if k.startswith('module.') else k): v.float() for k, v in sd.items()}
    sd = {(k[9:] if k.startswith('backbone.') else k): v for k, v in sd.items()}
    sd = {k: v for k, v in sd.items() if k != 'mask_token' and not k.startswith('head.')}
    # chunked layout of some official checkpoints: blocks.<chunk>.<block>.xxx -> blocks.<block>.xxx
    sd = {re.sub(r'^blocks\.\d+\.(\d+)\.', r'blocks.\1.', k): v for k, v in sd.items()}
    pe = sd['pos_embed']
    g = int(round(math.sqrt(pe.shape[1] - 1)))
    grid = pe[:, 1:].reshape(1, g, g, -1).permute(0, 3, 1, 2)
    grid = F.interpolate(grid, size=net.grid, mode='bicubic', align_corners=False)
    sd['pos_embed'] = torch.cat([pe[:, :1], grid.permute(0, 2, 3, 1).reshape(1, net.grid[0] * net.grid[1], -1)], 1)
    own = net.state_dict()
    bad = [k for k, v in sd.items() if k not in own or tuple(own[k].shape) != tuple(v.shape)]
    missing = [k for k in own if k not in sd and not k.startswith('head.')]
    if bad or missing:
        raise RuntimeError('{} does not match {}: unexpected/mis-shaped {} ..., missing {} ...'.format(
            file, arch, bad[:5], missing[:5]))
    net.load_state_dict(sd, strict=False)
    print('Loaded DINOv2 weights for {} from {} ({} tensors; position embedding {}x{} -> {}x{})'.format(
        arch, file, len(sd), g, g, net.grid[0], net.grid[1]))



# ---- EVA-02 (Fang et al. 2023, arXiv:2303.11331, https://github.com/baaivision/EVA) through timm ----
# EVA-02 Base/14: masked-image-modelling pre-training against an EVA-CLIP teacher, then supervised
# fine-tuning on ImageNet-22k and ImageNet-1k at 448x448 (88.7 % ImageNet top-1). The network comes from
# the timm library (https://github.com/huggingface/pytorch-image-models), the reference implementation of
# these weights; timm is installed on demand (pinned version) by both scripts. The input height and width
# must be multiples of 14; the position embedding and rotary embedding are built for the input grid.
TIMM_SPECS = {
    # name: (timm model name, patch size)
    'eva02_base_448': ('eva02_base_patch14_448.mim_in22k_ft_in22k_in1k', 14),
}
TIMM_VERSION = '1.0.31'


def ensure_timm():
    '''Imports timm, installing the pinned version first if it is missing or a different version.'''
    import importlib
    try:
        import timm
        if timm.__version__ == TIMM_VERSION:
            return timm
    except ImportError:
        pass
    print('Installing timm=={} (needed for the EVA-02 models) ...'.format(TIMM_VERSION))
    # this Python first; --break-system-packages for Ubuntu's "externally managed" system Python; sudo last
    for cmd in ('"{exe}" -m pip install -q timm=={v}', '"{exe}" -m pip install -q --break-system-packages timm=={v}',
                'sudo "{exe}" -m pip install -q timm=={v}', 'sudo "{exe}" -m pip install -q --break-system-packages timm=={v}',
                'sudo pip install -q timm=={v}'):
        if os.system(cmd.format(exe=sys.executable, v=TIMM_VERSION)) == 0:
            break
    importlib.invalidate_caches()
    for name in [m for m in sys.modules if m == 'timm' or m.startswith('timm.')]:
        del sys.modules[name]
    import timm
    return timm


def build_timm(arch, outputs, pretrained, img_hw):
    timm = ensure_timm()
    kwargs = dict(pretrained=pretrained, num_classes=outputs, img_size=(int(img_hw[0]), int(img_hw[1])),
                  drop_path_rate=DROP_PATH.get(arch, 0.0))
    if pretrained and CNX_WEIGHTS_FILE.get(arch):
        kwargs['pretrained_cfg_overlay'] = dict(file=CNX_WEIGHTS_FILE[arch])    # --weights_file
    net = timm.create_model(TIMM_SPECS[arch][0], **kwargs)
    if pretrained:
        print('Loaded pretrained weights for {} ({}) through timm {}'.format(arch, TIMM_SPECS[arch][0], timm.__version__))
    return net


def build_backbone(arch, outputs, pretrained, img_hw=None):
    if arch == 'cnn':
        return CNN(outputs)
    if arch == 'vit_b_16':
        return ViT(outputs, img_hw, pretrained)
    if arch in TIMM_SPECS:
        return build_timm(arch, outputs, pretrained, img_hw)
    if arch in DINO_SPECS:
        net = DINOv2(arch, outputs, img_hw, DROP_PATH.get(arch, 0.0))
        if pretrained:
            load_dinov2_weights(net, arch)
        return net
    if arch in CNX_SPECS:
        net = ConvNeXt22k(arch, outputs, DROP_PATH.get(arch, 0.0))
        if pretrained:
            load_convnext22k_weights(net, arch)
        return net
    fn = getattr(models, arch)
    kwargs = {'stochastic_depth_prob': DROP_PATH[arch]} if arch in DROP_PATH else {}
    try:                                     # torchvision >= 0.13
        net = fn(weights='DEFAULT' if pretrained else None, **kwargs)
    except TypeError:                        # older torchvision
        net = fn(pretrained=pretrained, **kwargs)
    # replace the 1000-class ImageNet head with a new 6-output layer
    if arch.startswith('resnet'):
        net.fc = nn.Linear(net.fc.in_features, outputs)
    elif arch == 'densenet121':
        net.classifier = nn.Linear(net.classifier.in_features, outputs)
    elif arch.startswith('swin'):
        net.head = nn.Linear(net.head.in_features, outputs)
    else:                                    # efficientnet / convnext
        net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, outputs)
    return net


class Net(nn.Module):
    '''Backbone + everything the test script needs, stored as buffers inside the state_dict:
    architecture id, input size, cache size, normalisation, ensemble weight and the tuned
    per-class thresholds.  Input: uint8 RGB batch (N, 3, H, W) with values 0..255.'''
    def __init__(self, arch, outputs, img_hw, cache_hw=OLD_CACHE_HW, pretrained=False, bg=0):
        super(Net, self).__init__()
        self.net = build_backbone(arch, outputs, pretrained, img_hw)
        self.register_buffer('bg_removed', torch.tensor(int(bg)))    # 1: trained on background-removed images
        self.register_buffer('arch_id', torch.tensor(ARCHS.index(arch)))
        self.register_buffer('img_hw', torch.tensor([int(img_hw[0]), int(img_hw[1])]))
        self.register_buffer('cache_hw', torch.tensor([int(cache_hw[0]), int(cache_hw[1])]))
        self.register_buffer('mean', 255 * torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer('std', 255 * torch.tensor(STD).view(1, 3, 1, 1))
        self.register_buffer('thresholds', torch.full((outputs,), 0.5))
        self.register_buffer('ens_weight', torch.tensor(1.0))
        self.register_buffer('tta_views', torch.tensor(4))    # flipped views averaged at test time: 1, 2 or 4

    def forward(self, x):
        x = x.float()
        hw = (int(self.img_hw[0]), int(self.img_hw[1]))
        if tuple(x.shape[-2:]) != hw:
            x = F.interpolate(x, size=hw, mode='bilinear', align_corners=False, antialias=True)
        x = (x - self.mean) / self.std
        return self.net(x.contiguous(memory_format=torch.channels_last))


def model_file(number):
    # 0 -> model_Matthew.pt (single model) ; 1,2,3.. -> model_Matthew1.pt ... (ensemble members)
    return 'model_{}{}.pt'.format(NICKNAME, '' if number == 0 else number)


def summary_file(number):
    # one summary per model file: model_Matthew3.pt -> summary_Matthew3.txt
    return 'summary_{}{}.txt'.format(NICKNAME, '' if number == 0 else number)


def list_model_numbers():
    found = []
    for f in os.listdir('.'):
        m = re.match(r'^model_{}(\d*)\.pt$'.format(re.escape(NICKNAME)), f)
        if m:
            found.append(int(m.group(1) or 0))
    return sorted(found)


def load_state(number):
    state = torch.load(model_file(number), map_location='cpu')
    # weights may be stored in half precision (smaller files): compute in float32
    state = {k: (v.float() if v.is_floating_point() else v) for k, v in state.items()}
    state.setdefault('cache_hw', torch.tensor(list(OLD_CACHE_HW)))
    state.setdefault('ens_weight', torch.tensor(1.0))
    state.setdefault('tta_views', torch.tensor(4))          # models saved before this was stored: 4 flips
    state.setdefault('bg_removed', torch.tensor(0))         # models saved before background removal existed
    return state


def load_model(number, outputs):
    state = load_state(number)
    arch = ARCHS[int(state['arch_id'])]
    model = Net(arch, outputs, [int(v) for v in state['img_hw']], [int(v) for v in state['cache_hw']],
                bg=int(state['bg_removed']))
    model.load_state_dict(state)
    return model.to(device).eval()


def cache_hw_of(model):
    '''Image source of a model: (cache height, cache width, background removed 0/1).'''
    return (int(model.cache_hw[0]), int(model.cache_hw[1]), int(model.bg_removed))


def predict_probs(model_list, loader, tta=TTA, desc='Predict', amp=False):
    '''Weighted mean sigmoid probability over all models (and the flipped views if tta).
    The loader yields one image tensor per cache size in loader.dataset.hws.
    amp=False: full float32 precision, so the submitted labels are reproducible on any machine.
    The number of flipped views (4, 2 or 1) is stored in the .pt files by the training script:
    a large ensemble uses fewer views per model so that the test script still finishes quickly.'''
    amp = amp and USE_AMP
    n_views = min(int(m.tta_views) for m in model_list) if tta else 1
    for m in model_list:
        m.eval()
    weights = ensemble_weights(model_list)
    source = [loader.dataset.hws.index(cache_hw_of(m)) for m in model_list]
    out = []
    with torch.no_grad():
        for xs, _ in tqdm(loader, desc=desc):
            if getattr(loader.dataset, 'raw_bg', False):          # test script: cut out the leaf (GPU)
                xs = finish_background(xs, loader.dataset.hws)
            xs = [x.to(device, non_blocking=True) for x in xs]
            p = 0
            for m, w, s in zip(model_list, weights, source):
                if w == 0:
                    continue
                views = [xs[s]]
                if n_views >= 2:
                    views.append(xs[s].flip(-1))
                if n_views >= 4:
                    views += [xs[s].flip(-2), xs[s].flip(-1).flip(-2)]
                pm = 0
                for v in views:
                    with torch.autocast(device_type='cuda' if amp else 'cpu', enabled=amp):
                        logits = m(v)
                    # BUG FIX 2 (sample code thresholded raw logits): sigmoid -> probabilities
                    pm = pm + torch.sigmoid(logits.float())
                p = p + (w / len(views)) * pm
            out.append((p / sum(weights)).cpu().numpy())
    return np.vstack(out)


def ensemble_weights(model_list):
    '''Weight of each model in the ensemble, as stored in the .pt files by the finalize step of the
    training script (weights of one finalized ensemble add up to 1). A model saved by training but not
    finalized yet has weight 0 and is left out, so an interrupted run can never take over the ensemble.
    If no model has a weight (nothing finalized), all models count equally.'''
    weights = [float(m.ens_weight) for m in model_list]
    if sum(weights) <= 0:
        return [1.0] * len(model_list)
    return weights


def ensemble_warnings(numbers, model_list):
    '''Problems with the stored ensemble weights, as printable lines (empty list: all fine).'''
    weights = [float(m.ens_weight) for m in model_list]
    lines = []
    zero = [model_file(n) for n, w in zip(numbers, weights) if w <= 0]
    if zero and len(zero) < len(weights):
        lines.append('{} model(s) have no ensemble weight (trained but not finalized, or weight 0) and are NOT used: {}'.format(
            len(zero), ', '.join(zero)))
    total = sum(w for w in weights if w > 0)
    if total > 0 and abs(total - 1) > 0.01:
        lines.append('the ensemble weights add up to {:.3f} instead of 1, so the model files were not finalized together '
                     '(weights: {}). Models with a large weight dominate the prediction.'.format(
                         total, ', '.join('{} {:.3f}'.format(model_file(n), w) for n, w in zip(numbers, weights))))
    if lines:
        lines.append('Fix: run  python3 train_{}.py --finalize_only  in this folder before submitting.'.format(NICKNAME))
    return lines


def apply_thresholds(probs, thresholds):
    pred = (probs >= thresholds[None, :]).astype(int)
    if FIX_EMPTY:
        # An all-zero row is certainly wrong somewhere. Given "at least one class is present",
        # the top class has probability p_top / (1 - prod(1 - p)); switch it on only when that
        # is above 0.5, i.e. when doing so is expected to remove more wrong labels than it adds.
        best = probs.argmax(1)
        p_top = probs[np.arange(len(probs)), best]
        p_any = 1 - np.prod(1 - probs, axis=1)
        fill = (pred.sum(1) == 0) & (p_top / np.maximum(p_any, 1e-7) > 0.5)
        pred[fill, best[fill]] = 1
    return pred


def metrics_func(metrics, aggregates, y_true, y_pred):
    '''
    multiple functiosn of metrics to call each function
    f1, cohen, accuracy, mattews correlation
    list of metrics: f1_micro, f1_macro, f1_avg, coh, acc, mat
    list of aggregates : avg, sum
    :return:
    '''

    def f1_score_metric(y_true, y_pred, type):
        '''
            type = micro,macro,weighted,samples
        :param y_true:
        :param y_pred:
        :param average:
        :return: res
        '''
        res = f1_score(y_true, y_pred, average=type, zero_division=0)
        return res

    def cohen_kappa_metric(y_true, y_pred):
        res = cohen_kappa_score(y_true, y_pred)
        return res

    def accuracy_metric(y_true, y_pred):
        res = accuracy_score(y_true, y_pred)
        return res

    def matthews_metric(y_true, y_pred):
        res = matthews_corrcoef(y_true, y_pred)
        return res

    def hamming_metric(y_true, y_pred):
        res = hamming_loss(y_true, y_pred)
        return res

    xcont = 1
    xsum = 0
    xavg = 0
    res_dict = {}
    for xm in metrics:
        if xm == 'f1_micro':
            # f1 score average = micro
            xmet = f1_score_metric(y_true, y_pred, 'micro')
        elif xm == 'f1_macro':
            # f1 score average = macro
            xmet = f1_score_metric(y_true, y_pred, 'macro')
        elif xm == 'f1_weighted':
            # f1 score average =
            xmet = f1_score_metric(y_true, y_pred, 'weighted')
        elif xm == 'coh':
             # Cohen kappa
            xmet = cohen_kappa_metric(y_true, y_pred)
        elif xm == 'acc':
            # Accuracy
            xmet =accuracy_metric(y_true, y_pred)
        elif xm == 'mat':
            # Matthews
            xmet =matthews_metric(y_true, y_pred)
        elif xm == 'hlm':
            xmet =hamming_metric(y_true, y_pred)
        else:
            xmet = 0

        res_dict[xm] = xmet

        xsum = xsum + xmet
        xcont = xcont +1

    if 'sum' in aggregates:
        res_dict['sum'] = xsum
    if 'avg' in aggregates and xcont > 0:
        res_dict['avg'] = xsum/xcont
    # Ask for arguments for each metric

    return res_dict
# ================================== END OF SHARED BLOCK ==================================


BYTES_PER_PIXEL = 0.5     # measured size of a quality-97 cache jpg (with margin): used for the disk-space check


def cache_dir(src):
    src = as_source(src)
    return PATH + sep + 'Data_cache_{}x{}{}'.format(src[0], src[1], '_nobg' if src[2] else '') + sep


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ------------------------------ image cache ------------------------------
# Decoding a 4000x2672 jpg costs ~50 ms, almost all of the time per image. Each image is
# therefore shrunk ONCE and saved; the data loader then reads the small copies.

def write_cache_image(dst, img_rgb):
    tmp = dst[:-4] + '.tmp{}.jpg'.format(os.getpid())
    ok = cv2.imwrite(tmp, cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, CACHE_JPEG_QUALITY])  # the one and only jpg encode
    if not ok or not os.path.exists(tmp) or os.path.getsize(tmp) == 0:
        raise IOError('Could not write {} (disk full?)'.format(tmp))
    os.replace(tmp, dst)            # atomic: an interrupted run never leaves half a file


class CacheBuilder(data.Dataset):
    def __init__(self, ids, src):
        self.ids = ids
        self.hw = as_source(src)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        img = load_images(DATA_DIR + self.ids[index], [self.hw], jpeg=False)[0]
        if self.hw[2]:
            # background removal: the image goes back to the main process, which cuts out the leaf on the GPU
            return torch.from_numpy(img).permute(2, 0, 1).contiguous(), index
        write_cache_image(cache_dir(self.hw) + self.ids[index], img)
        return torch.zeros(1, dtype=torch.uint8), index


def build_cache(ids, hw):
    hw = as_source(hw)
    os.makedirs(cache_dir(hw), exist_ok=True)
    missing = [i for i in ids if not os.path.exists(cache_dir(hw) + i)]
    if len(missing) == 0:
        return
    need = len(missing) * hw[0] * hw[1] * BYTES_PER_PIXEL
    free = shutil.disk_usage(cache_dir(hw)).free
    if free < need:
        sys.exit('STOP: the {}x{} image cache needs about {:.1f} GB but only {:.1f} GB is free on this disk.\n'
                 '  Free some space (e.g. delete a Data_cache_* folder that is no longer used) and run again.'.format(
                     hw[0], hw[1], need / 2 ** 30, free / 2 ** 30))
    print('Caching {} resized images in {} (one-off, about {:.1f} GB){}'.format(
        len(missing), cache_dir(hw), need / 2 ** 30, ', background removed on the {}'.format(device) if hw[2] else ''))
    if hw[2]:
        load_u2net()                    # download (once) and load the background-removal network
    loader = data.DataLoader(CacheBuilder(missing, hw), batch_size=16, num_workers=NUM_WORKERS)
    for x, idx in tqdm(loader, desc='Cache'):
        if hw[2]:
            y = remove_background_batch(x.to(device)).permute(0, 2, 3, 1).cpu().numpy()
            for img, i in zip(y, idx.tolist()):
                write_cache_image(cache_dir(hw) + missing[i], np.ascontiguousarray(img))
    if hw[2]:
        _BG.pop('net', None)            # free the GPU memory of the background network before training
        if device != 'cpu':
            torch.cuda.empty_cache()


class TrainAugment:
    '''Training-only augmentation on an RGB uint8 image (H, W, 3), all in OpenCV (fast):
       geometry in ONE warp  - zoom-in crop, rotation, aspect jitter, horizontal / vertical flip,
                               with mirrored borders so no black corners appear;
       colour                - brightness, contrast, saturation and a small hue shift;
       extra (each with its own probability, see the --gray/--blur/--noise/--jpeg_aug options):
         grayscale           - a grey copy of the image (same label): more training variety;
         blur                - Gaussian blur, like an out-of-focus photo;
         noise               - Gaussian sensor noise;
         jpeg                - re-compression at quality 40-90;
       Day 7 (--photo P: each of the three with probability P), lighting seen in misclassified photos:
         colour cast         - white-balance shift (each RGB channel scaled by up to +-12 %);
         gamma               - under / over exposure (gamma 0.7 - 1.4);
         shading             - a brightness ramp across the image (backlight / shadow, down to 55 %).
       When the cached image is larger than the network input (--cache_scale), the crop is reduced instead
       of enlarged, after a Gaussian pre-filter against aliasing: zoomed crops keep real lesion detail.'''
    def __init__(self, out_hw, area=(0.5, 1.0), rotate=30, aspect=0.15,
                 brightness=0.25, contrast=0.25, saturation=0.25, hue=0.02,
                 gray=0.0, blur=0.0, noise=0.0, jpeg=0.0, cast=0.0, gamma=0.0, shade=0.0):
        self.out_hw = out_hw
        self.area, self.rotate, self.aspect = area, rotate, aspect
        self.brightness, self.contrast, self.saturation, self.hue = brightness, contrast, saturation, hue
        self.gray, self.blur, self.noise, self.jpeg = gray, blur, noise, jpeg
        self.cast, self.gamma, self.shade = cast, gamma, shade

    def __call__(self, img):
        H, W = img.shape[:2]
        h, w = self.out_hw
        # ---- geometry: which window of the source lands on the output
        area = random.uniform(*self.area)                       # fraction of the image area kept
        asp = math.exp(random.uniform(-self.aspect, self.aspect))
        sw = min(W, W * math.sqrt(area * asp))                  # window width / height in source pixels
        sh = min(H, H * math.sqrt(area / asp))
        cx = random.uniform(sw / 2, W - sw / 2)                 # window centre (window inside the image)
        cy = random.uniform(sh / 2, H - sh / 2)
        ang = math.radians(random.uniform(-self.rotate, self.rotate))
        fx = -1.0 if random.random() < 0.5 else 1.0             # horizontal flip
        fy = -1.0 if random.random() < 0.5 else 1.0             # vertical flip
        cos, sin = math.cos(ang), math.sin(ang)
        shrink = min(sw / w, sh / h)                            # > 1: the window is reduced to the output
        if shrink > 1.05:                                       # anti-aliasing before the reduction
            img = cv2.GaussianBlur(img, (0, 0), sigmaX=0.5 * math.sqrt(shrink * shrink - 1))
        a, b = cos * fx * sw / w, -sin * fy * sh / h
        c, d = sin * fx * sw / w,  cos * fy * sh / h
        M = np.array([[a, b, cx - 0.5 - a * (w - 1) / 2 - b * (h - 1) / 2],
                      [c, d, cy - 0.5 - c * (w - 1) / 2 - d * (h - 1) / 2]], dtype=np.float64)
        img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_REFLECT_101)
        # ---- colour
        bri = random.uniform(1 - self.brightness, 1 + self.brightness)
        con = random.uniform(1 - self.contrast, 1 + self.contrast)
        mean = float(img.mean()) * bri
        img = cv2.addWeighted(img, bri * con, img, 0, (1 - con) * mean)       # saturates to 0..255
        sat = random.uniform(1 - self.saturation, 1 + self.saturation)
        gray = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
        img = cv2.addWeighted(img, sat, gray, 1 - sat, 0)
        if self.hue > 0:
            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)                         # H is 0..179
            shift = int(round(random.uniform(-self.hue, self.hue) * 180))
            hsv[..., 0] = ((hsv[..., 0].astype(np.int16) + shift) % 180).astype(np.uint8)
            img = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        # ---- lighting (Day 7)
        if random.random() < self.cast:
            gains = np.exp(np.random.uniform(-0.12, 0.12, 3)).astype(np.float32)
            img = np.clip(img.astype(np.float32) * gains, 0, 255).astype(np.uint8)
        if random.random() < self.gamma:
            g = math.exp(random.uniform(math.log(0.7), math.log(1.4)))
            lut = np.clip(255.0 * (np.arange(256) / 255.0) ** g + 0.5, 0, 255).astype(np.uint8)
            img = cv2.LUT(img, lut)
        if random.random() < self.shade:
            t = random.uniform(0, 2 * math.pi)
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            ramp = (xx / max(w - 1, 1) - 0.5) * math.cos(t) + (yy / max(h - 1, 1) - 0.5) * math.sin(t)
            ramp = (ramp - ramp.min()) / max(float(ramp.max() - ramp.min()), 1e-6)       # 0 .. 1 across the image
            low = random.uniform(0.55, 0.85)
            img = np.clip(img.astype(np.float32) * (low + (1 - low) * ramp)[..., None], 0, 255).astype(np.uint8)
        # ---- extra augmentation
        if random.random() < self.blur:
            s = random.uniform(0.5, 1.5) * max(h, w) / 960.0
            img = cv2.GaussianBlur(img, (0, 0), sigmaX=s)
        if random.random() < self.noise:
            n = np.random.normal(0.0, random.uniform(2.0, 8.0), img.shape)
            img = np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)
        if random.random() < self.jpeg:
            q = random.randint(40, 90)
            img = cv2.imdecode(cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_UNCHANGED)
        if random.random() < self.gray:
            img = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
        return img


class Dataset(data.Dataset):
    '''
    From : https://stanford.edu/~shervine/blog/pytorch-how-to-generate-data-parallel
    Holds its own ids / targets (instead of global DataFrames) so that it works in loader workers.
    Returns ([image for each cache size in hws], target).
    '''
    def __init__(self, list_IDs, targets, type_data, hws, train_hw=None, aug=None):
        #Initialization'
        self.type_data = type_data
        self.list_IDs = list(list_IDs)          # image file names
        self.targets = np.asarray(targets, dtype=np.float32)
        self.hws = [as_source(hw) for hw in hws]
        self.aug = None
        if type_data == 'train':
            # Augmentation only for train (leaves have no canonical orientation or scale)
            self.aug = TrainAugment(train_hw, **(aug or {}))

    def __len__(self):
        #Denotes the total number of samples'
        return len(self.list_IDs)

    def __getitem__(self, index):
        #Generates one sample of data'
        y = torch.from_numpy(self.targets[index])

        xs = []
        for hw in self.hws:
            img = cv2.imread(cache_dir(hw) + self.list_IDs[index])
            if img is None:
                raise FileNotFoundError(cache_dir(hw) + self.list_IDs[index])
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            if self.aug is not None:
                img = self.aug(img)

            # BUG FIX 1 (sample code used torch.reshape, which scrambles the picture):
            # cv2 gives (height, width, channel); permute moves the channel axis to the front.
            X = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)

            xs.append(X.contiguous())       # uint8; Net.forward normalises on the GPU

        return xs, y


def read_data(ids, targets, type_data, batch_size, hws, train_hw=None, aug=None):
    # ---------------------- Parameters for the data loader --------------------------------
    is_train = type_data == 'train'
    params = {'batch_size': batch_size,
              'shuffle': is_train,
              'drop_last': is_train,
              'num_workers': NUM_WORKERS,
              'pin_memory': device != 'cpu',
              'persistent_workers': NUM_WORKERS > 0}
    dset = Dataset(ids, targets, type_data, hws, train_hw, aug)
    return data.DataLoader(dset, **params)


def save_checkpoint(model, number):
    '''Saves the weights during training. ens_weight = 0: the model only joins the ensemble when the
    finalize step gives it a weight, so the test script never mixes finalized and unfinalized models.
    Written to a temporary file first, so stopping the run (Ctrl+C) never leaves half a model file.'''
    state = dict(model.state_dict())
    state['ens_weight'] = torch.zeros((), dtype=torch.float32)
    tmp = model_file(number) + '.tmp'
    torch.save(state, tmp)
    os.replace(tmp, model_file(number))


def save_model(model, number):
    # Open the file
    with open(summary_file(number), "w") as f:
        print(model, file=f)


def param_groups(model, cfg):
    '''AdamW groups: no weight decay on biases / normalisation, and layer-wise lr decay
    (earlier stages of a pretrained backbone learn more slowly than the new head).'''
    net = model.net
    layer_of, n_layers = {}, 0
    blocks = []
    if isinstance(getattr(net, 'features', None), nn.Sequential):      # convnext / efficientnet / swin
        blocks = [list(b.parameters()) for b in net.features.children()]
    elif isinstance(net, ConvNeXt22k):                                 # stem, stage 1, down, stage 2, ... stage 4
        for down, stage in zip(net.downsample_layers, net.stages):
            blocks += [list(down.parameters()), list(stage.parameters())]
    elif hasattr(net, 'blocks') and hasattr(net, 'patch_embed'):       # DINOv2 / timm ViTs: patch embedding, then the blocks
        first = list(net.patch_embed.parameters())
        first += [p for p in (getattr(net, 'cls_token', None), getattr(net, 'pos_embed', None)) if isinstance(p, nn.Parameter)]
        blocks = [first] + [list(b.parameters()) for b in net.blocks]
    elif isinstance(net, ViT):                                         # patch embedding, then the 12 encoder blocks
        v = net.vit
        blocks = [list(v.conv_proj.parameters()) + [v.class_token, v.encoder.pos_embedding]]
        blocks += [list(b.parameters()) for b in v.encoder.layers.children()]
    if cfg['llrd'] < 1 and blocks:
        n_layers = len(blocks)
        for i, b in enumerate(blocks):
            for p in b:
                layer_of[id(p)] = i
    no_decay = ('layer_scale', 'pos_embed', 'class_token', 'cls_token', 'relative_position', 'logit_scale', 'cpb_mlp',
                'grn', 'ls1.', 'ls2.')
    groups = {}
    for name, p in model.named_parameters():
        scale = cfg['llrd'] ** (n_layers - 1 - layer_of[id(p)]) if id(p) in layer_of else 1.0
        decay = cfg['wd'] if (p.ndim > 1 and not any(k in name for k in no_decay)) else 0.0
        groups.setdefault((scale, decay), []).append(p)
    return [dict(params=ps, lr=cfg['lr'] * s, weight_decay=d) for (s, d), ps in groups.items()]


def head_layer(net, arch):
    if arch == 'cnn':
        return net.linear
    if arch.startswith('resnet'):
        return net.fc
    if arch == 'densenet121':
        return net.classifier
    if arch == 'vit_b_16':
        return net.vit.heads.head
    if arch.startswith('swin') or arch in CNX_SPECS or arch in DINO_SPECS or arch in TIMM_SPECS:
        return net.head
    return net.classifier[-1]


def model_definition(arch, cfg, pos_weight, prior, steps_per_epoch, n_epoch, pretrained):
    model = Net(arch, OUTPUTS_a, cfg['hw'], cfg['cache'], pretrained=pretrained, bg=cfg['bg'])
    # Start the new output layer at the class frequencies (sigmoid(bias) = share of positives),
    # so the first updates refine features instead of first learning that most labels are 0.
    with torch.no_grad():
        p = torch.tensor(np.clip(prior, 1e-3, 1 - 1e-3), dtype=torch.float32)
        head_layer(model.net, arch).bias.copy_(torch.log(p / (1 - p)))
    model = model.to(device).to(memory_format=torch.channels_last)

    groups = param_groups(model, cfg)
    optimizer = torch.optim.AdamW(groups)
    # Binary Cross-Entropy on the 6 one-hot targets [class1 ... class6].
    # pos_weight is all ones unless --pos_weight_power > 0 (optional class re-weighting)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    # Warm-up then cosine decay, stepped every batch
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=[g['lr'] for g in groups],
                                                    pct_start=0.1 if pretrained else 0.15,
                                                    cycle_momentum=not pretrained,
                                                    total_steps=steps_per_epoch * n_epoch)
    return model, optimizer, criterion, scheduler


def update_ema(ema, model, n_updates, decay=0.999):
    '''Exponential moving average of the weights: the averaged model is what gets saved.'''
    d = min(decay, (1 + n_updates) / (10 + n_updates))
    with torch.no_grad():
        msd = model.state_dict()
        for k, v in ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else:
                v.copy_(msd[k])


def tune_thresholds(y_true, probs, metric='acc', smooth=5, tol=6e-4):
    '''Best threshold per class (each class on its own: the number of wrong labels and macro-F1
    are both sums over classes). The score curve is smoothed over +-smooth grid steps and the
    threshold only leaves 0.5 when that gains more than tol, otherwise it would mostly fit noise.'''
    grid = np.arange(0.05, 0.951, 0.01)
    thresholds = np.full(y_true.shape[1], 0.5, dtype=np.float32)
    scores = np.zeros(y_true.shape[1])
    for c in range(y_true.shape[1]):
        t = y_true[:, c] > 0.5
        if t.sum() == 0:
            continue
        s = np.zeros(len(grid))
        for i, g in enumerate(grid):
            p = probs[:, c] >= g
            if metric == 'f1':
                tp = (p & t).sum()
                s[i] = 2 * tp / max(p.sum() + t.sum(), 1)
            else:                                   # 'acc': fewest wrong labels
                s[i] = (p == t).mean()
        ss = np.convolve(np.pad(s, (smooth, smooth), mode='edge'), np.ones(2 * smooth + 1) / (2 * smooth + 1), mode='valid')
        cand = np.where(ss >= ss.max() - tol - 1e-12)[0]
        best = cand[np.abs(grid[cand] - 0.5).argmin()]      # stay as close to 0.5 as possible
        thresholds[c] = grid[best]
        scores[c] = s[best]
    return thresholds, float(scores.mean())


def bce_np(y, p, eps=1e-7):
    p = np.clip(p, eps, 1 - eps)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def f1_micro_np(y_true, pred):
    '''Micro-averaged F1 (the leaderboard score) of 0/1 predictions.'''
    t, p = y_true > 0.5, pred > 0.5
    return float(2 * (t & p).sum() / max(t.sum() + p.sum(), 1))


def cutmix(x, y, alpha=1.0):
    '''CutMix (Yun et al. 2019): a random box of every image is replaced by the same box of another
    image of the batch; the targets are mixed in proportion to the area each image keeps.
    x: uint8 batch (N, 3, H, W) on the GPU, y: float targets (N, classes).'''
    n, _, h, w = x.shape
    lam = float(np.random.beta(alpha, alpha))
    bh, bw = int(round(h * math.sqrt(1 - lam))), int(round(w * math.sqrt(1 - lam)))
    cy, cx = random.randrange(h), random.randrange(w)
    y0, y1 = max(cy - bh // 2, 0), min(cy + bh // 2, h)
    x0, x1 = max(cx - bw // 2, 0), min(cx + bw // 2, w)
    if n < 2 or y1 <= y0 or x1 <= x0:
        return x, y
    perm = torch.randperm(n, device=x.device)
    x[:, :, y0:y1, x0:x1] = x[perm][:, :, y0:y1, x0:x1]
    lam = 1 - (y1 - y0) * (x1 - x0) / float(h * w)      # share of the original image actually kept
    return x, lam * y + (1 - lam) * y[perm]


def mixup(x, y, alpha=0.4):
    '''MixUp (Zhang et al. 2018, arXiv:1710.09412): each image is blended with another image of the
    batch and the targets are blended in the same proportion. x: uint8 batch (N, 3, H, W).'''
    n = x.shape[0]
    if n < 2:
        return x, y
    lam = float(np.random.beta(alpha, alpha))
    lam = max(lam, 1 - lam)                              # the original image stays the larger part
    perm = torch.randperm(n, device=x.device)
    x = lam * x.float() + (1 - lam) * x[perm].float()    # Net.forward accepts float 0..255 input
    return x, lam * y + (1 - lam) * y[perm]


def train_and_test(number, fold, arch, cfg, n_epoch, tr_idx, va_idx, args):
    '''Train one ensemble member on the training folds, keep the epoch that is best on its
    validation fold, and store that fold's predictions for weight / threshold tuning.
    va_idx=None (--full): train on ALL train rows for n_epoch epochs and keep the final weights
    (no validation fold, so no out-of-fold file).'''
    seed_everything(SEED + number)

    ids, Y = xdf_dset['id'].values, Y_train
    full = va_idx is None
    # Training targets: the labels, or (with --soft_labels) labels blended with the out-of-fold
    # predictions of the earlier models. Validation always uses the original labels.
    src = as_source(tuple(cfg['cache']) + (cfg['bg'],))
    aug = dict(area=(args.min_area, 1.0), gray=args.gray, blur=args.blur, noise=args.noise, jpeg=args.jpeg_aug,
               cast=args.photo, gamma=args.photo, shade=args.photo)
    tr_ids, tr_y, tr_hard = ids[tr_idx], Y_soft[tr_idx], Y[tr_idx]
    if args.use_test:
        # --use_test: the labelled rows of the "test" split are added to every training set (never to a
        # validation fold, so the out-of-fold scores stay honest). Check that the exam rules allow it.
        tr_ids = np.concatenate([tr_ids, xdf_dset_test['id'].values])
        tr_y = np.concatenate([tr_y, Y_test_all])
        tr_hard = np.concatenate([tr_hard, Y_test_all])
    train_ds = read_data(tr_ids, tr_y, 'train', cfg['bs'], [src], cfg['hw'], aug)
    val_ds = None if full else read_data(ids[va_idx], Y[va_idx], 'val', cfg['bs'] * 2, [src])
    if full and os.path.exists('oof_{}{}.npz'.format(NICKNAME, number)):
        os.remove('oof_{}{}.npz'.format(NICKNAME, number))      # a stale file would mislead --finalize_only

    pos = tr_hard.sum(0)
    pos_weight = ((len(tr_hard) - pos) / np.maximum(pos, 1)) ** args.pos_weight_power
    pos_weight = torch.tensor(np.clip(pos_weight, 1, 4), dtype=torch.float32, device=device)
    pretrained = arch != 'cnn' and not args.no_pretrained
    print('Model {} | arch {}{} | fold {} | train {} val {} | {}x{}{} | batch {} | lr {} | pos_weight {} | '
          'soft labels {} | cutmix {} mixup {} (off for the last {} epochs) | crop area {}-1 gray {} blur {} noise {} jpeg {} | '
          'lighting {} | image cache {}x{}'.format(
        number, arch, ' (ImageNet pretrained)' if pretrained else ' (from scratch)', fold, len(tr_ids),
        0 if full else len(va_idx), cfg['hw'][0], cfg['hw'][1], ' background removed' if cfg['bg'] else '', cfg['bs'], cfg['lr'],
        np.round(pos_weight.cpu().numpy(), 2), args.soft_labels, args.cutmix, args.mixup, args.cutmix_off,
        args.min_area, args.gray, args.blur, args.noise, args.jpeg_aug, args.photo, cfg['cache'][0], cfg['cache'][1]))

    model, optimizer, criterion, scheduler = model_definition(arch, cfg, pos_weight, pos / len(tr_hard),
                                                              len(train_ds), n_epoch, pretrained)
    if args.grad_ckpt and arch in TIMM_SPECS:
        model.net.set_grad_checkpointing(True)
    if args.grad_ckpt and isinstance(model.net, (ConvNeXt22k, DINOv2)):
        model.net.grad_ckpt = True          # recompute activations in the backward pass: about half the memory
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    try:
        scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP)

    n_updates, n_skipped = 0, 0
    met_val_best = -1
    for epoch in range(n_epoch):
        t0 = time.time()
        train_loss, steps_train = 0, 0
        model.train()
        use_cutmix = (args.cutmix > 0 or args.mixup > 0) and epoch < n_epoch - args.cutmix_off

        with tqdm(total=len(train_ds), desc="Epoch {}".format(epoch)) as pbar:

            for xs, xtarget in train_ds:

                xdata, xtarget = xs[0].to(device, non_blocking=True), xtarget.to(device, non_blocking=True)
                if use_cutmix:
                    r = random.random()
                    if r < args.cutmix:
                        xdata, xtarget = cutmix(xdata, xtarget)
                    elif r < args.cutmix + args.mixup:
                        xdata, xtarget = mixup(xdata, xtarget)

                optimizer.zero_grad(set_to_none=True)

                with torch.autocast(device_type='cuda' if USE_AMP else 'cpu', enabled=USE_AMP):
                    output = model(xdata)
                loss = criterion(output.float(), xtarget)

                if not torch.isfinite(loss):        # never let one bad batch destroy the weights
                    n_skipped += 1
                    pbar.update(1)
                    continue

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                n_updates += 1
                update_ema(ema, model, n_updates)

                train_loss += loss.item()
                steps_train += 1

                pbar.update(1)
                pbar.set_postfix_str("Train Loss: {:.5f}".format(train_loss / steps_train))

        if full:
            # no validation fold: report the training loss and keep the latest averaged (EMA) weights
            print("Epoch {}: Train loss {:.5f}{} (full training set, no validation) - {:.0f}s".format(
                epoch, train_loss / max(steps_train, 1), ' (cutmix)' if use_cutmix else '', time.time() - t0))
            if epoch == 0 and RUN_INFO['folds_left'] > 0 and not RUN_INFO['printed']:
                RUN_INFO['printed'] = True
                ep_min = (time.time() - t0) / 60
                mem = ' Peak GPU memory {:.1f} GB.'.format(torch.cuda.max_memory_allocated() / 2 ** 30) if device != 'cpu' else ''
                print('TIMING: {:.1f} min per epoch -> about {:.0f} min per model, {:.1f} h for the {} model(s) of this run.{}'.format(
                    ep_min, ep_min * n_epoch, ep_min * n_epoch * RUN_INFO['folds_left'] / 60, RUN_INFO['folds_left'], mem))
            if SAVE_MODEL:
                save_checkpoint(ema, number)
            met_val_best = -train_loss / max(steps_train, 1)
            continue

        ## Validation on the held-out fold, with the averaged (EMA) weights
        val_probs = predict_probs([ema], val_ds, tta=False, desc="Valid {}".format(epoch), amp=True)
        real_labels = Y[va_idx]
        val_loss = bce_np(real_labels, val_probs)
        hlm_05 = float(((val_probs >= 0.5) != (real_labels > 0.5)).mean())
        f1_05 = f1_micro_np(real_labels, val_probs >= 0.5)
        if args.threshold_metric == 'fixed':
            met_val = f1_05                         # micro-F1 at threshold 0.5 = the leaderboard score
        else:
            _, met_val = tune_thresholds(real_labels, val_probs, args.threshold_metric)

        print("Epoch {}: Train loss {:.5f}{} - Val BCE {:.5f} Val wrong labels@0.5 {:.5f} Val f1_micro@0.5 {:.5f} Val score {:.5f} - {:.0f}s".format(
            epoch, train_loss / max(steps_train, 1), ' (cutmix)' if use_cutmix else '', val_loss, hlm_05, f1_05, met_val, time.time() - t0))

        if epoch == 0 and RUN_INFO['folds_left'] > 0 and not RUN_INFO['printed']:
            RUN_INFO['printed'] = True
            ep_min = (time.time() - t0) / 60
            mem = ' Peak GPU memory {:.1f} GB.'.format(torch.cuda.max_memory_allocated() / 2 ** 30) if device != 'cpu' else ''
            print('TIMING: {:.1f} min per epoch -> about {:.0f} min per fold, {:.1f} h for the {} fold(s) of this run, '
                  'plus the final test predictions.{} (Use --epochs / --folds to change.)'.format(
                      ep_min, ep_min * n_epoch, ep_min * n_epoch * RUN_INFO['folds_left'] / 60, RUN_INFO['folds_left'], mem))

        if met_val > met_val_best and SAVE_MODEL:
            save_checkpoint(ema, number)
            np.savez('oof_{}{}.tmp.npz'.format(NICKNAME, number), idx=va_idx, probs=val_probs)
            os.replace('oof_{}{}.tmp.npz'.format(NICKNAME, number), 'oof_{}{}.npz'.format(NICKNAME, number))
            print("The model has been saved!")
            met_val_best = met_val

    if n_skipped:
        print('WARNING: {} batches skipped because the loss was not finite'.format(n_skipped))
    # shut down this fold's data-loader worker processes now (they are persistent), instead of whenever the
    # garbage collector gets to them: otherwise two folds' workers can be alive at the same time
    for loader in (train_ds, val_ds):
        if loader is not None and getattr(loader, '_iterator', None) is not None:
            loader._iterator._shutdown_workers()
    del train_ds, val_ds
    return met_val_best


def blend_weights(prob_list, y, step=0.05):
    '''Weights (summing to 1) for the architecture groups that give the lowest out-of-fold BCE.'''
    n = int(round(1 / step))

    def combos(k, left):
        if k == 1:
            yield [left]
            return
        for i in range(left + 1):
            for rest in combos(k - 1, left - i):
                yield [i] + rest

    best_loss, best_w = None, None
    for c in combos(len(prob_list), n):
        w = np.array(c) / n
        loss = bce_np(y, sum(wi * pi for wi, pi in zip(w, prob_list)))
        if best_loss is None or loss < best_loss - 1e-9:
            best_loss, best_w = loss, w
    return best_w


def finalize(args):
    '''Uses EVERY model_Matthew*.pt in this folder. On the out-of-fold predictions (images a model
    never trained on) it chooses the ensemble weight of each architecture and the per-class
    thresholds, stores them inside each .pt, then predicts the test split with the ensemble, writes
    results_Matthew.xlsx and one summary file per model, and finally runs test_Matthew.py to
    confirm that it reproduces the same results.'''
    numbers = list_model_numbers()
    if len(numbers) == 0:
        print('No model files found.')
        return
    states = {n: load_state(n) for n in numbers}
    # Models are blended in groups: same architecture AND same input size, e.g. convnext_tiny@640x960
    arch_of = {n: '{}@{}x{}{}'.format(ARCHS[int(states[n]['arch_id'])], int(states[n]['img_hw'][0]), int(states[n]['img_hw'][1]),
                                      '-nobg' if int(states[n]['bg_removed']) else '')
               for n in numbers}
    print('\nEnsemble members:', ['{} ({})'.format(model_file(n), arch_of[n]) for n in numbers])

    # ---- out-of-fold predictions, averaged per group
    archs = sorted(set(arch_of.values()))
    psum = {a: np.zeros_like(Y_train) for a in archs}
    pcnt = {a: np.zeros(len(Y_train)) for a in archs}
    no_oof = []
    for n in numbers:
        f = 'oof_{}{}.npz'.format(NICKNAME, n)
        if not os.path.exists(f):
            no_oof.append(n)            # e.g. a --full model (trained on every train row): nothing held out
            continue
        z = np.load(f)
        psum[arch_of[n]][z['idx']] += z['probs']
        pcnt[arch_of[n]][z['idx']] += 1
    if no_oof:
        print('No out-of-fold file for: {} (normal for --full models; they share the weight of their group)'.format(
            ', '.join(model_file(n) for n in no_oof)))

    count = {a: sum(1 for n in numbers if arch_of[n] == a) for a in archs}
    arch_w = {a: count[a] / len(numbers) for a in archs}            # default: every model equal
    thresholds = states[numbers[0]]['thresholds'].numpy().astype(np.float32)   # default: keep stored
    # Groups with out-of-fold predictions are weighted on them. A group without any (only --full models
    # of an architecture/size never cross-validated) gets an equal share 1/(number of groups).
    scored = [a for a in archs if pcnt[a].sum() > 0]
    unscored = [a for a in archs if a not in scored]
    have = np.all([pcnt[a] > 0 for a in scored], axis=0) if scored else np.zeros(len(Y_train), bool)
    if have.sum() > 0:
        y = Y_train[have]
        oof = {a: psum[a][have] / pcnt[a][have, None] for a in scored}
        print('Out-of-fold scores on {} train images:'.format(int(have.sum())))
        for a in scored:
            print('  {:26s} {} model(s): BCE {:.5f}  wrong labels@0.5 {:.5f}  f1_micro@0.5 {:.5f}'.format(
                a, count[a], bce_np(y, oof[a]), float(((oof[a] >= 0.5) != (y > 0.5)).mean()), f1_micro_np(y, oof[a] >= 0.5)))
        w_scored = np.full(len(scored), 1.0 / len(scored))
        if len(scored) > 1 and not args.equal_weights:
            w_scored = blend_weights([oof[a] for a in scored], y)
        share = len(unscored) / len(archs)
        arch_w = {a: float(wi) * (1 - share) for a, wi in zip(scored, w_scored)}
        arch_w.update({a: 1.0 / len(archs) for a in unscored})
        if unscored:
            print('  WARNING: no out-of-fold predictions for {}: equal share {:.2f} each'.format(unscored, 1.0 / len(archs)))
        print('  ensemble weights per group: ' + '  '.join('{} {:.2f}'.format(a, arch_w[a]) for a in archs))
        blend = sum(arch_w[a] * oof[a] for a in scored) / max(sum(arch_w[a] for a in scored), 1e-9)
        if len(scored) > 2:
            # what each group adds: out-of-fold f1_micro of the blend without it (weights re-normalised)
            for a in scored:
                rest = [b for b in scored if b != a and arch_w[b] > 0]
                if rest and arch_w[a] > 0:
                    b_wo = sum(arch_w[b] * oof[b] for b in rest) / sum(arch_w[b] for b in rest)
                    print('    without {:26s}: f1_micro@0.5 {:.5f} (with: {:.5f})'.format(
                        a, f1_micro_np(y, b_wo >= 0.5), f1_micro_np(y, blend >= 0.5)))
        half = np.full(OUTPUTS_a, 0.5, dtype=np.float32)
        tuned, _ = tune_thresholds(y, blend, 'acc' if args.threshold_metric == 'fixed' else args.threshold_metric)
        thresholds = half if args.threshold_metric == 'fixed' else tuned
        mets = ['f1_micro', 'f1_macro', 'hlm', 'acc']
        m05 = metrics_func(mets, [], y, apply_thresholds(blend, half))
        mtu = metrics_func(mets, [], y, apply_thresholds(blend, tuned))
        print('  ENSEMBLE           BCE {:.5f}'.format(bce_np(y, blend)))
        print('    threshold 0.5    : ' + '  '.join('{} {:.5f}'.format(k, v) for k, v in m05.items())
              + ('   <- used' if args.threshold_metric == 'fixed' else ''))
        print('    tuned thresholds : ' + '  '.join('{} {:.5f}'.format(k, v) for k, v in mtu.items())
              + ('   <- used' if args.threshold_metric != 'fixed' else '   (for information)'))
        n_true = y.sum(1)
        p05 = apply_thresholds(blend, thresholds)
        print('    wrong labels by number of classes in the image: ' + '  '.join(
            '{}: {:.4f}'.format(int(k), float((p05[n_true == k] != y[n_true == k]).mean())) for k in np.unique(n_true)))
    else:
        print('Out-of-fold predictions are incomplete: equal weights are kept.')
        if args.threshold_metric == 'fixed':
            thresholds = np.full(OUTPUTS_a, 0.5, dtype=np.float32)
    print('Thresholds per class:', '  '.join('{} {:.2f}'.format(c, t) for c, t in zip(class_names, thresholds)))
    for a in archs:
        if arch_w[a] == 0:
            print('NOTE: {} got weight 0. Its model files are not used and need not be uploaded '
                  '(move them out of this folder and run --finalize_only again).'.format(a))

    # Test-time augmentation: 4 flipped views per model for up to 5 models, 2 for a larger ensemble
    # (10 models x 2 views cost the same as 5 models x 4 views). Stored inside every .pt file.
    n_used = sum(1 for n in numbers if arch_w[arch_of[n]] > 0)
    tta_views = args.tta if args.tta > 0 else (4 if n_used <= 5 else 2)
    print('Test-time augmentation: {} flipped view(s) per model, {} model(s) used'.format(tta_views, n_used))

    # one summary per model file; remove summaries left over from earlier runs
    for f in os.listdir('.'):
        if re.match(r'^summary_{}\d*\.txt$'.format(re.escape(NICKNAME)), f):
            os.remove(f)

    model_list = []
    for n in numbers:
        state = states[n]
        state['thresholds'] = torch.tensor(thresholds)
        state['ens_weight'] = torch.tensor(arch_w[arch_of[n]] / count[arch_of[n]], dtype=torch.float32)
        state['tta_views'] = torch.tensor(int(tta_views))
        if not args.fp32:
            # store the backbone weights in half precision: files are half the size to upload.
            # (running statistics stay float32; everything is converted back when loaded)
            state = {k: (v.half() if (k.startswith('net.') and v.is_floating_point() and 'running_' not in k
                                      and float(v.abs().max()) < 6e4) else v) for k, v in state.items()}
        torch.save(state, model_file(n))
        model = load_model(n, OUTPUTS_a)
        save_model(model, n)
        if arch_w[arch_of[n]] > 0:
            model_list.append(model)
    del states

    test_script = 'test_{}.py'.format(NICKNAME)
    if not os.path.exists(test_script):
        print('WARNING: {} is not in this folder: the results are predicted here instead'.format(test_script))

    if args.check or not os.path.exists(test_script):
        # ---- test split predicted here (through the cache: the very same pixels test_Matthew.py computes)
        torch.backends.cudnn.benchmark = False      # same convolution algorithms as the test script
        hws = sorted(set(cache_hw_of(m) for m in model_list))
        for hw in hws:
            build_cache(list(xdf_data['id']), hw)
        Y_test = np.array([[int(e) for e in s.split(",")] for s in xdf_dset_test['target_class']], dtype=np.float32)
        test_ds = read_data(xdf_dset_test['id'].values, Y_test, 'test', 16, hws)
        probs = predict_probs(model_list, test_ds, desc='Test')
        pred_labels = apply_thresholds(probs, thresholds)

        test_metrics = metrics_func(['f1_micro', 'f1_macro', 'hlm', 'acc'], [], Y_test, pred_labels)
        xstrres = "Test split, {} model(s): BCE {:.5f}".format(len(model_list), bce_np(Y_test, probs))
        for met, dat in test_metrics.items():
            xstrres = xstrres + ' Test ' + met + ' {:.5f}'.format(dat)
        print(xstrres)

        xdf_dset_results = xdf_dset_test.copy()

        ## The following code creates a string to be saved as 1,2,3,3,
        ## This code will be used to validate the model
        xfinal_pred_labels = []
        for i in range(len(pred_labels)):
            joined_string = ",".join(str(int(e)) for e in pred_labels[i])
            xfinal_pred_labels.append(joined_string)

        xdf_dset_results['results'] = xfinal_pred_labels

        xdf_dset_results.to_excel('results_{}.xlsx'.format(NICKNAME), index = False)
        del test_ds
    if args.use_test:
        print('NOTE: --use_test was given, so (some) models trained on the test split: the test scores are '
              'optimistic. Judge the ensemble by its out-of-fold scores.')
    del model_list
    gc.collect()
    if device != 'cpu':
        torch.cuda.empty_cache()

    # ---- results_Matthew.xlsx from the test script, run exactly the way the grader runs it
    if os.path.exists(test_script):
        print('\nRunning {} --split test (as the grader does) to write results_{}.xlsx ...'.format(test_script, NICKNAME))
        ret = subprocess.run([sys.executable, test_script, '--path', PATH, '--split', 'test'])
        ok = ret.returncode == 0
        if ok:
            xdf_check = pd.read_excel('results_{}.xlsx'.format(NICKNAME), dtype=str)
            ok = list(xdf_check['id']) == list(xdf_dset_test['id'].astype(str))
        if not ok:
            print('*** CHECK FAILED: {} crashed or produced different rows. Do not submit. ***'.format(test_script))
        elif not args.check:
            print('DONE: results_{} written by {} itself. (Add --check to also predict here and compare the two.)'.format(
                NICKNAME + '.xlsx', test_script))
        else:
            theirs = np.array([[int(e) for e in r.split(',')] for r in xdf_check['results']])
            n_diff, n_all = int((theirs != pred_labels).sum()), pred_labels.size
            # results_Matthew.xlsx on disk is now the file written by the test script itself,
            # i.e. exactly what the grader obtains when it runs the test script.
            if n_diff == 0:
                print('CHECK PASSED: {} reproduces results_{}.xlsx exactly ({} test rows)'.format(test_script, NICKNAME, len(xdf_check)))
            elif n_diff <= 0.0005 * n_all:
                print('CHECK OK: {} differs from this script in {} of {} labels (rounding-level). results_{}.xlsx '
                      'now holds the test script\'s own output, which is the one to submit.'.format(test_script, n_diff, n_all, NICKNAME))
            else:
                print('*** CHECK FAILED: {} differs from this script in {} of {} labels. Do not submit. ***'.format(test_script, n_diff, n_all))
                print('    (if the Data_cache_* folders were built by an older version of this script, delete them and run again)')

    used = [n for n in numbers if arch_w[arch_of[n]] > 0]
    print('Files to upload: ' + ', '.join([test_script] + [model_file(n) for n in used]
                                         + [summary_file(n) for n in used] + ['results_{}.xlsx'.format(NICKNAME)]))


def process_target(target_type):
    '''
        1- Binary   target = (1,0)
        2- Multiclass  target = (1...n, text1...textn)
        3- Multilabel target = ( list(Text1, Text2, Text3 ) for each observation, separated by commas )
    :return:
    '''

    dict_target = {}
    xerror = 0

    if target_type == 2:
        ## The target comes as a string  x1, x2, x3,x4
        ## the following code creates a list
        target = np.array(xdf_data['target'].apply( lambda x : x.split(",")))
        final_target = mlb.fit_transform(target)
        xfinal = []
        if len(final_target) ==0:
            xerror = 'Could not process Multilabel'
        else:
            class_names = mlb.classes_
            for i in range(len(final_target)):
                joined_string = ",".join( str(e) for e in final_target[i])
                xfinal.append(joined_string)
            xdf_data['target_class'] = xfinal

    if target_type == 1:
        xtarget = list(np.array(xdf_data['target'].unique()))
        le = LabelEncoder()
        le.fit(xtarget)
        final_target = le.transform(np.array(xdf_data['target']))
        class_names=(xtarget)
        xdf_data['target_class'] = final_target

    ## We add the column to the main dataset


    return class_names


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", default='convnext_tiny', type=str, choices=ARCHS)
    parser.add_argument("--nfolds", default=5, type=int)
    parser.add_argument("--folds", default=None, type=str, help="folds to train, e.g. 0,1,2 (default: all)")
    parser.add_argument("--first", default=1, type=int,
                        help="fold k is saved as model_<NICKNAME><first+k>.pt ; 0 = model_<NICKNAME>.pt")
    parser.add_argument("--epochs", default=None, type=int)
    parser.add_argument("--batch_size", default=None, type=int)
    parser.add_argument("--lr", default=None, type=float)
    parser.add_argument("--hw", default=None, type=str,
                        help="network input height,width e.g. 640,960 (default: per architecture); the image cache uses the same size")
    parser.add_argument("--soft_labels", default=0.0, type=float,
                        help="self-distillation: target = (1-a)*label + a*out-of-fold prediction of earlier models (0 = off, try 0.3)")
    parser.add_argument("--teacher", default=None, type=str,
                        help="model numbers whose oof files are the teacher, e.g. 1,2,3,4,5 (default: every oof file not being re-trained now)")
    parser.add_argument("--cutmix", default=0.0, type=float, help="share of training batches that get CutMix (0 = off, try 0.5)")
    parser.add_argument("--mixup", default=0.0, type=float, help="share of training batches that get MixUp (try 0.2; CutMix + MixUp <= 1)")
    parser.add_argument("--cutmix_off", default=2, type=int, help="no CutMix / MixUp in the last N epochs")
    # extra augmentation (per image, each with its own probability)
    parser.add_argument("--gray", default=0.2, type=float, help="probability of a grayscale copy of a training image")
    parser.add_argument("--blur", default=0.15, type=float, help="probability of Gaussian blur")
    parser.add_argument("--noise", default=0.15, type=float, help="probability of Gaussian noise")
    parser.add_argument("--jpeg_aug", default=0.15, type=float, help="probability of jpeg re-compression")
    parser.add_argument("--min_area", default=0.6, type=float, help="smallest share of the image a random crop keeps")
    parser.add_argument("--photo", default=0.0, type=float,
                        help="probability of each lighting augmentation: colour cast, gamma, shading (0 = off, try 0.3)")
    parser.add_argument("--cache_scale", default=1.0, type=float,
                        help="image cache this many times larger than the network input, so zoomed crops keep real "
                             "detail (try 1.5; validation and test images are reduced to the input size on the GPU)")
    parser.add_argument("--bg", action='store_true', help="remove the background (U^2-Net, on the GPU) before training and testing")
    parser.add_argument("--tta", default=0, type=int, choices=[0, 1, 2, 4],
                        help="flipped views per model at test time (0 = automatic: 4 up to 5 models, otherwise 2)")
    parser.add_argument("--pos_weight_power", default=0.0, type=float,
                        help="0 = plain BCE (default, matches the leaderboard); 0.5 = up-weight rare classes")
    # The leaderboard is BCE on the submitted 0/1 labels: every wrong label costs the same, and for a
    # model trained with BCE the best cut is then 0.5. On the out-of-fold predictions of the first
    # submissions, thresholds tuned on one half did not beat 0.5 on the other half, so 'fixed' (0.5)
    # is the default; 'acc' / 'f1' tune them per class.
    parser.add_argument("--threshold_metric", default='fixed', type=str, choices=['fixed', 'acc', 'f1'])
    parser.add_argument("--equal_weights", action='store_true', help="do not tune ensemble weights per architecture")
    parser.add_argument("--fp32", action='store_true', help="keep full-precision model files (twice the size)")
    parser.add_argument("--overwrite", action='store_true', help="allow replacing model files of another architecture")
    parser.add_argument("--no_pretrained", action='store_true', help="random initialisation (offline testing only)")
    parser.add_argument("--allow_cpu", action='store_true', help="train even when no GPU is found (very slow)")
    parser.add_argument("--finalize_only", action='store_true')
    parser.add_argument("--check", action='store_true',
                        help="finalize: also predict the test split here and confirm the test script gives the same labels "
                             "(about doubles the finalize time)")
    # Day 6 options
    parser.add_argument("--full", action='store_true',
                        help="train on ALL train rows (no validation fold) for --epochs epochs; --seeds models are saved "
                             "as model_<NICKNAME><first>.pt, <first+1>, ... (no oof file: run the same --arch/--hw with "
                             "folds first so the group has out-of-fold predictions for its ensemble weight)")
    parser.add_argument("--seeds", default=1, type=int, help="with --full: number of models (different random seeds)")
    parser.add_argument("--use_test", action='store_true',
                        help="ALSO train on the labelled rows of the 'test' split (never used for validation). "
                             "Only if the exam rules allow it: ask the instructor first")
    parser.add_argument("--grad_ckpt", action='store_true',
                        help="ConvNeXt-22k models: gradient checkpointing (about half the GPU memory, ~25%% slower)")
    parser.add_argument("--weights_file", default=None, type=str,
                        help="ConvNeXt-22k models: local copy of the pretrained checkpoint instead of downloading it")
    args = parser.parse_args()
    if args.weights_file:
        CNX_WEIGHTS_FILE[args.arch] = args.weights_file

    print('Device: {}{}'.format(device, ' (' + torch.cuda.get_device_name(0) + ')' if device != 'cpu'
                                else '  ** NO GPU FOUND: this will be very slow **'))
    if device == 'cpu' and not (args.allow_cpu or args.no_pretrained):
        sys.exit('STOP: PyTorch sees no GPU (torch.cuda.is_available() is False), so training would run on the CPU.\n'
                 '  Check `nvidia-smi` and that this Python has a CUDA build of torch: python3 -c "import torch; print(torch.version.cuda)"\n'
                 '  (pass --allow_cpu to run on the CPU anyway)')
    if device != 'cpu':
        torch.backends.cudnn.benchmark = True

    for file in os.listdir(PATH+os.path.sep + "excel"):
        if file[-5:] == '.xlsx':
            FILE_NAME = PATH+ os.path.sep+ "excel" + os.path.sep + file

    # Reading and filtering Excel file
    xdf_data = pd.read_excel(FILE_NAME)

    ## Processing Train dataset
    ## Target_type = 1  Multiclass   Target_type = 2 MultiLabel
    class_names = process_target(target_type = 2)

    xdf_dset = xdf_data[xdf_data["split"] == 'train'].copy()

    xdf_dset_test= xdf_data[xdf_data["split"] == 'test'].copy()

    OUTPUTS_a = len(class_names)
    Y_train = np.array([[int(e) for e in s.split(",")] for s in xdf_dset['target_class']], dtype=np.float32)
    Y_test_all = np.array([[int(e) for e in s.split(",")] for s in xdf_dset_test['target_class']], dtype=np.float32)
    if args.use_test:
        print('*** --use_test: the {} labelled test-split images are ADDED TO TRAINING. Make sure the exam rules allow '
              'this. ***'.format(len(Y_test_all)))

    if not args.finalize_only:
        cfg = dict(CFG[args.arch])
        if args.batch_size:
            cfg['bs'] = args.batch_size
        if args.lr:
            cfg['lr'] = args.lr
        if args.hw:
            cfg['hw'] = tuple(int(v) for v in args.hw.split(','))
            cfg['cache'] = cfg['hw']        # read images pre-shrunk to exactly the size the network sees
        if args.cache_scale != 1.0:
            cfg['cache'] = tuple(2 * int(round(v * args.cache_scale / 2)) for v in cfg['hw'])
        cfg['bg'] = int(args.bg)
        if args.arch in TIMM_SPECS and (cfg['hw'][0] % TIMM_SPECS[args.arch][1] or cfg['hw'][1] % TIMM_SPECS[args.arch][1]):
            sys.exit('STOP: {} needs a height and width that are multiples of {} (e.g. --hw 448,672)'.format(args.arch, TIMM_SPECS[args.arch][1]))
        if args.arch in TIMM_SPECS:
            ensure_timm()                   # install it now, before the long image-cache step
        if args.arch in DINO_SPECS and (cfg['hw'][0] % DINO_PATCH or cfg['hw'][1] % DINO_PATCH):
            sys.exit('STOP: {} needs a height and width that are multiples of {} (e.g. --hw 448,672)'.format(args.arch, DINO_PATCH))
        if args.arch == 'vit_b_16' and (cfg['hw'][0] % VIT_PATCH or cfg['hw'][1] % VIT_PATCH):
            sys.exit('STOP: vit_b_16 needs a height and width that are multiples of {} (e.g. --hw 448,672 or 512,768)'.format(VIT_PATCH))
        if args.cutmix + args.mixup > 1:
            sys.exit('STOP: --cutmix + --mixup must not exceed 1')
        n_epoch = args.epochs or cfg['epochs']

        if args.full:
            # one job per seed, each on every train row: fold label 'full', no validation indices
            folds = ['full{}'.format(s) for s in range(args.seeds)]
            number_of = {f: (args.first + s if args.first > 0 else 0) for s, f in enumerate(folds)}
            if args.first == 0 and args.seeds > 1:
                sys.exit('STOP: --full with --seeds > 1 needs --first N (N >= 1)')
        else:
            folds = range(args.nfolds) if args.folds is None else [int(f) for f in args.folds.split(',')]
            number_of = {fold: (args.first + fold if args.first > 0 else 0) for fold in folds}

        # Never silently replace the models of an earlier submission
        for fold, number in number_of.items():
            if os.path.exists(model_file(number)) and not args.overwrite:
                old_arch = ARCHS[int(torch.load(model_file(number), map_location='cpu')['arch_id'])]
                if old_arch != args.arch:
                    sys.exit('STOP: {0} already exists and is a "{1}" model.\n'
                             '  - to start a new ensemble: move the old model_{2}*.pt and oof_{2}*.npz files to another folder\n'
                             '  - to add to the ensemble: pass --first N with unused numbers\n'
                             '  - to replace it: pass --overwrite'.format(model_file(number), old_arch, NICKNAME))

        # ---- soft labels (self-distillation). Every train image has an out-of-fold prediction from an
        # earlier model that never trained on it. Blending it into the target tells the new model how
        # ambiguous an image is instead of forcing a hard 0/1 on labels that are not consistent.
        Y_soft = Y_train
        if args.soft_labels > 0:
            if args.teacher:
                teacher_numbers = [int(v) for v in args.teacher.split(',')]
            else:
                found = [re.match(r'^oof_{}(\d+)\.npz$'.format(re.escape(NICKNAME)), f) for f in os.listdir('.')]
                teacher_numbers = sorted(int(m.group(1)) for m in found if m and int(m.group(1)) not in number_of.values())
            psum, pcnt, used = np.zeros_like(Y_train), np.zeros(len(Y_train)), []
            for n in teacher_numbers:
                f = 'oof_{}{}.npz'.format(NICKNAME, n)
                if os.path.exists(f):
                    z = np.load(f)
                    if z['idx'].max() >= len(Y_train) or z['probs'].shape[1] != OUTPUTS_a:
                        sys.exit('STOP: {} does not belong to this training set.'.format(f))
                    psum[z['idx']] += z['probs']
                    pcnt[z['idx']] += 1
                    used.append(n)
            have = pcnt > 0
            if have.sum() == 0:
                sys.exit('STOP: --soft_labels needs the out-of-fold predictions of earlier models, but no oof_{0}<N>.npz\n'
                         '  file was found in this folder. Copy oof_{0}1.npz ... oof_{0}5.npz (and model_{0}1.pt ... 5.pt) of the\n'
                         '  previous submission here, or run without --soft_labels.'.format(NICKNAME))
            teacher = psum[have] / pcnt[have, None]
            wrong = float(((teacher >= 0.5) != (Y_train[have] > 0.5)).mean())
            if wrong > 0.10:
                sys.exit('STOP: the teacher predictions disagree with {:.1%} of the labels: the oof files do not match '
                         'this training set (or the teacher is too weak to learn from).'.format(wrong))
            Y_soft = Y_train.copy()
            Y_soft[have] = (1 - args.soft_labels) * Y_train[have] + args.soft_labels * teacher
            print('Soft labels: {:.2f} * label + {:.2f} * teacher. Teacher = oof of models {} | covers {} of {} train images | '
                  'teacher wrong labels@0.5 {:.5f} | {} targets moved by more than 0.1'.format(
                      1 - args.soft_labels, args.soft_labels, used, int(have.sum()), len(Y_train), wrong,
                      int((np.abs(Y_soft - Y_train) > 0.1).sum())))

        build_cache(list(xdf_data['id']), tuple(cfg['cache']) + (cfg['bg'],))

        # K-fold split of the TRAIN rows, stratified on the label combination. The split depends
        # only on SEED and nfolds, so every architecture gets the same folds.
        combo = xdf_dset['target_class'].copy()
        counts = combo.map(combo.value_counts())
        combo[counts < args.nfolds] = 'rare'
        if (combo == 'rare').sum() < args.nfolds:
            combo[combo == 'rare'] = combo.value_counts().idxmax()
        skf = StratifiedKFold(n_splits=args.nfolds, shuffle=True, random_state=SEED)
        splits = list(skf.split(np.zeros(len(combo)), combo.values))

        scores = {}
        RUN_INFO['folds_left'] = len(list(folds))
        try:
            for fold in folds:
                if args.full:
                    tr_idx, va_idx = np.arange(len(Y_train)), None
                else:
                    tr_idx, va_idx = splits[fold]
                number = number_of[fold]
                while True:
                    out_of_memory = False
                    try:
                        scores[model_file(number)] = train_and_test(number, fold, args.arch, cfg, n_epoch, tr_idx, va_idx, args)
                    except RuntimeError as e:
                        if 'out of memory' not in str(e).lower() or cfg['bs'] <= 2:
                            raise
                        out_of_memory = True
                    gc.collect()
                    if device != 'cpu':
                        torch.cuda.empty_cache()
                    if not out_of_memory:
                        break
                    if (args.arch in CNX_SPECS or args.arch in DINO_SPECS or args.arch in TIMM_SPECS) and not args.grad_ckpt:
                        args.grad_ckpt = True       # same batch size, recomputed activations
                        print('\n*** GPU out of memory: restarting this fold with gradient checkpointing (--grad_ckpt) ***')
                        continue
                    cfg['bs'] = cfg['bs'] // 2
                    print('\n*** GPU out of memory: restarting this fold with batch size {} ***'.format(cfg['bs']))
        except KeyboardInterrupt:
            # Stopping a long run (e.g. to submit before a deadline): every model file on disk holds the best
            # epoch of its fold so far, with a matching out-of-fold file. Finalize them so that the ensemble
            # weights are right; the test script must never be run on unfinalized models.
            print('\n\n*** Training stopped (Ctrl+C). The models saved so far are kept and finalized now, so their '
                  'ensemble weights are correct. Press Ctrl+C again to stop completely; then run --finalize_only '
                  'before submitting. ***\n')
            gc.collect()
            if device != 'cpu':
                torch.cuda.empty_cache()
        print('\n{} per model:'.format('Minus final train loss' if args.full else 'Best validation score'),
              {k: round(v, 5) for k, v in scores.items()})

    finalize(args)
