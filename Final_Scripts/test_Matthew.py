# test_Matthew.py
# Based on the course sample code test_to_do_pytorch.py (LAST UPDATED 11/10/2021, lsdr).
# Completed with AI assistance (Claude, Anthropic).
#
#   python3 test_Matthew.py --path /home/ubuntu/Exam2 --split test
#
# Loads every model_Matthew.pt / model_Matthew1.pt, model_Matthew2.pt ... found in the local
# directory, averages their predictions (ensemble) and writes results_Matthew.xlsx and one
# summary file per model (summary_Matthew1.txt ...). Architecture, input size, ensemble weight
# thresholds and the number of test-time flips are read from the .pt files; no pretrained weights
# are downloaded. Models trained with background removal (bg_removed=1 in the .pt) cut out the
# leaf with U^2-Net on the GPU (PyTorch only, no extra package); its published weights (176 MB,
# from the rembg project's GitHub release, checked by sha256) are downloaded once on first use
# (or read from a u2net.onnx file placed next to this script). Any number of models (and of input
# sizes) is accepted: each original image is decoded once and shrunk to every size the models need.
import random
import math
import re
import sys
import time
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import MultiLabelBinarizer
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
import argparse

try:
    import openpyxl     # pandas needs it to read / write .xlsx
except ImportError:
    os.system("sudo pip install openpyxl")

## folder "Data" images
## folder "excel" excel file , whatever is there is the file
## get the classes from the excel file


parser = argparse.ArgumentParser()
parser.add_argument("--path", default=None, type=str, required=True)  # Path of file
parser.add_argument("--split", default=False, type=str, required=True)  # validate, test, train

args = parser.parse_args()

PATH = args.path
DATA_DIR = args.path + os.path.sep + 'Data' + os.path.sep
SPLIT = args.split


BATCH_SIZE = 16

mlb = MultiLabelBinarizer()

# ======================= SHARED WITH train_Matthew.py (keep identical) =======================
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


## ------------------ Data Loadaer definition

class Dataset(data.Dataset):
    '''
    From : https://stanford.edu/~shervine/blog/pytorch-how-to-generate-data-parallel
    Returns ([image for each cache size in hws], target).
    '''
    def __init__(self, list_IDs, targets, type_data, hws):
        #Initialization'
        self.type_data = type_data
        self.list_IDs = list(list_IDs)          # image file names
        self.targets = np.asarray(targets, dtype=np.float32)
        self.hws = [as_source(hw) for hw in hws]
        self.raw_bg = True      # background-removed sources arrive plain: predict_probs cuts out the leaf on the GPU

    def __len__(self):
        #Denotes the total number of samples'
        return len(self.list_IDs)

    def __getitem__(self, index):
        #Generates one sample of data'
        y = torch.from_numpy(self.targets[index])

        # Same reduction as the training cache: original jpg -> RGB uint8, one per size needed
        imgs = load_images(DATA_DIR + self.list_IDs[index], self.hws)

        # BUG FIX 1 (sample code used torch.reshape, which scrambles the picture):
        # cv2 gives (height, width, channel); permute moves the channel axis to the front.
        xs = [torch.from_numpy(img).permute(2, 0, 1).contiguous() for img in imgs]

        return xs, y                        # uint8; Net.forward normalises on the GPU


def read_data(target_type, hws, num_workers=NUM_WORKERS, batch_size=BATCH_SIZE):
    ## Only the test set
    ## xdf_dset_test ( data set )

    # ---------------------- Parameters for the data loader --------------------------------

    targets = [[int(e) for e in s.split(",")] for s in xdf_dset_test['target_class']]

    params = {'batch_size': batch_size,
              'shuffle': False,
              'num_workers': num_workers,
              'pin_memory': device != 'cpu'}

    test_set = Dataset(xdf_dset_test['id'].values, targets, 'test', hws)
    test_generator = data.DataLoader(test_set, **params)

    return test_generator


def model_definition(pretrained=False):
    # Load every ensemble member found in the local directory
    # (pretrained weights are never downloaded here: everything comes from the .pt files)

    numbers = list_model_numbers()
    if len(numbers) == 0:
        raise FileNotFoundError('No model_{}*.pt file in {}'.format(NICKNAME, os.getcwd()))

    model_list = []
    for n in numbers:
        model = load_model(n, OUTPUTS_a)

        with open(summary_file(n), "w") as f:
            print(model, file=f)

        model_list.append(model)

    # members whose tuned ensemble weight is 0 do not take part in the prediction
    for line in ensemble_warnings(numbers, model_list):
        print('WARNING: ' + line)
    used = [m for m in model_list if float(m.ens_weight) > 0]
    model_list = used if len(used) > 0 else model_list

    criterion = nn.BCELoss()        # applied to the averaged probabilities

    return model_list, criterion

def test_model(list_of_metrics, list_of_agg , pretrained = False):
    # Create the test instructions to
    # Load the model
    # Create the loop to validate the data
    # You can use a dataloader

    t0 = time.time()
    model_list, criterion  = model_definition(pretrained)
    ## read_data creates the dataloader: one image tensor per cache size the models were trained on
    hws = sorted(set(cache_hw_of(m) for m in model_list))
    print('Device: {} | models: {} ({} used) | input sizes: {} | flipped views per model: {}'.format(
        device + (' (' + torch.cuda.get_device_name(0) + ')' if device != 'cpu' else ' (no GPU found: running on the CPU)'), [model_file(n) for n in list_model_numbers()], len(model_list),
        ['{}x{}{}'.format(hw[0], hw[1], ' background removed' if hw[2] else '') for hw in hws],
        min(int(m.tta_views) for m in model_list) if TTA else 1))
    if any(hw[2] for hw in hws):
        load_u2net()                        # background-removal network: download once, load on the GPU
    test_ds = read_data(target_type = 2, hws = hws)

    #  Create the evalution
    try:
        probs = predict_probs(model_list, test_ds, desc='Testing')
    except Exception as e:
        if test_ds.num_workers == 0 and test_ds.batch_size <= 4:
            raise
        # e.g. not enough shared memory for loader processes, or not enough GPU memory for a large
        # ensemble: read the images in the main process, in small batches
        print('Prediction failed ({}), retrying without worker processes and with batch size 4'.format(type(e).__name__))
        del test_ds
        if device != 'cpu':
            torch.cuda.empty_cache()
        test_ds = read_data(target_type = 2, hws = hws, num_workers = 0, batch_size = 4)
        probs = predict_probs(model_list, test_ds, desc='Testing')

    # Per-class thresholds tuned during training and stored inside the .pt files
    thresholds = np.mean([m.thresholds.cpu().numpy() for m in model_list], axis=0)
    pred_labels = apply_thresholds(probs, thresholds)

    #  Save the results in the Excel file
    # Remember to wirte a string con the result (NO A COLUMN FOR each )
    xfinal_pred_labels = []
    for i in range(len(pred_labels)):
        joined_string = ",".join(str(int(e)) for e in pred_labels[i])
        xfinal_pred_labels.append(joined_string)

    xdf_dset_test['results'] = xfinal_pred_labels
    xdf_dset_test.to_excel('results_{}.xlsx'.format(NICKNAME), index=False)

    #  Run the statistics (after saving, so a metric problem can never lose the results)
    try:
        real_labels = test_ds.dataset.targets
        test_loss = criterion(torch.tensor(probs, dtype=torch.float32).clamp(1e-7, 1 - 1e-7),
                              torch.tensor(real_labels)).item()
        test_metrics = metrics_func(list_of_metrics, list_of_agg, real_labels, pred_labels)
        xstrres = "Split {}: BCE {:.5f}".format(SPLIT, test_loss)
        for met, dat in test_metrics.items():
            xstrres = xstrres + ' Test '+met+ ' {:.5f}'.format(dat)
        print(xstrres + ' ({} rows, {:.0f}s)'.format(len(pred_labels), time.time() - t0))
    except Exception as e:
        print('Metrics not available:', e)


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

    for file in os.listdir(PATH+os.path.sep + "excel"):
        if file[-5:] == '.xlsx':
            FILE_NAME = PATH+ os.path.sep+ "excel" + os.path.sep + file

    # Reading and filtering Excel file
    xdf_data = pd.read_excel(FILE_NAME)

    ## Processing Train dataset
    ## Target_type = 1  Multiclass   Target_type = 2 MultiLabel
    class_names = process_target(target_type = 2)

    ## Balancing classes , all groups have the same number of observations
    xdf_dset_test= xdf_data[xdf_data["split"] == SPLIT].copy()

    OUTPUTS_a = len(class_names)

    list_of_metrics = ['f1_micro', 'f1_macro', 'hlm', 'acc']
    list_of_agg = []

    test_model(list_of_metrics, list_of_agg, pretrained=False)
