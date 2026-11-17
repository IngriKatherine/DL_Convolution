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
# are downloaded. Models trained with background removal (bg_removed=1 in the .pt) need rembg
# (installed above) and its U^2-Net weights, which rembg downloads once on first use. Any number of models (and of input sizes) is accepted: each original image is
# decoded once and shrunk to every size the models need.
import random
import re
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
try:
    import rembg        # background removal, used by the models trained with --bg
except ImportError:
    os.system("sudo pip install rembg onnxruntime")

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
         'convnext_base', 'efficientnet_v2_m', 'vit_b_16', 'swin_v2_s', 'swin_v2_b']
DROP_PATH = {'convnext_tiny': 0.1, 'convnext_small': 0.2, 'convnext_base': 0.3}   # stochastic depth
# (Swin-V2 keeps torchvision's own stochastic depth: 0.3 for swin_v2_s, 0.5 for swin_v2_b)
VIT_PATCH = 16          # vit_b_16: input height and width must be multiples of 16

# Background removal (rembg, U^2-Net; https://github.com/danielgatis/rembg). Models trained with
# --bg store bg_removed=1 in their .pt file; their images get the background blacked out, both when
# the training cache is built and in the test script. Older models (bg_removed=0) are unaffected.
BG_MODEL = 'u2net'
BG_MIN_AREA = 0.05      # if less than 5% of the picture is kept, the mask failed: keep the whole image
BG_MARGIN = 0.02        # grow the mask by 2% of the image size so lesions on the leaf edge are never cut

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


def _bg_session():
    '''rembg session of THIS process (loader workers each make their own: a session must not be
    shared across a fork). Installs rembg if needed; the U^2-Net weights are downloaded on first use.'''
    if _BG.get('pid') == os.getpid():
        return _BG['session']
    try:
        import rembg
    except ImportError:
        import subprocess, importlib, sys as _sys
        subprocess.run([_sys.executable, '-m', 'pip', 'install', 'rembg', 'onnxruntime'])
        importlib.invalidate_caches()
        import rembg
    import onnxruntime as ort
    in_worker = data.get_worker_info() is not None
    opts = ort.SessionOptions()
    # each loader process gets 1 thread (they run in parallel); the main process uses every core
    opts.intra_op_num_threads = 1 if in_worker else (os.cpu_count() or 1)
    opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = False          # about 200 MB less memory per process
    try:
        session = rembg.new_session(BG_MODEL, sess_opts=opts, providers=['CPUExecutionProvider'])
    except TypeError:                                            # older rembg
        session = rembg.new_session(BG_MODEL, providers=['CPUExecutionProvider'])
    _BG.update(pid=os.getpid(), session=session, remove=rembg.remove)
    return session


def prepare_background_removal():
    '''Main process, before the loader workers start: install rembg and download the weights once
    (so parallel workers never download the same file at the same time), then free the memory.'''
    _bg_session()
    _BG.clear()


def remove_background(img_bgr):
    '''Blacks out everything except the leaf. CPU only, so the result is the same on every machine.'''
    session = _bg_session()
    h, w = img_bgr.shape[:2]
    mask = np.asarray(_BG['remove'](cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), session=session, only_mask=True))
    if mask.ndim == 3:
        mask = mask[..., -1]
    if mask.shape[:2] != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
    if (mask > 127).mean() < BG_MIN_AREA:
        return img_bgr
    k = max(3, int(round(BG_MARGIN * max(h, w)))) | 1            # odd kernel size
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    mask = cv2.GaussianBlur(mask, (k, k), 0)                     # soft edge instead of a hard cut
    alpha = mask.astype(np.float32)[..., None] / 255.0
    return np.clip(img_bgr.astype(np.float32) * alpha + 0.5, 0, 255).astype(np.uint8)


def load_images(file, hws, jpeg=True):
    '''Original jpg -> one RGB uint8 array per requested source (height, width[, background removed]).
    Used to build the training cache and by the test script, so both see identical pixels.'''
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
            img = remove_background(img)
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


def build_backbone(arch, outputs, pretrained, img_hw=None):
    if arch == 'cnn':
        return CNN(outputs)
    if arch == 'vit_b_16':
        return ViT(outputs, img_hw, pretrained)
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
    weights = [float(m.ens_weight) for m in model_list]
    if sum(weights) <= 0:
        weights = [1.0] * len(model_list)
    source = [loader.dataset.hws.index(cache_hw_of(m)) for m in model_list]
    out = []
    with torch.no_grad():
        for xs, _ in tqdm(loader, desc=desc):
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
        device, [model_file(n) for n in list_model_numbers()], len(model_list),
        ['{}x{}{}'.format(hw[0], hw[1], ' background removed' if hw[2] else '') for hw in hws],
        min(int(m.tta_views) for m in model_list) if TTA else 1))
    if any(hw[2] for hw in hws):
        prepare_background_removal()        # install / download once here, before the loader workers start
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
