# train_Matthew.py
# Based on the course sample code train_example._pytorch.py (LAST UPDATED 11/10/2021, lsdr).
# Changes relative to the sample (bug fixes, caching, augmentation, class weights, thresholds,
# K-fold ensembling, GPU settings) were developed with AI assistance (Claude, Anthropic).
#
# Run from inside the Code folder (same convention as the sample):
#   python3 train_Matthew.py                                  # submission 1: own CNN, 5 folds
#   python3 train_Matthew.py --arch convnext_tiny             # submission 2: pretrained backbone
#   python3 train_Matthew.py --arch resnet50 --first 6        # add 5 more models to the ensemble
#   python3 train_Matthew.py --finalize_only                  # re-tune thresholds / rewrite results
import random
import re
import sys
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
mlb = MultiLabelBinarizer()

# Per-architecture training recipe.  hw = (height, width) the network sees.
CFG = {
    'cnn':               dict(hw=(320, 480), bs=64, lr=2e-3, wd=2e-2, epochs=40),
    'resnet18':          dict(hw=(384, 576), bs=48, lr=5e-4, wd=1e-2, epochs=15),
    'resnet50':          dict(hw=(384, 576), bs=32, lr=5e-4, wd=1e-2, epochs=15),
    'efficientnet_v2_s': dict(hw=(384, 576), bs=32, lr=5e-4, wd=1e-2, epochs=15),
    'convnext_tiny':     dict(hw=(384, 576), bs=32, lr=1e-4, wd=5e-2, epochs=12),
    'convnext_small':    dict(hw=(384, 576), bs=24, lr=1e-4, wd=5e-2, epochs=12),
    'densenet121':       dict(hw=(384, 576), bs=32, lr=5e-4, wd=1e-2, epochs=15),
}

# ======================= SHARED WITH test_Matthew.py (keep identical) =======================
NICKNAME = "Matthew"

device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
USE_AMP = device != 'cpu'                 # mixed precision on the GPU
NUM_WORKERS = min(8, os.cpu_count() or 1)  # g5.xlarge has 4 vCPUs -> 4 loader processes

# Architectures are stored in the .pt file as an index into this list: only ever APPEND to it.
ARCHS = ['cnn', 'resnet18', 'resnet50', 'efficientnet_v2_s', 'convnext_tiny', 'convnext_small', 'densenet121']

CACHE_HW = (384, 576)   # (height, width) every image is reduced to once; originals are 2672x4000 (3:2)
CACHE_JPEG_QUALITY = 97
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
TTA = True              # test-time augmentation: average the 4 flips
FIX_EMPTY = True        # every image has at least one class: repair all-zero rows when that is the better bet


def load_image(file):
    '''Original jpg -> RGB uint8 array of size CACHE_HW. Used for the cache and by the test script.'''
    img = cv2.imread(file, cv2.IMREAD_REDUCED_COLOR_2)      # decode at half size: about 2x faster
    if img is None or min(img.shape[:2]) < CACHE_HW[0]:
        img = cv2.imread(file, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(file)
    if img.shape[0] > img.shape[1]:                         # portrait -> landscape
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    img = cv2.resize(img, (CACHE_HW[1], CACHE_HW[0]), interpolation=cv2.INTER_AREA)
    # The training cache stores this image as a quality-97 jpg. Do the same encode/decode here so
    # that the test script feeds the models exactly the pixels they were trained and tuned on.
    img = cv2.imdecode(cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, CACHE_JPEG_QUALITY])[1], cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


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


def build_backbone(arch, outputs, pretrained):
    if arch == 'cnn':
        return CNN(outputs)
    fn = getattr(models, arch)
    try:                                     # torchvision >= 0.13
        net = fn(weights='DEFAULT' if pretrained else None)
    except TypeError:                        # older torchvision
        net = fn(pretrained=pretrained)
    if arch.startswith('resnet'):
        net.fc = nn.Linear(net.fc.in_features, outputs)
    elif arch == 'densenet121':
        net.classifier = nn.Linear(net.classifier.in_features, outputs)
    else:                                    # efficientnet / convnext
        net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, outputs)
    return net


class Net(nn.Module):
    '''Backbone + everything the test script needs, stored as buffers inside the state_dict:
    architecture id, input size, normalisation and the tuned per-class thresholds.
    Input: uint8 RGB batch (N, 3, H, W) with values 0..255.'''
    def __init__(self, arch, outputs, img_hw, pretrained=False):
        super(Net, self).__init__()
        self.net = build_backbone(arch, outputs, pretrained)
        self.register_buffer('arch_id', torch.tensor(ARCHS.index(arch)))
        self.register_buffer('img_hw', torch.tensor([int(img_hw[0]), int(img_hw[1])]))
        self.register_buffer('mean', 255 * torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer('std', 255 * torch.tensor(STD).view(1, 3, 1, 1))
        self.register_buffer('thresholds', torch.full((outputs,), 0.5))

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


def load_model(number, outputs):
    state = torch.load(model_file(number), map_location='cpu')
    arch = ARCHS[int(state['arch_id'])]
    model = Net(arch, outputs, [int(v) for v in state['img_hw']], pretrained=False)
    model.load_state_dict(state)
    return model.to(device).eval()


def predict_probs(model_list, loader, tta=TTA, desc='Predict', amp=False):
    '''Mean sigmoid probability over all models (and the 4 flips if tta).
    amp=False: full float32 precision, so the submitted labels are reproducible on any machine.'''
    amp = amp and USE_AMP
    for m in model_list:
        m.eval()
    out = []
    with torch.no_grad():
        for xdata, _ in tqdm(loader, desc=desc):
            xdata = xdata.to(device, non_blocking=True)
            views = [xdata]
            if tta:
                views += [xdata.flip(-1), xdata.flip(-2), xdata.flip(-1).flip(-2)]
            p = 0
            for m in model_list:
                for v in views:
                    with torch.autocast(device_type='cuda' if amp else 'cpu', enabled=amp):
                        logits = m(v)
                    # BUG FIX 2 (sample code thresholded raw logits): sigmoid -> probabilities
                    p = p + torch.sigmoid(logits.float())
            out.append((p / (len(model_list) * len(views))).cpu().numpy())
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

CACHE_DIR = PATH + sep + 'Data_cache_{}x{}'.format(*CACHE_HW) + sep


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ------------------------------ image cache ------------------------------
# Decoding a 4000x2672 jpg costs ~50 ms, almost all of the time per image. Each image is
# therefore shrunk ONCE to CACHE_HW and saved; the data loader then reads the small copies.

class CacheBuilder(data.Dataset):
    def __init__(self, ids):
        self.ids = ids

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        dst = CACHE_DIR + self.ids[index]
        img = cv2.cvtColor(load_image(DATA_DIR + self.ids[index]), cv2.COLOR_RGB2BGR)
        tmp = dst[:-4] + '.tmp{}.jpg'.format(os.getpid())
        cv2.imwrite(tmp, img, [cv2.IMWRITE_JPEG_QUALITY, CACHE_JPEG_QUALITY])   # same codec as load_image: a no-op re-save
        os.replace(tmp, dst)            # atomic: an interrupted run never leaves half a file
        return 0


def build_cache(ids):
    os.makedirs(CACHE_DIR, exist_ok=True)
    missing = [i for i in ids if not os.path.exists(CACHE_DIR + i)]
    if len(missing) == 0:
        return
    print('Caching {} resized images in {} (one-off)'.format(len(missing), CACHE_DIR))
    loader = data.DataLoader(CacheBuilder(missing), batch_size=32, num_workers=NUM_WORKERS)
    for _ in tqdm(loader, desc='Cache'):
        pass


class Dataset(data.Dataset):
    '''
    From : https://stanford.edu/~shervine/blog/pytorch-how-to-generate-data-parallel
    Holds its own ids / targets (instead of global DataFrames) so that it works in loader workers.
    '''
    def __init__(self, list_IDs, targets, type_data, train_hw=None):
        #Initialization'
        self.type_data = type_data
        self.list_IDs = list(list_IDs)          # image file names
        self.targets = np.asarray(targets, dtype=np.float32)
        self.aug = None
        if type_data == 'train':
            # Augmentation only for train. Leaves have no canonical orientation -> both flips.
            self.aug = transforms.Compose([
                transforms.RandomResizedCrop(train_hw, scale=(0.6, 1.0), ratio=(1.2, 1.8), antialias=True),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            ])

    def __len__(self):
        #Denotes the total number of samples'
        return len(self.list_IDs)

    def __getitem__(self, index):
        #Generates one sample of data'
        y = torch.from_numpy(self.targets[index])

        img = cv2.imread(CACHE_DIR + self.list_IDs[index])
        if img is None:
            raise FileNotFoundError(CACHE_DIR + self.list_IDs[index])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # BUG FIX 1 (sample code used torch.reshape, which scrambles the picture):
        # cv2 gives (height, width, channel); permute moves the channel axis to the front.
        X = torch.from_numpy(img).permute(2, 0, 1)

        if self.aug is not None:
            X = self.aug(X)

        return X.contiguous(), y            # uint8; Net.forward normalises on the GPU


def read_data(ids, targets, type_data, batch_size, train_hw=None):
    # ---------------------- Parameters for the data loader --------------------------------
    is_train = type_data == 'train'
    params = {'batch_size': batch_size,
              'shuffle': is_train,
              'drop_last': is_train,
              'num_workers': NUM_WORKERS,
              'pin_memory': device != 'cpu',
              'persistent_workers': NUM_WORKERS > 0}
    dset = Dataset(ids, targets, type_data, train_hw)
    return data.DataLoader(dset, **params)


def save_model(model, number):
    # Open the file
    with open(summary_file(number), "w") as f:
        print(model, file=f)


def model_definition(arch, cfg, pos_weight, steps_per_epoch, n_epoch):
    pretrained = arch != 'cnn'
    model = Net(arch, OUTPUTS_a, cfg['hw'], pretrained=pretrained)
    model = model.to(device).to(memory_format=torch.channels_last)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'])
    # Binary Cross-Entropy on the 6 one-hot targets [class1 ... class6].
    # pos_weight is all ones unless --pos_weight_power > 0 (optional class re-weighting)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    # Warm-up then cosine decay, stepped every batch
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=cfg['lr'], pct_start=0.15,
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


def tune_thresholds(y_true, probs, metric='f1'):
    '''Best threshold per class. Macro-F1 is the mean of per-class F1, so classes are independent.'''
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
        cand = grid[s >= s.max() - 1e-12]
        thresholds[c] = cand[np.abs(cand - 0.5).argmin()]   # ties: stay close to 0.5
        scores[c] = s.max()
    return thresholds, float(scores.mean())


def train_and_test(number, fold, arch, cfg, n_epoch, tr_idx, va_idx, args):
    '''Train one ensemble member on the training folds, keep the epoch that is best on its
    validation fold, and store that fold's predictions for threshold tuning.'''
    seed_everything(SEED + number)

    ids, Y = xdf_dset['id'].values, Y_train
    train_ds = read_data(ids[tr_idx], Y[tr_idx], 'train', cfg['bs'], cfg['hw'])
    val_ds = read_data(ids[va_idx], Y[va_idx], 'val', cfg['bs'] * 2)

    pos = Y[tr_idx].sum(0)
    pos_weight = ((len(tr_idx) - pos) / np.maximum(pos, 1)) ** args.pos_weight_power
    pos_weight = torch.tensor(np.clip(pos_weight, 1, 4), dtype=torch.float32, device=device)
    print('Model {} | arch {} | fold {} | train {} val {} | pos_weight {}'.format(
        number, arch, fold, len(tr_idx), len(va_idx), np.round(pos_weight.cpu().numpy(), 2)))

    model, optimizer, criterion, scheduler = model_definition(arch, cfg, pos_weight, len(train_ds), n_epoch)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    try:
        scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP)

    n_updates = 0
    met_val_best = -1
    for epoch in range(n_epoch):
        t0 = time.time()
        train_loss, steps_train = 0, 0
        model.train()

        with tqdm(total=len(train_ds), desc="Epoch {}".format(epoch)) as pbar:

            for xdata, xtarget in train_ds:

                xdata, xtarget = xdata.to(device, non_blocking=True), xtarget.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)

                with torch.autocast(device_type='cuda' if USE_AMP else 'cpu', enabled=USE_AMP):
                    output = model(xdata)
                loss = criterion(output.float(), xtarget)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                n_updates += 1
                update_ema(ema, model, n_updates)

                train_loss += loss.item()
                steps_train += 1

                pbar.update(1)
                pbar.set_postfix_str("Train Loss: {:.5f}".format(train_loss / steps_train))

        ## Validation on the held-out fold, with the averaged (EMA) weights
        val_probs = predict_probs([ema], val_ds, tta=False, desc="Valid {}".format(epoch), amp=True)
        real_labels = Y[va_idx]
        eps = 1e-7
        val_loss = float(-(real_labels * np.log(val_probs + eps)
                           + (1 - real_labels) * np.log(1 - val_probs + eps)).mean())
        f1_05 = metrics_func(['f1_macro'], [], real_labels, (val_probs >= 0.5).astype(int))['f1_macro']
        _, met_val = tune_thresholds(real_labels, val_probs, args.threshold_metric)

        print("Epoch {}: Train loss {:.5f} - Val BCE {:.5f} Val f1_macro@0.5 {:.5f} Val {} tuned {:.5f} - {:.0f}s".format(
            epoch, train_loss / steps_train, val_loss, f1_05, args.threshold_metric, met_val, time.time() - t0))

        if met_val > met_val_best and SAVE_MODEL:
            torch.save(ema.state_dict(), model_file(number))
            np.savez('oof_{}{}.npz'.format(NICKNAME, number), idx=va_idx, probs=val_probs)
            print("The model has been saved!")
            met_val_best = met_val

    del model, ema, optimizer, train_ds, val_ds
    if device != 'cpu':
        torch.cuda.empty_cache()
    return met_val_best


def finalize(args):
    '''Uses EVERY model_Matthew*.pt in this folder: tunes the per-class thresholds on the
    out-of-fold predictions, stores them inside each .pt, then predicts the test split with
    the ensemble, writes results_Matthew.xlsx and one summary file per model, and finally runs
    test_Matthew.py to confirm that it reproduces the same results.'''
    numbers = list_model_numbers()
    if len(numbers) == 0:
        print('No model files found.')
        return
    print('\nEnsemble members:', [model_file(n) for n in numbers])

    # ---- thresholds from out-of-fold predictions (images each model never trained on)
    psum = np.zeros_like(Y_train)
    pcnt = np.zeros(len(Y_train))
    for n in numbers:
        f = 'oof_{}{}.npz'.format(NICKNAME, n)
        if not os.path.exists(f):
            print('WARNING: {} missing, {} is not used for threshold tuning'.format(f, model_file(n)))
            continue
        z = np.load(f)
        psum[z['idx']] += z['probs']
        pcnt[z['idx']] += 1
    have = pcnt > 0
    # no out-of-fold files at all: keep the thresholds already stored in the first model
    thresholds = torch.load(model_file(numbers[0]), map_location='cpu')['thresholds'].numpy().astype(np.float32)
    if have.sum() > 0:
        oof, y = psum[have] / pcnt[have, None], Y_train[have]
        thresholds, _ = tune_thresholds(y, oof, args.threshold_metric)
        mets = ['f1_macro', 'hlm', 'acc']
        m05 = metrics_func(mets, [], y, apply_thresholds(oof, np.full(OUTPUTS_a, 0.5, dtype=np.float32)))
        mtu = metrics_func(mets, [], y, apply_thresholds(oof, thresholds))
        print('Out-of-fold ({} train images):'.format(int(have.sum())))
        print('  threshold 0.5    : ' + '  '.join('{} {:.5f}'.format(k, v) for k, v in m05.items()))
        print('  tuned thresholds : ' + '  '.join('{} {:.5f}'.format(k, v) for k, v in mtu.items()))
    print('Thresholds per class:', '  '.join('{} {:.2f}'.format(c, t) for c, t in zip(class_names, thresholds)))

    # one summary per model file; remove summaries left over from earlier runs
    for f in os.listdir('.'):
        if re.match(r'^summary_{}\d*\.txt$'.format(re.escape(NICKNAME)), f):
            os.remove(f)

    model_list = []
    for i, n in enumerate(numbers):
        state = torch.load(model_file(n), map_location='cpu')
        state['thresholds'] = torch.tensor(thresholds)
        torch.save(state, model_file(n))
        model = load_model(n, OUTPUTS_a)
        save_model(model, n)
        model_list.append(model)

    # ---- test split
    Y_test = np.array([[int(e) for e in s.split(",")] for s in xdf_dset_test['target_class']], dtype=np.float32)
    test_ds = read_data(xdf_dset_test['id'].values, Y_test, 'test', 32)
    probs = predict_probs(model_list, test_ds, desc='Test')
    pred_labels = apply_thresholds(probs, thresholds)

    test_metrics = metrics_func(['f1_macro', 'hlm', 'acc'], [], Y_test, pred_labels)
    xstrres = "Test split, {} model(s):".format(len(model_list))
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
    del model_list, test_ds
    if device != 'cpu':
        torch.cuda.empty_cache()

    # ---- Check: the test script, run the way the grader runs it, must reproduce this file exactly
    test_script = 'test_{}.py'.format(NICKNAME)
    if os.path.exists(test_script):
        ret = subprocess.run([sys.executable, test_script, '--path', PATH, '--split', 'test'])
        xdf_check = pd.read_excel('results_{}.xlsx'.format(NICKNAME), dtype=str)
        same = ret.returncode == 0 and list(xdf_check['id']) == list(xdf_dset_results['id']) \
            and list(xdf_check['results']) == xfinal_pred_labels
        if same:
            print('CHECK PASSED: {} reproduces results_{}.xlsx ({} test rows)'.format(test_script, NICKNAME, len(xdf_check)))
        else:
            print('*** CHECK FAILED: {} does not reproduce the results of this script. Do not submit. ***'.format(test_script))
    else:
        print('WARNING: {} is not in this folder, so the results could not be double-checked'.format(test_script))

    print('Files to upload: ' + ', '.join([test_script] + [model_file(n) for n in numbers]
                                         + [summary_file(n) for n in numbers] + ['results_{}.xlsx'.format(NICKNAME)]))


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
    parser.add_argument("--arch", default='cnn', type=str, choices=ARCHS)
    parser.add_argument("--nfolds", default=5, type=int)
    parser.add_argument("--folds", default=None, type=str, help="folds to train, e.g. 0,1,2 (default: all)")
    parser.add_argument("--first", default=1, type=int,
                        help="fold k is saved as model_<NICKNAME><first+k>.pt ; 0 = model_<NICKNAME>.pt")
    parser.add_argument("--epochs", default=None, type=int)
    parser.add_argument("--batch_size", default=None, type=int)
    parser.add_argument("--lr", default=None, type=float)
    parser.add_argument("--pos_weight_power", default=0.0, type=float,
                        help="0 = plain BCE (default, matches the leaderboard); 0.5 = up-weight rare classes")
    # The leaderboard is BCE on the submitted 0/1 labels: every wrong label costs the same, so the
    # thresholds are tuned for the fewest wrong labels ('acc'), not for F1.
    parser.add_argument("--threshold_metric", default='acc', type=str, choices=['acc', 'f1'])
    parser.add_argument("--finalize_only", action='store_true')
    args = parser.parse_args()

    print('Device: {}{}'.format(device, ' (' + torch.cuda.get_device_name(0) + ')' if device != 'cpu'
                                else '  ** NO GPU FOUND: this will be very slow **'))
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

    build_cache(list(xdf_data['id']))

    if not args.finalize_only:
        cfg = dict(CFG[args.arch])
        if args.batch_size:
            cfg['bs'] = args.batch_size
        if args.lr:
            cfg['lr'] = args.lr
        n_epoch = args.epochs or cfg['epochs']

        # K-fold split of the TRAIN rows, stratified on the label combination. The split depends
        # only on SEED and nfolds, so every architecture gets the same folds.
        combo = xdf_dset['target_class'].copy()
        counts = combo.map(combo.value_counts())
        combo[counts < args.nfolds] = 'rare'
        if (combo == 'rare').sum() < args.nfolds:
            combo[combo == 'rare'] = combo.value_counts().idxmax()
        skf = StratifiedKFold(n_splits=args.nfolds, shuffle=True, random_state=SEED)
        splits = list(skf.split(np.zeros(len(combo)), combo.values))

        folds = range(args.nfolds) if args.folds is None else [int(f) for f in args.folds.split(',')]
        scores = {}
        for fold in folds:
            tr_idx, va_idx = splits[fold]
            number = args.first + fold if args.first > 0 else 0
            scores[model_file(number)] = train_and_test(number, fold, args.arch, cfg, n_epoch, tr_idx, va_idx, args)
        print('\nBest validation score per model:', {k: round(v, 5) for k, v in scores.items()})

    finalize(args)
