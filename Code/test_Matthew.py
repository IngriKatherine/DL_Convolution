# test_Matthew.py
# Based on the course sample code test_to_do_pytorch.py (LAST UPDATED 11/10/2021, lsdr).
# Completed with AI assistance (Claude, Anthropic).
#
#   python3 test_Matthew.py --path /home/ubuntu/Exam2 --split test
#
# Loads every model_Matthew.pt / model_Matthew1.pt, model_Matthew2.pt ... found in the local
# directory, averages their predictions (ensemble) and writes results_Matthew.xlsx and one
# summary file per model (summary_Matthew1.txt ...). Architecture, input size and thresholds are read from the .pt files.
import random
import re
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


## ------------------ Data Loadaer definition

class Dataset(data.Dataset):
    '''
    From : https://stanford.edu/~shervine/blog/pytorch-how-to-generate-data-parallel
    '''
    def __init__(self, list_IDs, targets, type_data):
        #Initialization'
        self.type_data = type_data
        self.list_IDs = list(list_IDs)          # image file names
        self.targets = np.asarray(targets, dtype=np.float32)

    def __len__(self):
        #Denotes the total number of samples'
        return len(self.list_IDs)

    def __getitem__(self, index):
        #Generates one sample of data'
        y = torch.from_numpy(self.targets[index])

        # Same reduction as the training cache: original jpg -> RGB uint8 of size CACHE_HW
        img = load_image(DATA_DIR + self.list_IDs[index])

        # BUG FIX 1 (sample code used torch.reshape, which scrambles the picture):
        # cv2 gives (height, width, channel); permute moves the channel axis to the front.
        X = torch.from_numpy(img).permute(2, 0, 1)

        return X.contiguous(), y            # uint8; Net.forward normalises on the GPU


def read_data(target_type, num_workers=NUM_WORKERS):
    ## Only the test set
    ## xdf_dset_test ( data set )

    # ---------------------- Parameters for the data loader --------------------------------

    targets = [[int(e) for e in s.split(",")] for s in xdf_dset_test['target_class']]

    params = {'batch_size': BATCH_SIZE,
              'shuffle': False,
              'num_workers': num_workers,
              'pin_memory': device != 'cpu'}

    test_set = Dataset(xdf_dset_test['id'].values, targets, 'test')
    test_generator = data.DataLoader(test_set, **params)

    return test_generator


def model_definition(pretrained=False):
    # Load every ensemble member found in the local directory
    # (pretrained weights are never downloaded here: everything comes from the .pt files)

    numbers = list_model_numbers()
    if len(numbers) == 0:
        raise FileNotFoundError('No model_{}*.pt file in {}'.format(NICKNAME, os.getcwd()))

    model_list = []
    for i, n in enumerate(numbers):
        model = load_model(n, OUTPUTS_a)

        with open(summary_file(n), "w") as f:
            print(model, file=f)

        model_list.append(model)

    criterion = nn.BCELoss()        # applied to the averaged probabilities

    return model_list, criterion

def test_model(test_ds, list_of_metrics, list_of_agg , pretrained = False):
    # Create the test instructions to
    # Load the model
    # Create the loop to validate the data
    # You can use a dataloader

    model_list, criterion  = model_definition(pretrained)
    print('Device: {} | models: {}'.format(device, [model_file(n) for n in list_model_numbers()]))

    #  Create the evalution
    try:
        probs = predict_probs(model_list, test_ds, desc='Testing')
    except Exception as e:
        if test_ds.num_workers == 0:
            raise
        # e.g. not enough shared memory for loader processes: read the images in the main process
        print('Data loader failed ({}), retrying without worker processes'.format(type(e).__name__))
        probs = predict_probs(model_list, read_data(target_type = 2, num_workers = 0), desc='Testing')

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
        print(xstrres)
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

    ## read_data creates the dataloaders, take target_type = 2

    test_ds = read_data(target_type = 2)

    OUTPUTS_a = len(class_names)

    list_of_metrics = ['f1_macro', 'hlm', 'acc']
    list_of_agg = []

    test_model(test_ds, list_of_metrics, list_of_agg, pretrained=False)
