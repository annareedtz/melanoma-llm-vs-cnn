"""
CNN baselines (ResNet50, EfficientNet-B0) on HAM10000, melanoma vs nevus. Runs on your own computer.

Increment 0: lesion-level split (test 100+100 and validation 20+20 histopathology-confirmed lesions, one image each)
Increment 1: training with class weighting and early stopping on AUC, threshold chosen on validation (Youden)

The test set is only split and saved here, never evaluated.

Usage (in Terminal, from the folder with this file):
    python3 src/train_cnn_local.py --data-dir ../ham10000 --out-dir results/cnn
Options:
    --split-only           only make and save the split (fast), no training
    --archs efficientnet_b0   train only one model
    --epochs 10            fewer epochs if training is slow
"""
import argparse, gc, glob, json, os, platform, random, zipfile

import numpy as np
import pandas as pd
import sklearn
import timm
import torch
import torchvision.transforms as T
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset

SEED = 42
N_TEST, N_VAL = 100, 20            # per class
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def get_device():
    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available():   # Apple Silicon Mac (M1/M2/M3/M4)
        return 'mps'
    return 'cpu'


def find_images(data_dir):
    img_dir = os.path.join(data_dir, 'images')
    if not glob.glob(f'{img_dir}/**/*.jpg', recursive=True):
        zips = glob.glob(f'{data_dir}/HAM10000_images_part_*.zip')
        assert zips, f'No image zip files found in {data_dir}'
        os.makedirs(img_dir, exist_ok=True)
        for z in zips:
            print('Unzipping', os.path.basename(z))
            with zipfile.ZipFile(z) as f:
                f.extractall(img_dir)
    # also accept images already unzipped somewhere in data_dir
    return {os.path.splitext(os.path.basename(p))[0]: p
            for p in glob.glob(f'{data_dir}/**/*.jpg', recursive=True)}


def make_split(data_dir, out_dir, paths):
    meta_file = [f for f in glob.glob(f'{data_dir}/HAM10000_metadata*') if not f.endswith('.zip')][0]
    meta = pd.read_csv(meta_file, sep=None, engine='python')
    meta = meta[meta['dx'].isin(['mel', 'nv'])].copy()
    meta['label'] = (meta['dx'] == 'mel').astype(int)
    meta = meta[meta['image_id'].isin(paths)]

    lesions = meta.groupby('lesion_id').agg(label=('label', 'first'),
                                            histo=('dx_type', lambda s: (s == 'histo').all()))
    print('Lesions by class (1 = melanoma) and histopathology:')
    print(lesions.groupby(['label', 'histo']).size(), '\n')

    rng = np.random.default_rng(SEED)
    test_les, val_les = [], []
    for lab in [1, 0]:
        pool = set(lesions[(lesions.label == lab) & lesions.histo].index)
        t = list(rng.choice(sorted(pool), size=N_TEST, replace=False)); test_les += t
        v = list(rng.choice(sorted(pool - set(t)), size=N_VAL, replace=False)); val_les += v

    def one_image_per_lesion(ids):
        return meta[meta.lesion_id.isin(ids)].groupby('lesion_id').sample(n=1, random_state=SEED)

    test_df, val_df = one_image_per_lesion(test_les), one_image_per_lesion(val_les)
    train_df = meta[~meta.lesion_id.isin(test_les + val_les)]

    tr, va, te = set(train_df.lesion_id), set(val_df.lesion_id), set(test_df.lesion_id)
    assert not (tr & va) and not (tr & te) and not (va & te), 'lesion leakage!'

    for name, df in [('train', train_df), ('val', val_df), ('test', test_df)]:
        f = os.path.join(out_dir, f'{name}_ids.csv')
        new = df[['image_id', 'lesion_id', 'dx', 'dx_type', 'label']].sort_values('image_id')
        if name == 'test' and os.path.exists(f):
            old = pd.read_csv(f)
            assert old.image_id.tolist() == new.image_id.tolist(), \
                'test_ids.csv already exists and differs from the new split. The test set is frozen: stop here.'
        new.to_csv(f, index=False)
        print(f'{name:5s}: {len(df):5d} images, {df.lesion_id.nunique():5d} lesions, {df.label.sum():4d} melanoma')
    return train_df, val_df


class Lesions(Dataset):
    def __init__(self, df, tf, paths):
        self.ids, self.y, self.tf, self.paths = df.image_id.tolist(), df.label.tolist(), tf, paths

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[self.ids[i]]).convert('RGB')), self.y[i]


@torch.no_grad()
def predict(model, dl, device):
    model.eval()
    probs, ys = [], []
    for x, y in dl:
        probs += torch.softmax(model(x.to(device)), 1)[:, 1].cpu().tolist()
        ys += list(y)
    return np.array(ys), np.array(probs)


def train(arch, fit_df, es_dl, fit_dl, device, out_dir, epochs, lr=1e-4, patience=4, pretrained=True):
    torch.manual_seed(SEED)
    model = timm.create_model(arch, pretrained=pretrained, num_classes=2).to(device)
    n_pos = int(fit_df.label.sum()); n_neg = len(fit_df) - n_pos
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor([1.0, n_neg / n_pos], dtype=torch.float32, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best_auc, bad, log = -1.0, 0, []
    ckpt = os.path.join(out_dir, f'{arch}.pt')
    for ep in range(1, epochs + 1):
        model.train(); total = 0.0
        for b, (x, y) in enumerate(fit_dl, 1):
            x, y = x.to(device), y.to(device)
            opt.zero_grad(); loss = loss_fn(model(x), y); loss.backward(); opt.step()
            total += loss.item() * len(y)
            if b % 50 == 0:
                print(f'  batch {b}/{len(fit_dl)}', flush=True)
        y_es, p_es = predict(model, es_dl, device)
        auc = roc_auc_score(y_es, p_es)
        log.append({'epoch': ep, 'train_loss': total / len(fit_df), 'es_auc': auc})
        print(f'{arch} epoch {ep}: loss {total / len(fit_df):.4f}, early-stop AUC {auc:.4f}', flush=True)
        pd.DataFrame(log).to_csv(os.path.join(out_dir, f'{arch}_trainlog.csv'), index=False)
        if auc > best_auc:
            best_auc, bad = auc, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= patience:
                print('early stopping'); break
    model.load_state_dict(torch.load(ckpt, map_location=device))
    return model


def choose_threshold(model, arch, val_dl, device, out_dir):
    y, p = predict(model, val_dl, device)
    fpr, tpr, thr = roc_curve(y, p)
    j = int(np.argmax(tpr - fpr))
    res = {'arch': arch, 'val_auc': float(roc_auc_score(y, p)), 'threshold': float(thr[j]),
           'val_sens': float(tpr[j]), 'val_spec': float(1 - fpr[j])}
    json.dump(res, open(os.path.join(out_dir, f'{arch}_threshold.json'), 'w'), indent=2)
    print(res)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', required=True, help='folder with the HAM10000 zip files and metadata')
    ap.add_argument('--out-dir', default=None, help='default: <data-dir>/run')
    ap.add_argument('--archs', nargs='+', default=['resnet50', 'efficientnet_b0'])
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--split-only', action='store_true')
    ap.add_argument('--no-pretrained', action='store_true', help=argparse.SUPPRESS)  # for testing only
    a = ap.parse_args()

    data_dir = os.path.expanduser(a.data_dir)
    out_dir = os.path.expanduser(a.out_dir or os.path.join(data_dir, 'run'))
    os.makedirs(out_dir, exist_ok=True)
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    device = get_device()

    versions = {'python': platform.python_version(), 'torch': torch.__version__, 'timm': timm.__version__,
                'sklearn': sklearn.__version__, 'machine': platform.platform(), 'device': device}
    json.dump(versions, open(os.path.join(out_dir, 'versions.json'), 'w'), indent=2)
    print('Using', versions, '\n')

    paths = find_images(data_dir)
    print(len(paths), 'images found (expected 10 015)\n')
    train_df, val_df = make_split(data_dir, out_dir, paths)
    if a.split_only:
        print('\nSplit saved. Commit test_ids.csv to GitHub before training.'); return

    train_tf = T.Compose([T.Resize((224, 224)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                          T.RandomRotation(20), T.ColorJitter(0.1, 0.1, 0.1), T.ToTensor(), T.Normalize(MEAN, STD)])
    eval_tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(MEAN, STD)])

    rng = np.random.default_rng(SEED)
    tr_les = np.array(sorted(train_df.lesion_id.unique())); rng.shuffle(tr_les)
    es_les = set(tr_les[:int(0.15 * len(tr_les))])
    fit_df, es_df = train_df[~train_df.lesion_id.isin(es_les)], train_df[train_df.lesion_id.isin(es_les)]
    print(f'\n{len(fit_df)} images for fitting, {len(es_df)} for early stopping\n')

    kw = dict(batch_size=a.batch_size, num_workers=a.workers)
    fit_dl = DataLoader(Lesions(fit_df, train_tf, paths), shuffle=True, **kw)
    es_dl = DataLoader(Lesions(es_df, eval_tf, paths), **kw)
    val_dl = DataLoader(Lesions(val_df, eval_tf, paths), **kw)

    results = []
    for arch in a.archs:
        model = train(arch, fit_df, es_dl, fit_dl, device, out_dir, a.epochs, pretrained=not a.no_pretrained)
        results.append(choose_threshold(model, arch, val_dl, device, out_dir))
        del model; gc.collect()          # free memory before the next model
        if device == 'mps': torch.mps.empty_cache()
        if device == 'cuda': torch.cuda.empty_cache()
    pd.DataFrame(results).to_csv(os.path.join(out_dir, 'cnn_validation_results.csv'), index=False)
    print('\nDone. Results saved in', out_dir)


if __name__ == '__main__':   # needed on macOS for the data loader workers
    main()
