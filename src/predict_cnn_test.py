"""
Increment 3 (CNN part): run the trained CNNs ONCE on the frozen test set.

Only run this when the design is frozen (test_ids.csv committed, thresholds chosen on validation data).
Output: results/cnn/cnn_test_predictions.csv, used by analysis/analyze.py

Usage (from the repository folder):
    python3 src/predict_cnn_test.py --data-dir ../ham10000 --out-dir results/cnn --confirm-frozen
"""
import argparse, json, os, sys

import pandas as pd
import timm
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_cnn_local import Lesions, MEAN, STD, find_images, get_device, predict  # noqa: E402
import torchvision.transforms as T  # noqa: E402

ARM_NAMES = {'resnet50': 'CNN-1', 'efficientnet_b0': 'CNN-2'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--out-dir', default='results/cnn')
    ap.add_argument('--archs', nargs='+', default=['resnet50', 'efficientnet_b0'])
    ap.add_argument('--confirm-frozen', action='store_true',
                    help='confirm that the test set and thresholds are frozen')
    a = ap.parse_args()
    if not a.confirm_frozen:
        sys.exit('Refusing to run on the test set without --confirm-frozen.')

    out_dir = os.path.expanduser(a.out_dir)
    out_file = os.path.join(out_dir, 'cnn_test_predictions.csv')
    if os.path.exists(out_file):
        sys.exit(f'{out_file} already exists. The test set is used once; delete the file only if you know why.')

    device = get_device()
    paths = find_images(os.path.expanduser(a.data_dir))
    test_df = pd.read_csv(os.path.join(out_dir, 'test_ids.csv'))
    eval_tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(MEAN, STD)])
    dl = DataLoader(Lesions(test_df, eval_tf, paths), batch_size=32, num_workers=0)

    rows = []
    for arch in a.archs:
        thr = json.load(open(os.path.join(out_dir, f'{arch}_threshold.json')))['threshold']
        model = timm.create_model(arch, pretrained=False, num_classes=2).to(device)
        model.load_state_dict(torch.load(os.path.join(out_dir, f'{arch}.pt'), map_location=device))
        y, p = predict(model, dl, device)
        assert list(y) == test_df.label.tolist()
        for img, lab, prob in zip(test_df.image_id, y, p):
            rows.append(dict(image_id=img, label=int(lab), arm=ARM_NAMES[arch], model=arch,
                             p_melanoma=float(prob), threshold=thr, pred=int(prob >= thr)))
        print(f'{arch}: done (threshold {thr:.3f})')
    pd.DataFrame(rows).to_csv(out_file, index=False)
    print('Saved', out_file)


if __name__ == '__main__':
    main()
