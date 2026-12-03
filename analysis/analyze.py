"""
Increment 5: statistical analysis, tables and figures.

Inputs
    results/cnn/cnn_test_predictions.csv     from src/predict_cnn_test.py
    results/cnn/cnn_validation_results.csv   from src/train_cnn_local.py (used to pick the best CNN)
    results/llm/llm_test_predictions.csv     from notebooks/ham10000_llm_arms.ipynb

Outputs (results/analysis/)
    table_main.csv/.tex           sensitivity, specificity, accuracy, F1, AUC with 95 % bootstrap CIs, invalid answers
    table_comparisons.csv/.tex    paired comparisons: McNemar (sens, spec), DeLong (AUC), Bonferroni
    table_retest.csv/.tex         SQ2: test-retest agreement of the LLM arms
    table_sensitivity_analysis.csv/.tex   same metrics with invalid answers excluded
    fig_roc.png/.pdf, fig_forest.png/.pdf, fig_confusion.png/.pdf
    summary.md                    the key numbers in plain text

Main analysis (Section 3.6 of the report): invalid LLM answers count as wrong, and get the worst-case
probability for AUC (0 for a melanoma, 1 for a nevus). Repeat 1 is used for all LLM arms.

Usage (from the repository folder):
    python3 analysis/analyze.py
"""
import argparse, itertools, json, os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import cohen_kappa_score, roc_auc_score, roc_curve
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.inter_rater import aggregate_raters, fleiss_kappa

SEED = 42
N_BOOT = 2000
MARGIN = 0.05                                        # prespecified AUC margin
ARM_ORDER = ['CNN-1', 'CNN-2', 'LLM-1a', 'LLM-1b', 'LLM-2a', 'LLM-2b']
ARM_LABEL = {'CNN-1': 'ResNet50', 'CNN-2': 'EfficientNet-B0',
             'LLM-1a': 'GPT-4o zero-shot', 'LLM-1b': 'GPT-4o few-shot',
             'LLM-2a': 'Claude zero-shot', 'LLM-2b': 'Claude few-shot'}
CNN_ARM = {'resnet50': 'CNN-1', 'efficientnet_b0': 'CNN-2'}

# Validated categorical palette (fixed order; follows the arm, never its rank)
COLOR = dict(zip(ARM_ORDER, ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17']))
STYLE = {'CNN-1': '-', 'CNN-2': '-', 'LLM-1a': '--', 'LLM-1b': ':', 'LLM-2a': '--', 'LLM-2b': ':'}
MARKER = {'CNN-1': 'o', 'CNN-2': 's', 'LLM-1a': '^', 'LLM-1b': 'v', 'LLM-2a': 'D', 'LLM-2b': 'P'}
INK, INK2, GRID = '#1a1a1a', '#6b6b6b', '#e6e6e6'
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
                     'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'text.color': INK, 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.dpi': 300, 'savefig.bbox': 'tight'})


# ---------------------------------------------------------------- data
def load(root):
    cnn = pd.read_csv(f'{root}/results/cnn/cnn_test_predictions.csv')
    cnn = cnn.assign(repeat=1, valid=True)[['image_id', 'label', 'arm', 'repeat', 'p_melanoma', 'pred', 'valid']]

    llm_all = pd.read_csv(f'{root}/results/llm/llm_test_predictions.csv')
    llm_all['valid'] = llm_all['valid'].astype(bool)
    llm_all['p_melanoma'] = llm_all['p_melanoma'] / 100.0
    llm = llm_all[llm_all.repeat == 1][['image_id', 'label', 'arm', 'repeat', 'p_melanoma', 'pred', 'valid']]

    df = pd.concat([cnn, llm], ignore_index=True)
    arms = [a for a in ARM_ORDER if a in set(df.arm)]
    counts = df.groupby('arm').image_id.nunique()
    assert counts.nunique() == 1, f'Arms do not have the same number of test images:\n{counts}'
    sets = [set(df[df.arm == a].image_id) for a in arms]
    assert all(s == sets[0] for s in sets), 'Arms were not run on the same test images'

    val = pd.read_csv(f'{root}/results/cnn/cnn_validation_results.csv')
    best_cnn = CNN_ARM[val.sort_values('val_auc', ascending=False).iloc[0]['arch']]
    return df, llm_all, arms, best_cnn


def to_wide(df, arms, exclude_invalid=False):
    """One row per image; columns prob_<arm>, pred_<arm>, valid_<arm>. Invalid answers: worst case."""
    d = df.copy()
    if not exclude_invalid:
        bad = ~d.valid
        d.loc[bad, 'pred'] = 1 - d.loc[bad, 'label']
        d.loc[bad, 'p_melanoma'] = 1.0 - d.loc[bad, 'label']
    w = d.pivot(index='image_id', columns='arm', values=['p_melanoma', 'pred', 'valid'])
    out = pd.DataFrame({'label': d.groupby('image_id').label.first()})
    for a in arms:
        out[f'prob_{a}'] = w[('p_melanoma', a)]
        out[f'pred_{a}'] = w[('pred', a)]
        out[f'valid_{a}'] = w[('valid', a)].astype(bool)
    return out.sort_index()


# ---------------------------------------------------------------- metrics
def metrics(y, pred, prob):
    y, pred = np.asarray(y, int), np.asarray(pred, int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    auc = roc_auc_score(y, prob) if len(set(y)) == 2 else np.nan
    return dict(sens=sens, spec=spec, acc=(tp + tn) / len(y), f1=f1, auc=auc, tp=tp, fn=fn, tn=tn, fp=fp)


def bootstrap(y, cols, n=N_BOOT, seed=SEED):
    """Stratified, paired bootstrap: the same resampled images for every arm."""
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    out = {a: [] for a in cols}
    for _ in range(n):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        for a, (pred, prob) in cols.items():
            m = metrics(y[idx], pred[idx], prob[idx])
            out[a].append([m['sens'], m['spec'], m['acc'], m['f1'], m['auc']])
    return {a: np.array(v) for a, v in out.items()}


def ci(v):
    return np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)


# ---------------------------------------------------------------- DeLong (Sun & Xu 2014, fast version)
def _midrank(x):
    order = np.argsort(x, kind='mergesort'); z = x[order]; n = len(x)
    t = np.zeros(n); i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n); out[order] = t
    return out


def delong(y, p1, p2):
    """AUC difference (p1 - p2), its 95 % CI and two-sided p-value for paired ROC curves."""
    y = np.asarray(y, int)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    m, n = len(pos), len(neg)
    aucs, v01, v10 = [], [], []
    for p in (np.asarray(p1, float), np.asarray(p2, float)):
        x, yy = p[pos], p[neg]
        tx, ty, tz = _midrank(x), _midrank(yy), _midrank(np.concatenate([x, yy]))
        aucs.append(tz[:m].sum() / (m * n) - (m + 1) / (2 * n))
        v01.append((tz[:m] - tx) / n)
        v10.append(1 - (tz[m:] - ty) / m)
    s = np.cov(np.array(v01)) / m + np.cov(np.array(v10)) / n
    diff = aucs[0] - aucs[1]
    se = np.sqrt(max(s[0, 0] + s[1, 1] - 2 * s[0, 1], 1e-12))
    return diff, diff - 1.96 * se, diff + 1.96 * se, 2 * norm.sf(abs(diff) / se)


def mcnemar_p(correct_a, correct_b):
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    table = [[int((a & b).sum()), int((a & ~b).sum())], [int((~a & b).sum()), int((~a & ~b).sum())]]
    return float(mcnemar(table, exact=True).pvalue), table[0][1], table[1][0]


# ---------------------------------------------------------------- tables
def fmt(x, lo=None, hi=None, pct=True):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return '–'
    if pct:
        s = f'{100 * x:.1f}'
        return s if lo is None else f'{s} ({100 * lo:.1f}–{100 * hi:.1f})'
    s = f'{x:.3f}'
    return s if lo is None else f'{s} ({lo:.3f}–{hi:.3f})'


def fmt_p(p):
    return '<0.001' if p < 0.001 else f'{p:.3f}'


def to_latex(df, path, caption, label):
    cols = 'l' * len(df.columns)
    esc = lambda s: str(s).replace('%', r'\%').replace('&', r'\&').replace('_', r'\_').replace('–', '--')
    lines = [r'\begin{table}[ht]', r'\centering', r'\small', rf'\caption{{{caption}}}', rf'\label{{{label}}}',
             rf'\begin{{tabular}}{{{cols}}}', r'\hline',
             ' & '.join(esc(c) for c in df.columns) + r' \\', r'\hline']
    lines += [' & '.join(esc(v) for v in row) + r' \\' for row in df.astype(str).values]
    lines += [r'\hline', r'\end{tabular}', r'\end{table}']
    open(path, 'w').write('\n'.join(lines) + '\n')


def save(df, out, name, caption):
    df.to_csv(f'{out}/{name}.csv', index=False)
    to_latex(df, f'{out}/{name}.tex', caption, f'tab:{name}')


def main_table(w, arms, valid_counts=None):
    y = w.label.values
    cols = {a: (w[f'pred_{a}'].values.astype(int), w[f'prob_{a}'].values) for a in arms}
    boot = bootstrap(y, cols)
    rows, raw = [], {}
    for a in arms:
        m = metrics(y, *cols[a]); raw[a] = m
        b = boot[a]
        rows.append({'Arm': a, 'Model': ARM_LABEL[a],
                     'Sensitivity, % (95% CI)': fmt(m['sens'], *ci(b[:, 0])),
                     'Specificity, % (95% CI)': fmt(m['spec'], *ci(b[:, 1])),
                     'Accuracy, %': fmt(m['acc']), 'F1': fmt(m['f1'], pct=False),
                     'AUC (95% CI)': fmt(m['auc'], *ci(b[:, 4]), pct=False),
                     'TP/FN/TN/FP': f"{m['tp']}/{m['fn']}/{m['tn']}/{m['fp']}"})
        raw[a]['boot'] = b
        if valid_counts is not None:
            rows[-1]['Invalid answers'] = int(len(w) - valid_counts[a])
    return pd.DataFrame(rows), raw


def comparisons(w, arms, best_cnn):
    y = w.label.values
    mel, nev = y == 1, y == 0
    llm_arms = [a for a in arms if a.startswith('LLM')]
    pairs = [(a, best_cnn, 'LLM vs best CNN') for a in llm_arms]
    pairs += [(f, z, 'Few-shot vs zero-shot (SQ1)') for f, z in [('LLM-1b', 'LLM-1a'), ('LLM-2b', 'LLM-2a')]
              if f in arms and z in arms]
    k = len(pairs)
    rows = []
    for a, b, fam in pairs:
        ca = w[f'pred_{a}'].values == y; cb = w[f'pred_{b}'].values == y
        p_sens, _, _ = mcnemar_p(ca[mel], cb[mel])
        p_spec, _, _ = mcnemar_p(ca[nev], cb[nev])
        d, lo, hi, p_auc = delong(y, w[f'prob_{a}'].values, w[f'prob_{b}'].values)
        sens_d = ca[mel].mean() - cb[mel].mean(); spec_d = ca[nev].mean() - cb[nev].mean()
        row = {'Comparison': f'{a} vs {b}', 'Family': fam,
               'Δ sens., pp': f'{100 * sens_d:+.1f}', 'p sens.': fmt_p(p_sens), 'p sens. adj.': fmt_p(min(1, p_sens * k)),
               'Δ spec., pp': f'{100 * spec_d:+.1f}', 'p spec.': fmt_p(p_spec), 'p spec. adj.': fmt_p(min(1, p_spec * k)),
               'Δ AUC (95% CI)': f'{d:+.3f} ({lo:+.3f} to {hi:+.3f})', 'p AUC': fmt_p(p_auc),
               'p AUC adj.': fmt_p(min(1, p_auc * k))}
        if fam == 'LLM vs best CNN':
            row['Comparable (plan: |Δ|<0.05 and CI incl. 0)'] = 'yes' if abs(d) < MARGIN and lo <= 0 <= hi else 'no'
            row['Non-inferior (lower CI > −0.05)'] = 'yes' if lo > -MARGIN else 'no'
        rows.append(row)
    return pd.DataFrame(rows).fillna(''), k


def retest(llm_all):
    rows = []
    for a in [x for x in ARM_ORDER if x.startswith('LLM') and x in set(llm_all.arm)]:
        d = llm_all[llm_all.arm == a].copy()
        d['rating'] = np.where(d.valid, d.diagnosis.fillna('invalid'), 'invalid')
        n_rep = d.groupby('image_id').repeat.nunique()
        ids = n_rep[n_rep >= 3].index
        if len(ids) == 0:
            continue
        r = d[d.image_id.isin(ids) & d.repeat.isin([1, 2, 3])].pivot(index='image_id', columns='repeat', values='rating')
        identical = (r.nunique(axis=1) == 1).mean()
        cats = {'melanoma': 0, 'nevus': 1, 'invalid': 2}
        codes = r.replace(cats).astype(int).values
        table, _ = aggregate_raters(codes, n_cat=3)
        with np.errstate(all='ignore'):
            fk = fleiss_kappa(table) if len(np.unique(codes)) > 1 else np.nan
            pair_k = [cohen_kappa_score(r[i], r[j]) for i, j in itertools.combinations([1, 2, 3], 2)]
        rows.append({'Arm': a, 'Model': ARM_LABEL[a], 'Images': len(ids),
                     'Identical in all 3 repeats, %': f'{100 * identical:.1f}',
                     "Fleiss' κ": '–' if np.isnan(fk) else f'{fk:.3f}',
                     "Mean pairwise Cohen's κ": '–' if np.all(np.isnan(pair_k)) else f'{np.nanmean(pair_k):.3f}'})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures
def fig_roc(w, arms, out):
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    ax.plot([0, 1], [0, 1], color=GRID, lw=1, zorder=0)
    y = w.label.values
    for a in arms:
        fpr, tpr, _ = roc_curve(y, w[f'prob_{a}'].values)
        auc = roc_auc_score(y, w[f'prob_{a}'].values)
        ax.plot(fpr, tpr, color=COLOR[a], ls=STYLE[a], lw=2, label=f'{ARM_LABEL[a]} (AUC {auc:.2f})')
        m = metrics(y, w[f'pred_{a}'].values, w[f'prob_{a}'].values)
        ax.plot(1 - m['spec'], m['sens'], marker=MARKER[a], ms=8, color=COLOR[a],
                markeredgecolor='white', markeredgewidth=1.5, ls='none', zorder=5)
    ax.set(xlim=(-0.01, 1.01), ylim=(-0.01, 1.01), xlabel='1 − specificity', ylabel='Sensitivity', aspect='equal')
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.legend(loc='lower right', frameon=False, fontsize=8.5)
    ax.set_title('Markers: operating point at the decision threshold or stated label', fontsize=8.5, color=INK2)
    for ext in ('png', 'pdf'):
        fig.savefig(f'{out}/fig_roc.{ext}')
    plt.close(fig)


def fig_forest(raw, arms, out):
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2), sharey=True)
    for ax, (k, title, scale) in zip(axes, [(0, 'Sensitivity', 100), (1, 'Specificity', 100), (4, 'AUC', 1)]):
        for i, a in enumerate(arms):
            est = [raw[a]['sens'], raw[a]['spec'], None, None, raw[a]['auc']][k]
            lo, hi = ci(raw[a]['boot'][:, k])
            ax.plot([lo * scale, hi * scale], [i, i], color=COLOR[a], lw=2, solid_capstyle='round')
            ax.plot(est * scale, i, marker=MARKER[a], ms=8, color=COLOR[a], markeredgecolor='white', markeredgewidth=1.5)
        ax.set_title(title + (' (%)' if scale == 100 else ''), fontsize=10)
        ax.grid(axis='x', color=GRID, lw=0.6); ax.set_axisbelow(True)
        ax.set_xlim(0, scale * 1.02)
    axes[0].set_yticks(range(len(arms)), [ARM_LABEL[a] for a in arms])
    axes[0].invert_yaxis()
    fig.text(0.5, -0.02, 'Point estimate with 95 % bootstrap confidence interval (2 000 stratified resamples)',
             ha='center', fontsize=8.5, color=INK2)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(f'{out}/fig_forest.{ext}')
    plt.close(fig)


def fig_confusion(raw, arms, out):
    ncol = 3; nrow = int(np.ceil(len(arms) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.5, 2.6 * nrow))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list('blue', ['#ffffff', '#cce3fd', '#519ced', '#1757ac'])
    for ax, a in zip(np.ravel(axes), arms):
        m = raw[a]
        mat = np.array([[m['tp'], m['fn']], [m['fp'], m['tn']]])
        ax.imshow(mat, cmap=cmap, vmin=0, vmax=mat.sum() / 2)
        for (i, j), v in np.ndenumerate(mat):
            ax.text(j, i, str(v), ha='center', va='center', fontsize=11,
                    color='white' if v > mat.sum() / 2 * 0.6 else INK)
        ax.set_xticks([0, 1], ['melanoma', 'nevus']); ax.set_yticks([0, 1], ['melanoma', 'nevus'])
        ax.set_title(ARM_LABEL[a], fontsize=9.5)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    for ax in np.ravel(axes)[len(arms):]:
        ax.axis('off')
    fig.supxlabel('Predicted', fontsize=9.5); fig.supylabel('Histopathology', fontsize=9.5)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(f'{out}/fig_confusion.{ext}')
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='.', help='repository folder')
    a = ap.parse_args()
    root = os.path.expanduser(a.root)
    out = f'{root}/results/analysis'
    os.makedirs(out, exist_ok=True)

    df, llm_all, arms, best_cnn = load(root)
    w = to_wide(df, arms)
    valid_counts = {x: int(df[df.arm == x].valid.sum()) for x in arms}
    print(f'{len(w)} test images, {int(w.label.sum())} melanoma. Arms: {arms}. Best CNN on validation: {best_cnn}\n')

    t_main, raw = main_table(w, arms, valid_counts)
    save(t_main, out, 'table_main', 'Diagnostic performance on the 200 test images (invalid LLM answers counted as wrong).')
    t_cmp, k = comparisons(w, arms, best_cnn)
    save(t_cmp, out, 'table_comparisons',
         f'Paired comparisons. p adj.: Bonferroni-corrected for {k} comparisons. Best CNN chosen on validation AUC: {best_cnn}.')
    t_rt = retest(llm_all)
    if len(t_rt):
        save(t_rt, out, 'table_retest', 'Test–retest agreement of the LLM arms (SQ2); invalid answers as a separate category.')

    # Sensitivity analysis: invalid answers excluded (per arm; not paired)
    rows = []
    for x in arms:
        d = df[(df.arm == x) & df.valid]
        m = metrics(d.label.values, d.pred.values.astype(int), d.p_melanoma.values)
        rows.append({'Arm': x, 'Model': ARM_LABEL[x], 'Valid answers': len(d), 'Sensitivity, %': fmt(m['sens']),
                     'Specificity, %': fmt(m['spec']), 'AUC': fmt(m['auc'], pct=False)})
    t_sa = pd.DataFrame(rows)
    save(t_sa, out, 'table_sensitivity_analysis', 'Sensitivity analysis: invalid LLM answers excluded.')

    fig_roc(w, arms, out); fig_forest(raw, arms, out); fig_confusion(raw, arms, out)

    with open(f'{out}/summary.md', 'w') as f:
        f.write(f'# Results summary\n\nTest images: {len(w)} ({int(w.label.sum())} melanoma). '
                f'Best CNN (validation AUC): {best_cnn} ({ARM_LABEL[best_cnn]}).\n\n')
        for name, t in [('Main results', t_main), ('Paired comparisons', t_cmp),
                        ('Test–retest (SQ2)', t_rt), ('Sensitivity analysis (invalid excluded)', t_sa)]:
            if len(t):
                f.write(f'## {name}\n\n' + t.to_string(index=False) + '\n\n')
    pd.set_option('display.width', 200, 'display.max_columns', 20)
    print(t_main.to_string(index=False), '\n'); print(t_cmp.to_string(index=False), '\n')
    if len(t_rt):
        print(t_rt.to_string(index=False), '\n')
    print('Saved tables and figures in', out)


if __name__ == '__main__':
    main()
