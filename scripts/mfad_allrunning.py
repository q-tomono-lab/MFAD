"""All-devices-running (cross-day) evaluation for one channel: AR(8), MFCC or MFCC-PCA features, OC-SVM with the RBF kernel and the
ZZ-feature-map fidelity kernel, isolation forest and autoencoder (reference values), random forest (supervised,
3-fold cross-validation grouped by recording). Same features, model selection and metrics as mfad_baselines.py.

Input: a folder made by prepare_inputs.py with splits_allrunning_crossday.csv.
Usage:
    python scripts/mfad_allrunning.py work/ar/CH1 [--features mfcc | --features mfcc_pca --k 8]   # writes results.csv and scores.npz in that folder
"""
import csv, os, sys
import numpy as np
from sklearn.svm import OneClassSVM
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import StratifiedGroupKFold
import mfad_baselines as M


def evaluate(Xtr, Xte, fte, pte, lab, grp):
    y = (lab != 'normal').astype(int); val = pte < M.VAL_FRAC; ev = ~val
    SC, sel = {}, {}
    for kind in ['RBF', 'ZZ']:
        def score(p):
            m = OneClassSVM(kernel='precomputed', nu=M.NU).fit(M.gram(kind, p, Xtr, Xtr))
            return -m.decision_function(M.gram(kind, p, Xte, Xtr))
        cand = [(p, roc_auc_score(y[val], score(p)[val])) for p in M.GRID[kind]]
        sel[kind] = M.pick(cand); SC[kind] = score(sel[kind])
    best = None
    for ms in [64, 256, 1024]:
        for mf in [0.5, 1.0]:
            s = -IsolationForest(n_estimators=300, max_samples=min(ms, len(Xtr)), max_features=mf, random_state=0).fit(Xtr).score_samples(Xte)
            a = roc_auc_score(y[val], s[val])
            if best is None or a > best[0]: best = (a, (ms, mf), s)
    SC['IF'], sel['IF'] = best[2], best[1]; best = None
    for b in [2, 4, 8]:
        for al in [1e-4, 1e-3, 1e-2]:
            m = MLPRegressor(hidden_layer_sizes=(32, b, 32), activation='tanh', alpha=al, max_iter=800,
                             early_stopping=True, n_iter_no_change=20, random_state=0).fit(Xtr, Xtr)
            s = ((m.predict(Xte) - Xte) ** 2).mean(1); a = roc_auc_score(y[val], s[val])
            if best is None or a > best[0]: best = (a, (b, al), s)
    SC['AE'], sel['AE'] = best[2], best[1]
    prob = np.zeros(len(y)); files = np.unique(fte); flab = np.array([lab[fte == q][0] for q in files])
    for a_, b_ in StratifiedGroupKFold(3, shuffle=True, random_state=0).split(files, flab, files):
        trm = np.isin(fte, files[a_]); tem = np.isin(fte, files[b_])
        rf = RandomForestClassifier(500, min_samples_leaf=5, n_jobs=1, random_state=0).fit(
            np.vstack([Xtr, Xte[trm]]), np.r_[np.zeros(len(Xtr)), y[trm]])
        prob[tem] = rf.predict_proba(Xte[tem])[:, 1]
    SC['RF'], sel['RF'] = prob, '500 trees'
    out = []
    for k, s in SC.items():
        for g, name in [('test_anomaly1', 'one anomaly'), ('test_anomaly2', 'two anomalies')]:
            m = (grp == 'test_normal') | (grp == g)
            out.append(dict(method=k, subset=name, setting=sel[k], **M.metrics(s[m], y[m], val[m], ev[m], fte[m], pte[m], grp[m], np.array(['cnt'] * int(m.sum())))))
    return out, SC, y, val


def main(folder):
    rows = list(csv.DictReader(open(os.path.join(folder, 'dataset.csv'), encoding='utf-8')))
    F, fid, pos = [], [], []
    for i, r in enumerate(rows):
        f, p = M.frames(os.path.join(folder, r['file'])); F.append(f); pos.append(p); fid += [i] * len(f)
    F, pos, fid = np.vstack(F), np.concatenate(pos), np.array(fid)
    roles = np.array([r['role'] for r in rows]); labels = np.array([r['label'] for r in rows])
    tr = roles[fid] == 'train'; te = ~tr
    mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-12; Z = (F - mu) / sd
    Ztr, Zte = M.reduce(Z[tr], Z[te])
    out, SC, y, val = evaluate(Ztr, Zte, fid[te], pos[te], labels[fid[te]], roles[fid[te]])
    sfx = M.suffix()
    np.savez(os.path.join(folder, f'scores{sfx}.npz'), y=y, val=val, fid=fid[te], pos=pos[te], label=labels[fid[te]], group=roles[fid[te]], **SC)
    with open(os.path.join(folder, f'results{sfx}.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    for o in out: print(o)


if __name__ == '__main__':
    if '--features' in sys.argv:
        M.FEATURES = sys.argv[sys.argv.index('--features') + 1]
    if '--k' in sys.argv:
        M.NPC = int(sys.argv[sys.argv.index('--k') + 1])
    main(sys.argv[1])
