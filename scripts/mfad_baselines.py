"""Reference results of the MFAD neighbor-day benchmark for one channel (AR(8) features).

Input: a folder made by prepare_inputs.py with splits_neighbor_day_benchmark.csv (11.025-kHz WAV files and dataset.csv).
Steps:
  1. AR(8) features: in 0.5-s frames (centres at 0.5, 1.0, ... s; the last two half-second steps are not used), the
     coefficients of an 8th-order autoregressive model (Yule-Walker), standardized with the training frames.
  2. Validation / evaluation regions: the first 30 % of the frames of each test recording are the validation region
     (hyperparameter selection and thresholds), the remaining 70 % the evaluation region. Drift-control recordings
     (role test_drift) are never used for selection or thresholds.
  3. Main comparison, trained on normal frames only: one-class SVM (nu = 0.05) with the RBF kernel and with the
     8-qubit quantum fidelity kernel of the ZZ feature map (Havlicek et al., Nature 567, 209 (2019); Qiskit's
     ZZFeatureMap with reps=2 and full entanglement, exact state-vector simulation). Reference values: isolation
     forest, autoencoder, and (upper reference) a random forest with anomaly labels, 5-fold cross-validation grouped
     by recording.
  4. Metrics on the evaluation region (test_normal against test_anomaly): frame-level ROC-AUC, AUC of 5-s windows (mean
     score of 10 frames), and recall of 5-s windows at a threshold set to 1 % false positives on the normal validation
     windows. Drift control: AUC of normal frames recorded on later days (test_drift) against the normal test frames
     (0.5 = no day effect), and the fraction of 5-s windows above the threshold for the normal ind takes of the
     training days and for the later-day normal takes.

Usage:
    python scripts/mfad_baselines.py work/nd/CH2            # writes work/nd/CH2/results.csv and scores.npz
"""
import csv, os, sys, wave
import numpy as np
from scipy.linalg import solve_toeplitz
from sklearn.decomposition import PCA  # noqa: F401  (kept for users who want to reduce other features)
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.svm import OneClassSVM

P_AR, FRAME, VAL_FRAC, NU, WIN = 8, 0.5, 0.3, 0.05, 10
GRID = {'RBF': [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0],
        'ZZ': [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]}


# ---------- features ----------
def read_wav(path):
    with wave.open(path) as w:
        fs = w.getframerate(); x = np.frombuffer(w.readframes(w.getnframes()), '<i2') / 32768.0
    return fs, x


def ar_coef(x, p=P_AR):
    x = x - x.mean(); n = len(x); r = np.correlate(x, x, 'full')[n - 1:n + p] / n
    return solve_toeplitz(r[:p], r[1:p + 1])


def file_frames(path):
    fs, x = read_wav(path); h = int(FRAME * fs / 2); nf = int(len(x) / fs / FRAME) - 2
    F = np.array([ar_coef(x[max(int(round((k + 1) * FRAME * fs)) - h, 0):int(round((k + 1) * FRAME * fs)) + h]) for k in range(nf)])
    return F, np.arange(nf) / nf                     # features, relative position in the recording


def load(folder):
    rows = list(csv.DictReader(open(os.path.join(folder, 'dataset.csv'), encoding='utf-8-sig')))
    tr = [r for r in rows if r['role'] == 'train']; te = [r for r in rows if r['role'] != 'train']
    Xtr = np.vstack([file_frames(os.path.join(folder, r['file']))[0] for r in tr])
    Xte, pos, fid, lab, role, mode = [], [], [], [], [], []
    for i, r in enumerate(te):
        F, t = file_frames(os.path.join(folder, r['file'])); Xte.append(F); pos.append(t); fid += [i] * len(F)
        lab += [r['label']] * len(F); role += [r['role']] * len(F); mode += [r['mode']] * len(F)
    Xte, pos, fid = np.vstack(Xte), np.concatenate(pos), np.array(fid)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-12
    return (Xtr - mu) / sd, (Xte - mu) / sd, pos, fid, np.array(lab), np.array(role), np.array(mode)


# ---------- kernels ----------
H = np.array([[1, 1], [1, -1]], complex) / np.sqrt(2)


def zz_states(X, reps=2):
    """ZZFeatureMap (Havlicek et al. 2019; Qiskit's default: reps=2, entanglement='full'): each repetition applies H and
    a phase rotation of 2 x_i on every qubit, then CNOT-R_Z(2 (pi - x_i)(pi - x_j))-CNOT on every pair i < j."""
    N, n = X.shape; psi = np.zeros((N,) + (2,) * n, complex); psi[(slice(None),) + (0,) * n] = 1
    def g1(q, U):
        nonlocal psi
        p = np.moveaxis(psi, q + 1, -1); sh = p.shape
        p = np.einsum('nij,nmj->nmi', np.broadcast_to(U, (N, 2, 2)), p.reshape(N, -1, 2)).reshape(sh); psi = np.moveaxis(p, -1, q + 1)
    def rz(t):
        z = np.zeros((N, 2, 2), complex); z[:, 0, 0], z[:, 1, 1] = np.exp(-.5j * t), np.exp(.5j * t); return z
    def cx(c, t):
        sl = [slice(None)] * (n + 1); sl[c + 1] = 1; psi[tuple(sl)] = np.flip(psi[tuple(sl)], axis=t + 1 if t < c else t).copy()
    for _ in range(reps):
        for q in range(n): g1(q, H)
        for q in range(n): g1(q, rz(2 * X[:, q]))
        for i in range(n):
            for j in range(i + 1, n):
                cx(i, j); g1(j, rz(2 * (np.pi - X[:, i]) * (np.pi - X[:, j]))); cx(i, j)
    return psi.reshape(N, -1)


def gram(kind, p, A, B):
    if kind == 'RBF':
        d = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T; return np.exp(-p * np.clip(d, 0, None))
    Sa = zz_states(p * A); Sb = Sa if B is A else zz_states(p * B); return np.abs(Sa @ Sb.conj().T) ** 2


# ---------- evaluation ----------
def windows(s, mask, fid, pos, y):
    S, Y = [], []
    for q in np.unique(fid):
        m = np.where((fid == q) & mask)[0]; m = m[np.argsort(pos[m])]
        for a in range(0, len(m) - WIN + 1, WIN): S.append(s[m[a:a + WIN]].mean()); Y.append(y[m[0]])
    return np.array(S), np.array(Y)


def metrics(s, y, val, ev, fid, pos, role, mode):
    m = role != 'test_drift'
    S5, Y5 = windows(s, ev & m, fid, pos, y); Sv, Yv = windows(s, val & m, fid, pos, y); th = np.quantile(Sv[Yv == 0], 0.99)
    out = dict(frame_AUC=roc_auc_score(y[ev & m], s[ev & m]), AUC_5s=roc_auc_score(Y5, S5), recall_5s=float((S5[Y5 == 1] > th).mean()))
    if (role == 'test_drift').any():
        d = role == 'test_drift'; n = role == 'test_normal'
        out['drift_AUC'] = roc_auc_score(d[ev & (d | n)], s[ev & (d | n)])
        Sd, _ = windows(s, ev & d, fid, pos, y); Si, _ = windows(s, ev & n & (mode == 'ind'), fid, pos, y)
        out['false_alarm_ind_same_days'] = float((Si > th).mean()); out['false_alarm_later_days'] = float((Sd > th).mean())
    return out


def pick(rows, tol=1e-3):
    best = max(a for _, a in rows); cand = [p for p, a in rows if a >= best - tol]; return cand[len(cand) // 2]


def evaluate(Xtr, Xte, pos, fid, lab, role, mode, rf_folds=5):
    y = (lab != 'normal').astype(int); val = pos < VAL_FRAC; ev = ~val; sel = val & (role != 'test_drift'); out = []; SC = {}
    for kind in ['RBF', 'ZZ']:
        def score(p):
            return -OneClassSVM(kernel='precomputed', nu=NU).fit(gram(kind, p, Xtr, Xtr)).decision_function(gram(kind, p, Xte, Xtr))
        rows = [(p, roc_auc_score(y[sel], score(p)[sel])) for p in GRID[kind]]; p = pick(rows); SC[f'OC-SVM {kind}'] = score(p)
        edge = ' (edge of the grid)' if p in (GRID[kind][0], GRID[kind][-1]) else ''
        out.append(dict(method=f'OC-SVM {kind}', setting=f'{p:g}{edge}', **metrics(SC[f'OC-SVM {kind}'], y, val, ev, fid, pos, role, mode))); print(out[-1], flush=True)
    best = None                                                          # isolation forest
    for ms in [64, 256, 1024]:
        for mf in [0.5, 1.0]:
            s = -IsolationForest(n_estimators=300, max_samples=min(ms, len(Xtr)), max_features=mf, random_state=0).fit(Xtr).score_samples(Xte)
            a = roc_auc_score(y[sel], s[sel]); best = max(best, (a, (ms, mf), s), key=lambda r: r[0]) if best else (a, (ms, mf), s)
    SC['Isolation forest'] = best[2]
    out.append(dict(method='Isolation forest', setting=best[1], **metrics(best[2], y, val, ev, fid, pos, role, mode))); print(out[-1], flush=True)
    best = None                                                          # autoencoder
    for b in [2, 4, 8]:
        for al in [1e-4, 1e-3, 1e-2]:
            m = MLPRegressor(hidden_layer_sizes=(32, b, 32), activation='tanh', alpha=al, max_iter=800, early_stopping=True, n_iter_no_change=20, random_state=0).fit(Xtr, Xtr)
            s = ((m.predict(Xte) - Xte) ** 2).mean(1); a = roc_auc_score(y[sel], s[sel])
            best = max(best, (a, (b, al), s), key=lambda r: r[0]) if best else (a, (b, al), s)
    SC['Autoencoder'] = best[2]
    out.append(dict(method='Autoencoder', setting=best[1], **metrics(best[2], y, val, ev, fid, pos, role, mode))); print(out[-1], flush=True)
    keep = role != 'test_drift'                                          # random forest (supervised); drift takes not used
    prob = np.full(len(y), np.nan); files = np.unique(fid[keep]); flab = np.array([lab[fid == q][0] for q in files])
    for trf, tef in StratifiedGroupKFold(rf_folds, shuffle=True, random_state=0).split(files, flab, files):
        tr = np.isin(fid, files[trf]); te = np.isin(fid, files[tef])
        rf = RandomForestClassifier(500, min_samples_leaf=5, n_jobs=1, random_state=0).fit(np.vstack([Xtr, Xte[tr]]), np.r_[np.zeros(len(Xtr)), y[tr]])
        prob[te] = rf.predict_proba(Xte[te])[:, 1]
    SC['Random forest (supervised)'] = prob
    k = keep
    out.append(dict(method='Random forest (supervised)', setting='500 trees', **metrics(prob[k], y[k], val[k], ev[k], fid[k], pos[k], role[k], mode[k]))); print(out[-1], flush=True)
    return out, SC, y, val


def main(folder):
    Xtr, Xte, pos, fid, lab, role, mode = load(folder)
    out, SC, y, val = evaluate(Xtr, Xte, pos, fid, lab, role, mode)
    np.savez(os.path.join(folder, 'scores.npz'), y=y, val=val, fid=fid, pos=pos, label=lab, role=role, mode=mode, **{k.replace(' ', '_'): v for k, v in SC.items()})
    cols = sorted({k for o in out for k in o}, key=lambda k: list(out[0]).index(k) if k in out[0] else 99)
    with open(os.path.join(folder, 'results.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(out)


if __name__ == '__main__':
    main(sys.argv[1])
