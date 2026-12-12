"""Step 2 of the final-report pipeline: every experiment, table and figure in the paper.

Input : <cache>/features.npz written by extract_features.py
Output: results/*.json (all numbers), results/pred_*.npz (predictions), report/figures/*.pdf, report/tables/*.tex,
        report/numbers.tex (macros used in the text)
Usage : python analysis.py [cache_dir] [--force stage1,stage2,...]
Stages are cached in results/<stage>.json (+ results/pred_*.npz); a finished stage is skipped on the next run unless named
in --force. The repository ships results/, so a plain run only rebuilds the figures, tables and numbers.tex from it;
delete results/ to recompute every experiment. --force re-runs only the named stages, not the ones that depend on them
(fusion reads the predictions of classical, mlp, wavlm and text; analysis those of all audio models and the fusions;
text_words uses the text result and clustering the wavlm result).

Protocol (identical to the weekly notebooks): race-grouped split with GroupShuffleSplit(random_state=470), 20% of the
races for test and 25% of the remaining races for validation; every hyperparameter and design choice is selected on the
validation races; each selected model is then refit on train+validation (neural nets for the number of epochs chosen by
early stopping on validation) and evaluated once on the test races. Decision metric: macro-F1 over the 10 drivers.
"""
import os, re, sys, json, time, copy, random, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC, LinearSVC
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (f1_score, accuracy_score, roc_auc_score, confusion_matrix, silhouette_score,
                             adjusted_rand_score, normalized_mutual_info_score)

SEED = 470
ROOT = os.path.dirname(os.path.abspath(__file__))
SMOKE = "--smoke" in sys.argv   # fast end-to-end check of the code paths (tiny epochs, few representations); writes to smoke/
BASE = os.path.join(ROOT, "smoke") if SMOKE else ROOT
RES, FIG, TAB = (os.path.join(BASE, *p) for p in (["results"], ["report", "figures"], ["report", "tables"]))
for d in (RES, FIG, TAB):
    os.makedirs(d, exist_ok=True)
argv = sys.argv[1:]
FORCE = set()
if "--force" in argv:   # --force stage1,stage2: recompute these stages even if cached
    i = argv.index("--force"); FORCE = set(argv[i + 1].split(",")); argv = argv[:i] + argv[i + 2:]
args = [a for a in argv if not a.startswith("--")]
CACHE = args[0] if args else os.path.join(os.environ.get("LOCALAPPDATA", "."), "bil470cache", "final")
# Results depend slightly on the CPU thread count (floating-point summation order), so both thread pools are fixed to their
# defaults on the 8-core, 12-thread CPU used for the paper and the weekly notebooks: PyTorch (default: physical cores) to 8
# (e.g. 128-64 MLP validation macro-F1: 0.7507 with 8 threads, 0.7544 with 10) and OpenBLAS, which numpy and scipy use for
# the logistic regressions (default: logical CPUs), to 12 (e.g. WavLM + LR test macro-F1: 0.8173 with 12 threads, 0.8158
# with 8). threadpoolctl is used because OPENBLAS_NUM_THREADS cannot exceed the number of logical CPUs.
torch.set_num_threads(8)
threadpool_limits(12, user_api="blas")
# pre-trained text models pinned to Hub commits (the WavLM commit is pinned in extract_features.py)
REVISIONS = {"distilbert-base-uncased": "12040accade4e8a0f71eabdb258fecc2e7e948be",
             "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"}


def set_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def stage(name, fn):
    """Run fn() once and cache its JSON result; later runs load it."""
    path = os.path.join(RES, name + ".json")
    if os.path.exists(path) and name not in FORCE:
        return json.load(open(path, encoding="utf-8"))
    t0 = time.time(); print("== stage", name, flush=True)
    out = fn()
    out["_seconds"] = round(time.time() - t0, 1)
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("== stage %s done in %.0f s" % (name, out["_seconds"]), flush=True)
    return out


def save_pred(name, **arrays):
    np.savez(os.path.join(RES, "pred_" + name + ".npz"), **arrays)


def load_pred(name):
    path = os.path.join(RES, "pred_" + name + ".npz")
    if not os.path.exists(path):
        sys.exit("missing %s: run the stage that writes it first (e.g. --force classical,mlp,cnn,wavlm,text)" % path)
    return np.load(path, allow_pickle=True)


def check(cond, info=""):
    """Guard for a statement that the paper makes about a result; skipped in --smoke runs, whose tiny settings change results."""
    if not SMOKE and not cond:
        raise AssertionError(info)


# ----------------------------------------------------------------------------------------------------------- data
FEAT = os.path.join(CACHE, "features.npz")
if not os.path.exists(FEAT):   # needed even when results/ is complete: labels, races, clip lengths and the split come from it
    sys.exit("missing %s: run extract_features.py [cache_dir] first" % FEAT)
D = np.load(FEAT, allow_pickle=True)
keep = D["sure"] >= 1.0
MFCC, LOGMEL, TEXT = D["mfcc"][keep].astype(np.float32), D["logmel"][keep], D["text"][keep].astype(str)
XVEC, HID = D["xvec"][keep], D["hidden"][keep].astype(np.float32)
DRIVER, RACE, DUR, IDS = D["driver"][keep], D["race"][keep], D["sure"][keep], D["id"][keep]
CLASSES = np.array(sorted(set(DRIVER)))
Y = np.searchsorted(CLASSES, DRIVER)
SHORT = {"CARSAI01": "Sainz", "CHALEC01": "Leclerc", "DANRIC01": "Ricciardo", "GEORUS01": "Russell", "LANNOR01": "Norris",
         "LEWHAM01": "Hamilton", "MAXVER01": "Verstappen", "PIEGAS01": "Gasly", "SERPER01": "Perez", "VALBOT01": "Bottas"}
NAMES = [SHORT[c] for c in CLASSES]
# clips whose decoded audio (first 30 s) is digital silence: MFCC c0 sits at the log floor (about -1131; next lowest -1014)
SILENT = MFCC[:, 0] < -1100
i_rest, i_te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(MFCC, Y, RACE))
a_i, b_i = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED).split(MFCC[i_rest], Y[i_rest], RACE[i_rest]))
i_tr, i_va = i_rest[a_i], i_rest[b_i]
assert (len(i_tr), len(i_va), len(i_te)) == (2347, 646, 809), (len(i_tr), len(i_va), len(i_te))
assert not (set(RACE[i_tr]) & set(RACE[i_va])) and not (set(RACE[i_rest]) & set(RACE[i_te]))
K = len(CLASSES)
print("clips %d | train %d (%d races) | val %d (%d) | test %d (%d)" % (len(Y), len(i_tr), len(set(RACE[i_tr])), len(i_va),
      len(set(RACE[i_va])), len(i_te), len(set(RACE[i_te]))), flush=True)


def metrics(y, pred, score=None):
    out = {"macro_f1": float(f1_score(y, pred, average="macro")), "accuracy": float(accuracy_score(y, pred))}
    if score is not None:
        out["macro_auc"] = float(np.mean([roc_auc_score(y == k, score[:, k]) for k in range(K)]))
    return out


def fit_eval(make, X, prob=True):
    """Validation: fit on train, score validation. Test: refit on train+validation, score test."""
    res = {}
    for split, A, B in (("val", i_tr, i_va), ("test", i_rest, i_te)):
        m = make(); t0 = time.time(); m.fit(X[A], Y[A]); fit_s = time.time() - t0
        p = m.predict(X[B])
        s = m.predict_proba(X[B]) if (prob and hasattr(m, "predict_proba")) else m.decision_function(X[B])
        res[split] = dict(metrics(Y[B], p, s), fit_seconds=round(fit_s, 2))
        res[split + "_pred"], res[split + "_score"] = p, s
    return res


# ----------------------------------------------------------------------------------- 1. classical models on MFCC
N_TR = len(i_tr)
CLASSICAL = {
    "kNN": ("U2: k = 5, distance weights, standardized",
            lambda: Pipeline([("sc", StandardScaler()), ("m", KNeighborsClassifier(n_neighbors=5, weights="distance"))])),
    "Logistic regression": ("U3: L2, lambda = 0.001 (C = 0.426), balanced",
            lambda: Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(C=1.0 / (0.001 * N_TR), class_weight="balanced", max_iter=5000))])),
    "Decision tree": ("U4: entropy, depth 9, balanced",
            lambda: DecisionTreeClassifier(criterion="entropy", max_depth=9, class_weight="balanced", random_state=SEED)),
    "Random forest": ("U5: 200 trees, max_features 0.3",
            lambda: RandomForestClassifier(n_estimators=200, max_features=0.3, n_jobs=-1, random_state=SEED)),
    "Gradient boosting": ("U5: histogram GB, lr 0.1, 320 iterations",
            lambda: HistGradientBoostingClassifier(learning_rate=0.1, max_iter=320, early_stopping=False, random_state=SEED)),
    "Linear SVM": ("U6: C = 0.03, balanced",
            lambda: Pipeline([("sc", StandardScaler()), ("m", LinearSVC(C=0.03, class_weight="balanced", max_iter=20000, random_state=SEED))])),
    "RBF SVM": ("U6: C = 32, gamma = 0.01",
            lambda: Pipeline([("sc", StandardScaler()), ("m", SVC(kernel="rbf", C=32.0, gamma=0.01, probability=True, random_state=SEED))])),
}


def run_classical():
    out = {}
    for name, (setting, make) in CLASSICAL.items():
        r = fit_eval(make, MFCC)
        save_pred("mfcc_" + name.replace(" ", "_"), val_pred=r["val_pred"], val_score=r["val_score"], test_pred=r["test_pred"], test_score=r["test_score"])
        out[name] = {"setting": setting, "features": "MFCC (80)", "val": r["val"], "test": r["test"]}
        print("%-20s val %.4f | test %.4f" % (name, r["val"]["macro_f1"], r["test"]["macro_f1"]), flush=True)
    return out


R_CLASSICAL = stage("classical", run_classical)


# random vs race-grouped 5-fold CV of the RBF SVM on the training and validation races (why the split is race-grouped)
def run_leak():
    from sklearn.model_selection import StratifiedKFold, GroupKFold, cross_val_predict
    mk = lambda: Pipeline([("sc", StandardScaler()), ("m", SVC(kernel="rbf", C=32.0, gamma=0.01))])
    X, y = MFCC[i_rest], Y[i_rest]
    pr = cross_val_predict(mk(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    pg = cross_val_predict(mk(), X, y, cv=GroupKFold(5), groups=RACE[i_rest])
    return {"random": float(f1_score(y, pr, average="macro")), "grouped": float(f1_score(y, pg, average="macro"))}


R_LEAK = stage("leak", run_leak)


# ------------------------------------------------------------------------------------------- 2. MLPs on MFCC
class MLP(nn.Module):
    def __init__(self, d, k, hidden, dropout):
        super().__init__()
        layers, prev = [], d
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()] + ([nn.Dropout(dropout)] if dropout > 0 else [])
            prev = h
        self.net = nn.Sequential(*layers, nn.Linear(prev, k))

    def forward(self, x):
        return self.net(x)


def train_net(model, Xa, ya, Xv=None, yv=None, lr=1e-3, batch=64, max_epoch=200, patience=10, n_epoch=None, augment=None):
    """Adam + cross-entropy. With validation data: early stopping on validation loss, best weights restored.
    Without: train exactly n_epoch epochs (used for the train+validation refit)."""
    g = torch.Generator().manual_seed(SEED)
    dl = DataLoader(TensorDataset(Xa, ya), batch_size=batch, shuffle=True, generator=g)
    opt, ce = torch.optim.Adam(model.parameters(), lr=lr), nn.CrossEntropyLoss()
    best, wait, best_w, best_ep, hist = float("inf"), 0, None, 0, []
    for ep in range(n_epoch or max_epoch):
        model.train()
        for xb, yb in dl:
            if augment is not None:
                xb = augment(xb, g)
            opt.zero_grad(); loss = ce(model(xb), yb); loss.backward(); opt.step()
        if Xv is None:
            continue
        model.eval()
        with torch.no_grad():
            logit = torch.cat([model(Xv[i:i + 256]) for i in range(0, len(Xv), 256)])
        vl = F.cross_entropy(logit, yv).item()
        hist.append((ep + 1, vl, f1_score(yv.numpy(), logit.argmax(1).numpy(), average="macro")))
        if vl < best:
            best, wait, best_w, best_ep = vl, 0, copy.deepcopy(model.state_dict()), ep + 1
        else:
            wait += 1
            if wait >= patience:
                break
    if best_w is not None:
        model.load_state_dict(best_w)
    model.eval()
    return best_ep, hist


def net_scores(model, X):
    with torch.no_grad():
        return torch.cat([model(X[i:i + 256]).softmax(1) for i in range(0, len(X), 256)]).numpy()


def run_mlp():
    out = {}
    for name, hidden, src in (("MLP (128-64)", (128, 64), "U7"), ("MLP (256-128)", (256, 128), "U8")):
        sc = StandardScaler().fit(MFCC[i_tr])
        Za, Zv = (torch.tensor(sc.transform(MFCC[ii]).astype(np.float32)) for ii in (i_tr, i_va))
        set_seed(); m = MLP(80, K, hidden, 0.2); t0 = time.time()
        ep, _ = train_net(m, Za, torch.tensor(Y[i_tr]), Zv, torch.tensor(Y[i_va]))
        fit_val = time.time() - t0
        sv = net_scores(m, Zv)
        sc2 = StandardScaler().fit(MFCC[i_rest])
        Zr, Zt = (torch.tensor(sc2.transform(MFCC[ii]).astype(np.float32)) for ii in (i_rest, i_te))
        set_seed(); m2 = MLP(80, K, hidden, 0.2); t0 = time.time()
        train_net(m2, Zr, torch.tensor(Y[i_rest]), n_epoch=ep)
        fit_test = time.time() - t0
        st = net_scores(m2, Zt)
        save_pred("mlp_" + src, val_pred=sv.argmax(1), val_score=sv, test_pred=st.argmax(1), test_score=st)
        out[name] = {"setting": "%s: %s, dropout 0.2, Adam lr 0.001, batch 64, early stopping (best epoch %d)" % (src, "-".join(map(str, hidden)), ep),
                     "features": "MFCC (80)", "best_epoch": ep,
                     "val": dict(metrics(Y[i_va], sv.argmax(1), sv), fit_seconds=round(fit_val, 2)),
                     "test": dict(metrics(Y[i_te], st.argmax(1), st), fit_seconds=round(fit_test, 2))}
        print("%-14s val %.4f | test %.4f (epoch %d)" % (name, out[name]["val"]["macro_f1"], out[name]["test"]["macro_f1"], ep), flush=True)
    return out


R_MLP = stage("mlp", run_mlp)


# ------------------------------------------------------------------------------------------ 3. log-mel CNN (U8)
class SpecCNN(nn.Module):
    def __init__(self, k=10, dropout=0.3):
        super().__init__()
        blocks = []
        for a, b in [(1, 16), (16, 32), (32, 64)]:
            blocks += [nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*blocks, nn.AdaptiveAvgPool2d((4, 1)))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(64 * 4, k))

    def forward(self, x):
        return self.classifier(self.features(x))


def spec_augment(xb, g):
    xb = xb.clone()
    for i in range(len(xb)):
        t = int(torch.randint(0, 31, (1,), generator=g)); t0_ = int(torch.randint(0, xb.shape[3] - t + 1, (1,), generator=g))
        f = int(torch.randint(0, 9, (1,), generator=g)); f0_ = int(torch.randint(0, xb.shape[2] - f + 1, (1,), generator=g))
        xb[i, :, :, t0_:t0_ + t] = 0; xb[i, :, f0_:f0_ + f, :] = 0
    return xb


def run_cnn():
    def norm(A, B):
        mu = LOGMEL[A].astype(np.float32).mean(axis=(0, 2), keepdims=True)
        sd = LOGMEL[A].astype(np.float32).std(axis=(0, 2), keepdims=True) + 1e-6
        return [torch.tensor(((LOGMEL[ii].astype(np.float32) - mu) / sd)[:, None]) for ii in (A, B)]
    Ma, Mv = norm(i_tr, i_va)
    set_seed(); m = SpecCNN(K); t0 = time.time()
    ep, hist = train_net(m, Ma, torch.tensor(Y[i_tr]), Mv, torch.tensor(Y[i_va]), lr=3e-3, max_epoch=2 if SMOKE else 80, patience=12, augment=spec_augment)
    fit_val = time.time() - t0
    sv = net_scores(m, Mv)
    s_ckpt = net_scores(m, norm(i_tr, i_te)[1])   # diagnostic: the train-only, validation-selected checkpoint on test
    Mr, Mt = norm(i_rest, i_te)
    set_seed(); m2 = SpecCNN(K); t0 = time.time()
    train_net(m2, Mr, torch.tensor(Y[i_rest]), lr=3e-3, n_epoch=ep, augment=spec_augment)
    fit_test = time.time() - t0
    st = net_scores(m2, Mt)
    save_pred("cnn", val_pred=sv.argmax(1), val_score=sv, test_pred=st.argmax(1), test_score=st)
    out = {"Log-mel CNN": {"setting": "U8: 3 conv blocks (16/32/64), SpecAugment, Adam lr 0.003, early stopping (best epoch %d)" % ep,
                           "features": "log-mel 64x251 (first 8 s)", "best_epoch": ep,
                           "n_parameters": int(sum(p.numel() for p in m.parameters())),
                           "val": dict(metrics(Y[i_va], sv.argmax(1), sv), fit_seconds=round(fit_val, 2)),
                           "test": dict(metrics(Y[i_te], st.argmax(1), st), fit_seconds=round(fit_test, 2)),
                           "test_train_only_checkpoint": metrics(Y[i_te], s_ckpt.argmax(1), s_ckpt)},
           "history": hist}
    print("CNN val %.4f | test %.4f (epoch %d)" % (out["Log-mel CNN"]["val"]["macro_f1"], out["Log-mel CNN"]["test"]["macro_f1"], ep), flush=True)
    return out


R_CNN = stage("cnn", run_cnn)


# ------------------------------------------------------------------------------- 4. frozen WavLM + shallow classifier
REPS = {"x-vector": XVEC, **{"layer %d" % l: HID[:, l] for l in range(2 if SMOKE else HID.shape[1])}}


def lr_model(C):
    return Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(C=C, max_iter=3000, random_state=SEED))])


def _probe(rep, C):
    X = REPS[rep]
    m = lr_model(C).fit(X[i_tr], Y[i_tr])
    p = m.predict(X[i_va])
    return rep, C, float(f1_score(Y[i_va], p, average="macro")), float(accuracy_score(Y[i_va], p))


def run_wavlm():
    jobs = [(r, C) for r in REPS for C in (0.01, 0.1, 1.0)]
    # threads (not processes): worker processes would get 2 OpenBLAS threads each, which changes some validation F1 in the 3rd decimal
    rows = Parallel(n_jobs=6, prefer="threads")(delayed(_probe)(r, C) for r, C in jobs)
    probe = pd.DataFrame(rows, columns=["rep", "C", "val_f1", "val_acc"])
    best = probe.loc[probe["val_f1"].idxmax()]
    rep, C = best["rep"], float(best["C"])
    svm = []
    for Cs in (1, 4, 16, 64, 256, 1024, 4096):
        m = Pipeline([("sc", StandardScaler()), ("m", SVC(kernel="rbf", C=Cs, gamma="scale"))]).fit(REPS[rep][i_tr], Y[i_tr])
        svm.append((Cs, float(f1_score(Y[i_va], m.predict(REPS[rep][i_va]), average="macro"))))
    r = fit_eval(lambda: lr_model(C), REPS[rep])
    assert abs(r["val"]["macro_f1"] - float(best["val_f1"])) < 1e-9, (r["val"]["macro_f1"], float(best["val_f1"]))   # probe == refit
    save_pred("wavlm", val_pred=r["val_pred"], val_score=r["val_score"], test_pred=r["test_pred"], test_score=r["test_score"])
    print("WavLM %s C=%g val %.4f | test %.4f | best SVM %s" % (rep, C, r["val"]["macro_f1"], r["test"]["macro_f1"], max(svm, key=lambda s: s[1])), flush=True)
    return {"probe": probe.to_dict(orient="records"),
            "best_per_rep": {k: float(v) for k, v in probe.groupby("rep", sort=False)["val_f1"].max().items()},
            "svm_on_best": svm,
            "WavLM + LR": {"setting": "U10: frozen WavLM-Base-Plus-SV, %s time average, standardized, logistic regression C = %g" % (rep, C),
                           "features": "WavLM %s (768)" % rep if rep != "x-vector" else "WavLM x-vector (512)", "rep": rep, "C": C,
                           "val": r["val"], "test": r["test"]}}


R_WAVLM = stage("wavlm", run_wavlm)


# ----------------------------------------------------------------------------------------- 5. transcripts (U9)
NAME_VARIANTS = {  # correct spellings + speech-recognition variants found in the training transcripts (checked below)
    "LEWHAM01": ["lewis", "hamilton", "amiton", "hampton", "luce", "lucy", "liz", "louis"],
    "MAXVER01": ["max", "verstappen", "stappen"],
    "LANNOR01": ["lando", "norris", "orlando", "landon", "lano", "landor", "landau", "lander", "lana"],
    "CARSAI01": ["carlos", "carloss", "sainz", "science"],
    "CHALEC01": ["charles", "leclerc"],
    "GEORUS01": ["george", "russell", "rassel"],
    "VALBOT01": ["valtteri", "valtry", "valtries", "vantri", "valtra", "walter", "valkyrie", "bottas", "botas", "botass", "bortas"],
    "DANRIC01": ["daniel", "daniels", "danielle", "danny", "ricciardo", "ricardo", "richardo", "ricard", "vicciardo"],
    "SERPER01": ["sergio", "checo", "cheko", "ceco", "cecho", "ancheco", "anceco", "checker", "check out", "chekhov", "perez", "pérez"],
    "PIEGAS01": ["pierre", "gasly", "gastly"]}


def name_regex(words):
    return re.compile(r"\b(" + "|".join(sorted(words, key=len, reverse=True)) + r")\b", re.IGNORECASE)


CORRECT_NAMES = ["lewis", "hamilton", "max", "verstappen", "lando", "norris", "carlos", "sainz", "charles", "leclerc", "george",
                 "russell", "valtteri", "bottas", "daniel", "danny", "ricciardo", "sergio", "checo", "perez", "pérez", "pierre", "gasly"]
ALL_NAMES = name_regex({w for v in NAME_VARIANTS.values() for w in v})
TEXT_MASKED = np.array([ALL_NAMES.sub("<name>", s) for s in TEXT])
TEXT_NARROW = np.array([name_regex(CORRECT_NAMES).sub("<name>", s) for s in TEXT])
# the misspellings were collected from the training transcripts only: each one must occur in at least one of them
_missing = [w for v in NAME_VARIANTS.values() for w in v if w not in CORRECT_NAMES
            and not any(name_regex([w]).search(s) for s in TEXT[i_tr])]
assert not _missing, _missing


def tfidf_lr(C, cw):
    return Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=100000)),
                     ("clf", LogisticRegression(C=C, class_weight=cw, max_iter=3000, random_state=SEED))])


def grid_then_test(make_grid, X):
    rows = []
    for key, make in make_grid.items():
        m = make().fit(X[i_tr], Y[i_tr]); p = m.predict(X[i_va])
        rows.append((key, float(f1_score(Y[i_va], p, average="macro"))))
    key = max(rows, key=lambda r: r[1])[0]
    r = fit_eval(make_grid[key], X)
    return key, rows, r


def distilbert(texts_train, y_train, texts_eval, epochs=4, lr=5e-5, max_len=64, batch=16, model_name="distilbert-base-uncased"):
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    if SMOKE:
        texts_train, y_train, epochs = texts_train[:64], y_train[:64], 1
    set_seed()
    tok = AutoTokenizer.from_pretrained(model_name, revision=REVISIONS[model_name])
    m = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=K, revision=REVISIONS[model_name])
    enc = lambda t: tok(list(t), truncation=True, max_length=max_len, padding=True, return_tensors="pt")
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
    g = torch.Generator().manual_seed(SEED)
    yt = torch.tensor(y_train)
    t0 = time.time()
    for ep in range(epochs):
        m.train(); perm = torch.randperm(len(texts_train), generator=g)
        for i in range(0, len(texts_train), batch):
            b = perm[i:i + batch]
            opt.zero_grad(); out = m(**enc(texts_train[b.numpy()]), labels=yt[b]); out.loss.backward(); opt.step()
    fit_s = time.time() - t0
    m.eval(); P = []
    with torch.no_grad():
        for i in range(0, len(texts_eval), 64):
            P.append(m(**enc(texts_eval[i:i + 64])).logits.softmax(1))
    return torch.cat(P).numpy(), fit_s


def run_text():
    own = np.array([bool(name_regex(NAME_VARIANTS[d]).search(s)) for s, d in zip(TEXT, DRIVER)])
    anyn = np.array([bool(ALL_NAMES.search(s)) for s in TEXT])
    out = {"own_name_share": float(own.mean()), "any_name_share": float(anyn.mean()),
           "median_words": float(np.median([len(s.split()) for s in TEXT]))}
    grid = {(C, cw or "none"): (lambda C=C, cw=cw: tfidf_lr(C, cw)) for C in (1, 10, 100) for cw in (None, "balanced")}
    for tag, X in (("raw", TEXT), ("narrow mask", TEXT_NARROW), ("masked", TEXT_MASKED)):
        key, rows, r = grid_then_test(grid, X)
        out["TF-IDF + LR (%s)" % tag] = {"setting": "C = %g, class_weight %s" % key, "val": r["val"], "test": r["test"]}
        if tag == "masked":
            save_pred("tfidf", val_pred=r["val_pred"], val_score=r["val_score"], test_pred=r["test_pred"], test_score=r["test_score"])
            m = tfidf_lr(*[key[0], None if key[1] == "none" else key[1]]).fit(X[i_tr], Y[i_tr])
            voc, W = m.named_steps["tfidf"].get_feature_names_out(), m.named_steps["clf"].coef_
            out["top_words_masked"] = {SHORT[c]: list(voc[np.argsort(W[j])[::-1][:5]]) for j, c in enumerate(CLASSES)}
        print("TF-IDF %-11s val %.4f | test %.4f" % (tag, r["val"]["macro_f1"], r["test"]["macro_f1"]), flush=True)
    from sentence_transformers import SentenceTransformer
    t0 = time.time()
    mini = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    E = SentenceTransformer(mini, device="cpu", revision=REVISIONS[mini]).encode(
        list(TEXT_MASKED), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    emb_s = time.time() - t0
    grid = {(C, cw or "none"): (lambda C=C, cw=cw: LogisticRegression(C=C, class_weight=cw, max_iter=3000, random_state=SEED))
            for C in (1, 10, 100) for cw in (None, "balanced")}
    key, rows, r = grid_then_test(grid, E)
    out["MiniLM + LR (masked)"] = {"setting": "C = %g, class_weight %s" % key, "embedding_seconds": round(emb_s, 1), "val": r["val"], "test": r["test"]}
    print("MiniLM val %.4f | test %.4f" % (r["val"]["macro_f1"], r["test"]["macro_f1"]), flush=True)
    Pv, fit_v = distilbert(TEXT_MASKED[i_tr], Y[i_tr], TEXT_MASKED[i_va])
    Pt, fit_t = distilbert(TEXT_MASKED[i_rest], Y[i_rest], TEXT_MASKED[i_te])
    save_pred("distilbert", val_pred=Pv.argmax(1), val_score=Pv, test_pred=Pt.argmax(1), test_score=Pt)
    out["DistilBERT fine-tuned (masked)"] = {"setting": "distilbert-base-uncased, 4 epochs, lr 5e-5, max_len 64, batch 16",
                                             "val": dict(metrics(Y[i_va], Pv.argmax(1), Pv), fit_seconds=round(fit_v, 1)),
                                             "test": dict(metrics(Y[i_te], Pt.argmax(1), Pt), fit_seconds=round(fit_t, 1))}
    print("DistilBERT val %.4f | test %.4f" % (out["DistilBERT fine-tuned (masked)"]["val"]["macro_f1"],
                                               out["DistilBERT fine-tuned (masked)"]["test"]["macro_f1"]), flush=True)
    return out


R_TEXT = stage("text", run_text)


def run_text_words():
    """Largest TF-IDF coefficients of the selected raw-transcript model: how often is a driver's top word his own name?"""
    C, cw = re.match(r"C = (\S+), class_weight (\S+)", R_TEXT["TF-IDF + LR (raw)"]["setting"]).groups()
    m = tfidf_lr(float(C), None if cw == "none" else cw).fit(TEXT[i_tr], Y[i_tr])
    voc, W = m.named_steps["tfidf"].get_feature_names_out(), m.named_steps["clf"].coef_
    top = {SHORT[c]: list(voc[np.argsort(W[j])[::-1][:5]]) for j, c in enumerate(CLASSES)}
    own = sum(bool(name_regex(NAME_VARIANTS[c]).fullmatch(top[SHORT[c]][0])) for c in CLASSES)
    return {"top_words_raw": top, "own_name_top1": int(own)}


R_WORDS = stage("text_words", run_text_words)


# ----------------------------------------------------------------------------------------------- 6. late fusion
def run_fusion():
    out = {}
    # masked text with audio, and WavLM with each of the two best MFCC models (the RBF SVM and the 256-128 MLP)
    for name, a, b in (("RBF SVM (MFCC) + TF-IDF text", "mfcc_RBF_SVM", "tfidf"), ("WavLM + TF-IDF text", "wavlm", "tfidf"),
                       ("WavLM + RBF SVM (MFCC)", "wavlm", "mfcc_RBF_SVM"), ("WavLM + MLP (MFCC)", "wavlm", "mlp_U8")):
        A, B = load_pred(a), load_pred(b)
        curve = []
        for w in np.round(np.arange(0, 1.0001, 0.1), 1):
            p = ((1 - w) * A["val_score"] + w * B["val_score"]).argmax(1)
            curve.append((float(w), float(f1_score(Y[i_va], p, average="macro"))))
        w = max(curve, key=lambda c: c[1])[0]
        sv, st = (1 - w) * A["val_score"] + w * B["val_score"], (1 - w) * A["test_score"] + w * B["test_score"]
        save_pred("fusion_" + re.sub(r"\W+", "_", name), val_pred=sv.argmax(1), val_score=sv, test_pred=st.argmax(1), test_score=st)
        out[name] = {"setting": "probability average, weight of second model w = %.1f (chosen on validation)" % w, "w": w, "curve": curve,
                     "val": metrics(Y[i_va], sv.argmax(1), sv), "test": metrics(Y[i_te], st.argmax(1), st)}
        print("fusion %-28s w=%.1f val %.4f | test %.4f" % (name, w, out[name]["val"]["macro_f1"], out[name]["test"]["macro_f1"]), flush=True)
    return out


R_FUSION = stage("fusion", run_fusion)


# -------------------------------------------------------------------------------------------- 7. clustering (U10)
def run_clustering():
    year = np.array([int(r[:4]) for r in RACE])
    out = {}
    rep = R_WAVLM["WavLM + LR"]["rep"]
    for name, X in (("MFCC", MFCC), ("WavLM " + rep, REPS[rep])):
        sc = StandardScaler().fit(X[i_tr])
        Zv = PCA(50, random_state=SEED).fit(sc.transform(X[i_tr])).transform(sc.transform(X[i_va]))
        sweep = []
        for k in range(2, 16):
            lab = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(Zv)
            sweep.append({"k": k, "silhouette": float(silhouette_score(Zv, lab)), "ARI": float(adjusted_rand_score(Y[i_va], lab)),
                          "NMI": float(normalized_mutual_info_score(Y[i_va], lab))})
        ks = max(sweep, key=lambda s: s["silhouette"])["k"]
        lab_s = KMeans(n_clusters=ks, n_init=10, random_state=SEED).fit_predict(Zv)
        ward = AgglomerativeClustering(n_clusters=10, linkage="ward").fit_predict(Zv)
        dur, dur_bin = DUR[i_va], np.digitize(DUR[i_va], [4, 8, 16])
        out[name] = {"k_silhouette": ks, "sweep": sweep,
                     "ward_k10": {"ARI": float(adjusted_rand_score(Y[i_va], ward)), "NMI": float(normalized_mutual_info_score(Y[i_va], ward))},
                     "k_sil_vs": {"driver_ARI": float(adjusted_rand_score(Y[i_va], lab_s)), "race_ARI": float(adjusted_rand_score(RACE[i_va], lab_s)),
                                  "year_ARI": float(adjusted_rand_score(year[i_va], lab_s)), "duration_bin_ARI": float(adjusted_rand_score(dur_bin, lab_s)),
                                  "cluster_sizes": np.bincount(lab_s).tolist(),
                                  # ARI compares partitions; the clip length per cluster shows the association more directly
                                  "duration_median_by_cluster": [float(np.median(dur[lab_s == c])) for c in range(ks)],
                                  "n_ge16s_by_cluster": [int(((lab_s == c) & (dur >= 16)).sum()) for c in range(ks)],
                                  "n_lt4s_by_cluster": [int(((lab_s == c) & (dur < 4)).sum()) for c in range(ks)],
                                  "year_by_cluster": {str(int(c)): {str(int(yy)): int(v) for yy, v in col.items()}
                                                      for c, col in pd.crosstab(year[i_va], lab_s).to_dict().items()}}}
        print("cluster %-14s k_sil %d | ARI driver %.3f race %.3f year %.3f dur %.3f" % (name, ks, *[out[name]["k_sil_vs"][k] for k in
              ("driver_ARI", "race_ARI", "year_ARI", "duration_bin_ARI")]), flush=True)
    return out


R_CLUSTER = stage("clustering", run_clustering)


# --------------------------------------------------------------------------- 8. uncertainty and error analysis
TEAMS = json.load(open(os.path.join(ROOT, "teams_test_races.json"), encoding="utf-8"))   # driver -> team in each test race

MAIN = [("kNN", "mfcc_kNN"), ("Logistic regression", "mfcc_Logistic_regression"), ("Decision tree", "mfcc_Decision_tree"),
        ("Random forest", "mfcc_Random_forest"), ("Gradient boosting", "mfcc_Gradient_boosting"), ("Linear SVM", "mfcc_Linear_SVM"),
        ("RBF SVM", "mfcc_RBF_SVM"), ("MLP (128-64)", "mlp_U7"), ("MLP (256-128)", "mlp_U8"), ("Log-mel CNN", "cnn"), ("WavLM + LR", "wavlm"),
        ("WavLM + MLP fusion", "fusion_WavLM_MLP_MFCC_"), ("WavLM + SVM fusion", "fusion_WavLM_RBF_SVM_MFCC_")]
FUSION_OF = {"WavLM + MLP fusion": "WavLM + MLP (MFCC)", "WavLM + SVM fusion": "WavLM + RBF SVM (MFCC)"}
FINAL = "WavLM + SVM fusion"   # the candidate with the best validation macro-F1 (asserted in section 9)


def race_bootstrap(preds, B=2000):
    """Cluster bootstrap over the 14 test races: 95% interval of macro-F1 for each model and of paired differences."""
    rng = np.random.default_rng(SEED)
    races = np.unique(RACE[i_te]); idx = {r: np.where(RACE[i_te] == r)[0] for r in races}
    yt = Y[i_te]; samples = {k: [] for k in preds}
    for _ in range(B):
        ii = np.concatenate([idx[r] for r in rng.choice(races, len(races), replace=True)])
        for k, p in preds.items():
            samples[k].append(f1_score(yt[ii], p[ii], average="macro"))
    return {k: np.array(v) for k, v in samples.items()}


def teammate_share(pred):
    """Share of test errors that go to the driver's teammate in the same race, and the expected share for random wrong labels."""
    rows = []
    for t, p, r in zip(Y[i_te], pred, RACE[i_te]):
        if t == p:
            continue
        team = TEAMS[r]
        tt, tp = team[SHORT[CLASSES[t]]], team[SHORT[CLASSES[p]]]
        mates = sum(1 for d, tm in team.items() if d != SHORT[CLASSES[t]] and tm is not None and tm == tt)
        rows.append((tt == tp, mates / 9))
    h = np.array(rows, dtype=float)
    return int(len(h)), int(h[:, 0].sum()), float(h[:, 0].mean()), float(h[:, 1].mean())


def mate_class():
    """Class index of each test clip's teammate among the ten drivers in that race (-1 if there is none)."""
    out = np.full(len(i_te), -1)
    for i, (t, r) in enumerate(zip(Y[i_te], RACE[i_te])):
        team, me = TEAMS[r], SHORT[CLASSES[t]]
        mates = [d for d, tm in team.items() if d != me and tm is not None and tm == team[me]]
        if mates:
            out[i] = NAMES.index(mates[0])
    return out


def run_analysis():
    preds = {n: load_pred(f)["test_pred"] for n, f in MAIN}
    boot = race_bootstrap(preds)
    ci = {n: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for n, v in boot.items()}
    def paired(a, b):
        d = boot[a] - boot[b]
        return {"mean": float(d.mean()), "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], "p_le_0": float((d <= 0).mean())}
    out = {"ci": ci, "diff_vs_wavlm": {o: paired("WavLM + LR", o) for o in ("RBF SVM", "MLP (256-128)")},
           "diff_final": {o: paired(FINAL, o) for o in ("WavLM + LR", "RBF SVM")}}
    yt = Y[i_te]
    for n in ("RBF SVM", "WavLM + LR", FINAL):
        p = preds[n]
        out[n] = {"per_driver_f1": dict(zip(NAMES, f1_score(yt, p, average=None).round(4).tolist())),
                  "confusion": confusion_matrix(yt, p, labels=range(K)).tolist()}
        n_err, n_mate, share, chance = teammate_share(p)
        out[n]["teammate"] = {"errors": n_err, "to_teammate": n_mate, "share": share, "chance": chance}
        bins = np.digitize(DUR[i_te], [4, 8, 16]); lab = ["<4 s", "4-8 s", "8-16 s", ">=16 s"]
        out[n]["by_duration"] = {lab[b]: {"n": int((bins == b).sum()), "macro_f1": float(f1_score(yt[bins == b], p[bins == b], average="macro")),
                                          "accuracy": float(accuracy_score(yt[bins == b], p[bins == b]))} for b in range(4)}
        s, b = SILENT[i_te], bins == 0   # the silent test clips are all in the shortest bin (checked in section 9)
        out[n]["by_duration"]["<4 s, not silent"] = {"n": int((b & ~s).sum()), "macro_f1": float(f1_score(yt[b & ~s], p[b & ~s], average="macro"))}
        out[n]["silent_test"] = {"n": int(s.sum()), "correct": int((p[s] == yt[s]).sum()), "max_duration": float(DUR[i_te][s].max())}
        yr = np.array([int(r[:4]) for r in RACE[i_te]])
        out[n]["by_year"] = {int(y_): {"n": int((yr == y_).sum()), "accuracy": float(accuracy_score(yt[yr == y_], p[yr == y_]))} for y_ in sorted(set(yr))}
        print(n, "teammate", out[n]["teammate"], flush=True)
    # within-race permutation test for the teammate share, as in the interim report: the wrong predictions are shuffled
    # among the errors of each race and redrawn until every error stays an error (the errors per race stay fixed)
    mate = mate_class()
    for n in ("RBF SVM", "WavLM + LR", FINAL):
        rng = np.random.default_rng(SEED); p = preds[n]; err = np.where(p != yt)[0]
        obs = float((p[err] == mate[err]).mean()); assert abs(obs - out[n]["teammate"]["share"]) < 1e-12
        groups = [err[RACE[i_te][err] == r] for r in np.unique(RACE[i_te][err])]; perm = []
        for _ in range(2000):
            q = p.copy()
            for j in groups:
                pp = rng.permutation(p[j])
                while np.any(pp == yt[j]):
                    pp = rng.permutation(p[j])
                q[j] = pp
            perm.append(float((q[err] == mate[err]).mean()))
        perm = np.array(perm)
        out[n]["teammate"].update(perm_mean=float(perm.mean()), perm_p=float(((perm >= obs).sum() + 1) / (len(perm) + 1)), n_perm=len(perm))
    out["mate_clips"] = {"n": int((mate >= 0).sum()), **{n: int(((mate >= 0) & (preds[n] == yt)).sum()) for n in ("RBF SVM", "WavLM + LR", FINAL)}}
    # Ricciardo, the hardest driver: his 2018 clips (Red Bull Racing, teammate Verstappen) are all in the test races
    p, ric, ver = preds[FINAL], NAMES.index("Ricciardo"), NAMES.index("Verstappen")
    old, m = np.array([r.startswith("2018") for r in RACE[i_te]]), yt == ric
    rest18 = np.array([r.startswith("2018") for r in RACE[i_rest]])
    out["ricciardo_2018"] = {"to_verstappen": int((m & (p == ver)).sum()), "to_verstappen_2018": int((m & old & (p == ver)).sum()),
                             "n_2018": int((m & old).sum()), "correct_2018": int((m & old & (p == ric)).sum()),
                             "n_other": int((m & ~old).sum()), "correct_other": int((m & ~old & (p == ric)).sum()),
                             "trainval_2018_ricciardo": int((rest18 & (Y[i_rest] == ric)).sum()),
                             "trainval_2018_verstappen": int((rest18 & (Y[i_rest] == ver)).sum())}
    out["clip_duration_test"] = {"median": float(np.median(DUR[i_te]))}
    return out


R_ANALYSIS = stage("analysis", run_analysis)


# ------------------------------------------------------------------------------------- 9. figures, tables, numbers
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8, "axes.titlesize": 8,
                     "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 8, "ytick.labelsize": 8, "pdf.fonttype": 42})

ALL = {**R_CLASSICAL, **{k: v for k, v in R_MLP.items()}, "Log-mel CNN": R_CNN["Log-mel CNN"], "WavLM + LR": R_WAVLM["WavLM + LR"],
       **{n: {"features": "WavLM %s + MFCC" % R_WAVLM["WavLM + LR"]["rep"], "val": R_FUSION[f]["val"], "test": R_FUSION[f]["test"]}
          for n, f in FUSION_OF.items()}}
ALL = {n: r for n, r in ALL.items() if not n.startswith("_")}
# the final system is the candidate with the best validation macro-F1 among all single models and late fusions
cands = {**{n: r["val"]["macro_f1"] for n, r in ALL.items()}, **{n: r["val"]["macro_f1"] for n, r in R_FUSION.items() if not n.startswith("_")}}
check(max(cands, key=cands.get) in (FINAL, FUSION_OF[FINAL]), sorted(cands.items(), key=lambda c: -c[1])[:3])

# Fig. 1: WavLM layer probe
best_rep = R_WAVLM["best_per_rep"]
layers = sorted(int(k.split()[1]) for k in best_rep if k.startswith("layer"))
fig, ax = plt.subplots(figsize=(3.4, 2.45))
ax.plot(layers, [best_rep["layer %d" % l] for l in layers], "o-", color="#1f4e79", ms=3, label="WavLM layer (time average) + LR")
ax.axhline(best_rep["x-vector"], color="#c55a11", ls="-.", lw=1, label="WavLM x-vector + LR")
ax.axhline(R_CLASSICAL["RBF SVM"]["val"]["macro_f1"], color="gray", ls="--", lw=1, label="MFCC + RBF SVM")
ax.axhline(R_MLP["MLP (256-128)"]["val"]["macro_f1"], color="gray", ls=":", lw=1, label="MFCC + MLP (256–128)")
ax.set_xlabel("WavLM hidden state (0 = Transformer input)"); ax.set_ylabel("validation macro-F1"); ax.set_xticks(layers)
ax.grid(alpha=0.3); ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "layers.pdf"), metadata={"CreationDate": None}); plt.close(fig)

# Fig. 2: normalized test confusion matrix of the final (validation-selected) system
cm = np.array(R_ANALYSIS[FINAL]["confusion"], dtype=float); cmn = cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(3.4, 3.0))
im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
for i in range(K):
    for j in range(K):
        if cm[i, j] > 0:
            ax.text(j, i, "%d" % cm[i, j], ha="center", va="center", fontsize=7, color="white" if cmn[i, j] > 0.5 else "black")
ax.set_xticks(range(K)); ax.set_yticks(range(K)); ax.set_xticklabels(NAMES, rotation=60, ha="right"); ax.set_yticklabels(NAMES)
ax.set_xlabel("predicted driver"); ax.set_ylabel("true driver")
fig.colorbar(im, fraction=0.046, pad=0.03)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "confusion.pdf"), metadata={"CreationDate": None}); plt.close(fig)

# Fig. 3: per-driver test F1 of the RBF SVM on MFCC (the fusion partner), WavLM and the final fusion
fig, ax = plt.subplots(figsize=(3.4, 1.95))
x = np.arange(K)
for off, (n, col, lab) in zip((-0.27, 0, 0.27), (("RBF SVM", "#bfbfbf", "MFCC + RBF SVM"), ("WavLM + LR", "#6f9fd8", "WavLM + LR"),
                                                   (FINAL, "#1f4e79", "fusion (final)"))):
    ax.bar(x + off, [R_ANALYSIS[n]["per_driver_f1"][d] for d in NAMES], 0.27, color=col, label=lab)
ax.set_xticks(x); ax.set_xticklabels(NAMES, rotation=45, ha="right"); ax.set_ylabel("test F1"); ax.set_ylim(0, 1)
ax.set_yticks(np.arange(0, 1.01, 0.2))
ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0)); ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "per_driver.pdf"), metadata={"CreationDate": None}); plt.close(fig)


def f3(x):
    return "%.3f" % x


# Table: all methods
rows = []
order = [n for n, _ in MAIN]
DISPLAY = {"kNN": "$k$-NN", "MLP (128-64)": "MLP (128--64)", "MLP (256-128)": "MLP (256--128)",
           "WavLM + MLP fusion": "Fusion: WavLM + MLP (256--128)", "WavLM + SVM fusion": "Fusion: WavLM + RBF SVM (final)"}
best_val = max(ALL[n]["val"]["macro_f1"] for n in order)
for n in order:
    if n in FUSION_OF and order[order.index(n) - 1] not in FUSION_OF:
        rows.append("\\midrule")
    r = ALL[n]; lo, hi = R_ANALYSIS["ci"][n]
    v = f3(r["val"]["macro_f1"]); v = "\\textbf{%s}" % v if r["val"]["macro_f1"] == best_val else v
    rows.append("%s & %s & %s & %s {\\scriptsize[%s, %s]} & %s & %s \\\\" % (
        DISPLAY.get(n, n), r["features"].replace("x", "$\\times$") if "log-mel" in r["features"] else r["features"], v, f3(r["test"]["macro_f1"]),
        f3(lo), f3(hi), f3(r["test"]["accuracy"]), f3(r["test"].get("macro_auc", float("nan")))))
open(os.path.join(TAB, "main.tex"), "w", encoding="utf-8").write("\n".join(rows) + "\n")

# Table: transcripts and fusion
rows = []
for n in ("TF-IDF + LR (raw)", "TF-IDF + LR (narrow mask)", "TF-IDF + LR (masked)", "MiniLM + LR (masked)", "DistilBERT fine-tuned (masked)"):
    rows.append("%s & %s & %s \\\\" % (n.replace("(", "{\\scriptsize(").replace(")", ")}"), f3(R_TEXT[n]["val"]["macro_f1"]), f3(R_TEXT[n]["test"]["macro_f1"])))
rows.append("\\midrule")
SHORT_FUSION = {"RBF SVM (MFCC) + TF-IDF text": "SVM (MFCC) + text", "WavLM + TF-IDF text": "WavLM + text"}
for n, r in R_FUSION.items():
    if n.startswith("_") or n in FUSION_OF.values():   # the audio-only fusions are in Table II
        continue
    rows.append("Fusion: %s {\\scriptsize($w$ = %.1f)} & %s & %s \\\\" % (SHORT_FUSION[n], r["w"], f3(r["val"]["macro_f1"]), f3(r["test"]["macro_f1"])))
open(os.path.join(TAB, "text_fusion.tex"), "w", encoding="utf-8").write("\n".join(rows) + "\n")

# Table: data
cnt = pd.DataFrame({"driver": [SHORT[c] for c in DRIVER], "split": np.where(np.isin(np.arange(len(Y)), i_tr), "train",
                    np.where(np.isin(np.arange(len(Y)), i_va), "val", "test"))})
ct = pd.crosstab(cnt["driver"], cnt["split"])[["train", "val", "test"]]
ct["total"] = ct.sum(1); ct = ct.sort_values("total", ascending=False)
rows = ["%s & %d & %d & %d & %d \\\\" % (d, *r) for d, r in zip(ct.index, ct.values)]
rows.append("\\midrule")
rows.append("Total & %d & %d & %d & %d \\\\" % tuple(ct.sum().values))
rows.append("Races & %d & %d & %d & %d \\\\" % (len(set(RACE[i_tr])), len(set(RACE[i_va])), len(set(RACE[i_te])), len(set(RACE))))
open(os.path.join(TAB, "data.tex"), "w", encoding="utf-8").write("\n".join(rows) + "\n")

# Table: clustering
rows = []
for n, r in R_CLUSTER.items():
    if n.startswith("_"):
        continue
    sw = {s["k"]: s for s in r["sweep"]}; ks = r["k_silhouette"]
    rows.append("%s & %d & %s & %s & %s & %s & %s \\\\" % (n, ks, f3(sw[ks]["silhouette"]), f3(r["k_sil_vs"]["driver_ARI"]),
                f3(sw[10]["ARI"]), f3(sw[10]["NMI"]), f3(r["ward_k10"]["ARI"])))
open(os.path.join(TAB, "clustering.tex"), "w", encoding="utf-8").write("\n".join(rows) + "\n")

# numbers.tex: values cited in the text, always printed from the cached results and never typed by hand. The check()
# calls guard the main qualitative statements that the text makes about these results, so a re-run cannot silently contradict them.
N = {}
def put(k, v, fmt="%.3f"):
    N[k] = fmt % v if isinstance(v, float) else str(v)
WORD = {0: "Zero", 1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven", 8: "Eight", 9: "Nine", 10: "Ten", 11: "Eleven", 12: "Twelve"}
mf = lambda n, split="test": ALL[n][split]["macro_f1"]

# data
YEAR = np.array([int(r[:4]) for r in RACE]); cnt = pd.Series([SHORT[d] for d in DRIVER]).value_counts()
put("nSubset", "{:,}".format(len(D["id"])), "%s"); put("nDropped", int((~keep).sum()), "%d")
put("nClips", "{:,}".format(len(Y)), "%s"); put("nRaces", len(set(RACE)), "%d"); put("medDur", float(np.median(DUR)), "%.1f")
put("nTrain", "{:,}".format(len(i_tr)), "%s"); put("nVal", len(i_va), "%d"); put("nTest", len(i_te), "%d"); put("nTestRaces", len(set(RACE[i_te])), "%d")
put("nMaxDrv", int(cnt.max()), "%d"); put("maxDrv", cnt.idxmax(), "%s"); put("nMinDrv", int(cnt.min()), "%d"); put("minDrv", cnt.idxmin(), "%s")
put("imbRatio", float(cnt.max() / cnt.min()), "%.1f")
seasons = sorted(set(YEAR)); check(seasons == [2018, 2019, 2020, 2021, 2023, 2024, 2025], seasons)   # seven seasons, no 2022
put("nSeasons", WORD[len(seasons)].lower(), "%s")
check(len(set(RACE[YEAR == 2018])) == 3 and len(set(RACE[i_te][YEAR[i_te] == 2018])) == 2 and not (YEAR[i_va] == 2018).any())
put("trainClipsEighteen", int((YEAR[i_tr] == 2018).sum()), "%d"); put("testClipsEighteen", int((YEAR[i_te] == 2018).sum()), "%d")
put("testShareTwentyOne", 100 * float((YEAR[i_te] == 2021).mean()), "%.0f")
no_test = sorted(set(seasons) - set(YEAR[i_te]))   # seasons without a test race
check(no_test == [2020, 2023] and len(set(RACE[i_va][YEAR[i_va] == 2021])) == 1, no_test)   # 2021: one validation race
put("valShareNoTest", 100 * float(np.isin(YEAR[i_va], no_test).mean()), "%.0f")
check(np.ptp(MFCC[SILENT], axis=0).max() < 1e-3)   # the silent clips have identical MFCC statistics
check(R_ANALYSIS[FINAL]["silent_test"]["max_duration"] < 4)   # all silent test clips are shorter than 4 s
put("nSilent", int(SILENT.sum()), "%d"); put("nSilentTest", int(SILENT[i_te].sum()), "%d")
put("cvRandom", R_LEAK["random"]); put("cvGrouped", R_LEAK["grouped"])
check(R_LEAK["random"] > R_LEAK["grouped"])   # "a random split would let a model match clips of one race"

# audio methods
for key, n in (("Wav", "WavLM + LR"), ("Svm", "RBF SVM"), ("Mlp", "MLP (256-128)"), ("Gb", "Gradient boosting"), ("Cnn", "Log-mel CNN"),
               ("Knn", "kNN"), ("Tree", "Decision tree"), ("Lr", "Logistic regression"), ("MlpSmall", "MLP (128-64)"), ("Fin", FINAL)):
    put("val" + key, mf(n, "val")); put("test" + key, mf(n)); put("acc" + key, ALL[n]["test"]["accuracy"])
classical = list(CLASSICAL); mfcc_models = classical + ["MLP (128-64)", "MLP (256-128)"]; single = mfcc_models + ["Log-mel CNN", "WavLM + LR"]
check(max(classical, key=mf) == max(classical, key=lambda n: mf(n, "val")) == "RBF SVM")   # best classical learner on val and test
check(sorted(classical, key=mf)[-2] == "Gradient boosting" and min(single, key=mf) == "Decision tree")
check(max(mfcc_models, key=mf) == max(mfcc_models, key=lambda n: mf(n, "val")) == "MLP (256-128)")   # matches the SVM on val, slightly better on test
check(set(sorted(mfcc_models, key=mf)[-2:]) == set(sorted(mfcc_models, key=lambda n: mf(n, "val"))[-2:]) == {"RBF SVM", "MLP (256-128)"})   # "the two best MFCC models"
check(max(single, key=mf) == max(single, key=lambda n: mf(n, "val")) == "WavLM + LR")   # best single model
put("aucWav", ALL["WavLM + LR"]["test"]["macro_auc"]); put("aucSvm", ALL["RBF SVM"]["test"]["macro_auc"]); put("aucFin", ALL[FINAL]["test"]["macro_auc"])
maj = int(np.bincount(Y[i_rest]).argmax())   # majority-class baseline (train+validation), as in the interim report
put("majDrv", NAMES[maj], "%s"); put("testMaj", float(f1_score(Y[i_te], np.full(len(i_te), maj), average="macro")))
put("accMaj", float(accuracy_score(Y[i_te], np.full(len(i_te), maj))))
put("testCnnCkpt", R_CNN["Log-mel CNN"]["test_train_only_checkpoint"]["macro_f1"]); put("cnnEpoch", R_CNN["Log-mel CNN"]["best_epoch"], "%d")
put("cnnParamsK", R_CNN["Log-mel CNN"]["n_parameters"] / 1000, "%.0f")
check(abs(R_CNN["Log-mel CNN"]["test_train_only_checkpoint"]["macro_f1"] - mf("Log-mel CNN", "val")) < 0.03
      and mf("Log-mel CNN", "val") - mf("Log-mel CNN") > 0.1)   # checkpoint "close to its validation score"; only the refit drops
check(R_MLP["MLP (128-64)"]["best_epoch"] == R_MLP["MLP (256-128)"]["best_epoch"])   # one epoch count for both MLPs
put("mlpEpoch", R_MLP["MLP (256-128)"]["best_epoch"], "%d")
put("bestLayer", R_WAVLM["WavLM + LR"]["rep"].replace("layer ", ""), "%s"); put("wavC", R_WAVLM["WavLM + LR"]["C"], "%g")
put("xvecVal", best_rep["x-vector"])
for l in range(13):
    if "layer %d" % l in best_rep:
        put("layer" + WORD[l], best_rep["layer %d" % l])
check(R_WAVLM["WavLM + LR"]["rep"] == "layer 4" and min(best_rep["layer %d" % l] for l in (2, 3, 4, 5)) == best_rep["layer 2"])
check(best_rep["x-vector"] < min(mf("RBF SVM", "val"), mf("MLP (256-128)", "val")))   # below the two best MFCC models
Cs = [c for c, _ in R_WAVLM["svm_on_best"]]; best_svm = max(R_WAVLM["svm_on_best"], key=lambda s: s[1])
check(min(Cs) < best_svm[0] < max(Cs) and best_svm[1] < mf("WavLM + LR", "val"))   # interior optimum, below the linear model
put("svmLayerF", best_svm[1]); put("svmLayerC", best_svm[0], "%d"); put("svmLayerCmax", max(Cs), "%d")
obs_diff = lambda a, b: mf(a) - mf(b)   # observed test difference; the paired race bootstrap gives the interval and p
for key, a, b, d in (("Svm", "WavLM + LR", "RBF SVM", R_ANALYSIS["diff_vs_wavlm"]["RBF SVM"]),
                     ("Mlp", "WavLM + LR", "MLP (256-128)", R_ANALYSIS["diff_vs_wavlm"]["MLP (256-128)"]),
                     ("FinWav", FINAL, "WavLM + LR", R_ANALYSIS["diff_final"]["WavLM + LR"]),
                     ("FinSvm", FINAL, "RBF SVM", R_ANALYSIS["diff_final"]["RBF SVM"])):
    put("diff" + key, obs_diff(a, b)); put("diff" + key + "Lo", d["ci"][0]); put("diff" + key + "Hi", d["ci"][1]); put("pDiff" + key, d["p_le_0"], "%.3f")
for key, n in (("Wav", "WavLM + LR"), ("Svm", "RBF SVM"), ("Mlp", "MLP (256-128)"), ("Gb", "Gradient boosting"), ("Fin", FINAL),
               ("FusMlp", "WavLM + MLP fusion")):
    put("ciLo" + key, R_ANALYSIS["ci"][n][0]); put("ciHi" + key, R_ANALYSIS["ci"][n][1])

# transcripts and fusion
put("ownName", 100 * R_TEXT["own_name_share"], "%.1f"); put("anyName", 100 * R_TEXT["any_name_share"], "%.1f")
put("medWords", R_TEXT["median_words"], "%.0f"); put("ownTopRaw", WORD[R_WORDS["own_name_top1"]].lower(), "%s")
for key, n in (("Raw", "TF-IDF + LR (raw)"), ("Narrow", "TF-IDF + LR (narrow mask)"), ("Masked", "TF-IDF + LR (masked)"),
               ("Mini", "MiniLM + LR (masked)"), ("Bert", "DistilBERT fine-tuned (masked)")):
    put("val" + key, R_TEXT[n]["val"]["macro_f1"]); put("test" + key, R_TEXT[n]["test"]["macro_f1"])
    if key != "Bert":
        C_, cw_ = re.match(r"C = (\S+), class_weight (\S+)", R_TEXT[n]["setting"]).groups()
        put("set" + key, "$C=%s$, %s" % (C_, "balanced" if cw_ == "balanced" else "unweighted"), "%s")
tw = R_TEXT["top_words_masked"]
check("sebastian" in tw["Leclerc"] and "oscar" in tw["Norris"] and tw["Norris"][0] == "name"
      and all(any(w in ws for ws in tw.values()) for w in ("copy", "mate", "understood")), tw)   # examples named in the text
for key, n in (("A", "RBF SVM (MFCC) + TF-IDF text"), ("B", "WavLM + TF-IDF text"), ("C", "WavLM + RBF SVM (MFCC)"), ("D", "WavLM + MLP (MFCC)")):
    put("valFus" + key, R_FUSION[n]["val"]["macro_f1"]); put("testFus" + key, R_FUSION[n]["test"]["macro_f1"]); put("wFus" + key, R_FUSION[n]["w"], "%.1f")
tv, tt = (lambda n: R_TEXT[n]["val"]["macro_f1"]), (lambda n: R_TEXT[n]["test"]["macro_f1"])
check(tv("TF-IDF + LR (raw)") > tv("TF-IDF + LR (narrow mask)") > tv("TF-IDF + LR (masked)"))   # each mask lowers validation F1
check(abs(tt("TF-IDF + LR (narrow mask)") - tt("TF-IDF + LR (masked)")) < 0.01)   # "on test the two masks score about the same"
check(max(tv("MiniLM + LR (masked)"), tv("DistilBERT fine-tuned (masked)")) < tv("TF-IDF + LR (masked)"))   # "weaker still"
fus_t = lambda n: R_FUSION[n]["test"]["macro_f1"]
check(0 < fus_t("RBF SVM (MFCC) + TF-IDF text") - mf("RBF SVM") < 0.05 and 0 < fus_t("WavLM + TF-IDF text") - mf("WavLM + LR") < 0.05)
check(fus_t("WavLM + TF-IDF text") < mf(FINAL))   # text helps much less than fusing the two audio representations
check(min(mf(n, s) for n in FUSION_OF for s in ("val", "test")) > max(mf("WavLM + LR", s) for s in ("val", "test")))   # fusion helps
check(mf("WavLM + MLP fusion") > mf(FINAL))   # "the fusion with the MLP, which was not selected, scores higher on test"
check(abs(mf(FINAL, "val") - mf("WavLM + MLP fusion", "val")) < 0.005)   # "the two validation scores are almost tied"
P_txt = load_pred("tfidf")   # Table III: "the text probabilities are close to uniform, so even these w change few audio decisions"
check(max(P_txt[s + "_score"].max(1).mean() for s in ("val", "test")) < 2.5 / K)   # mean top probability < 0.25 (uniform: 0.1)
for n, a in (("RBF SVM (MFCC) + TF-IDF text", "mfcc_RBF_SVM"), ("WavLM + TF-IDF text", "wavlm")):
    A_, F_ = load_pred(a), load_pred("fusion_" + re.sub(r"\W+", "_", n))
    check(R_FUSION[n]["w"] >= 0.5 and all(np.mean(F_[s + "_pred"] != A_[s + "_pred"]) < 0.1 for s in ("val", "test")), n)

# clustering
for key, n in (("Mfcc", "MFCC"), ("Wav", "WavLM " + R_WAVLM["WavLM + LR"]["rep"])):
    r = R_CLUSTER[n]; sw = {s["k"]: s for s in r["sweep"]}; ks = r["k_silhouette"]
    put("kClu" + key, ks, "%d"); put("silClu" + key, sw[ks]["silhouette"]); put("ariKClu" + key, r["k_sil_vs"]["driver_ARI"])
    put("ariTenClu" + key, sw[10]["ARI"]); put("nmiTenClu" + key, sw[10]["NMI"]); put("wardClu" + key, r["ward_k10"]["ARI"])
    put("yearClu" + key, r["k_sil_vs"]["year_ARI"]); put("raceClu" + key, r["k_sil_vs"]["race_ARI"]); put("durClu" + key, r["k_sil_vs"]["duration_bin_ARI"])
    check(max(s["ARI"] for s in r["sweep"]) < 0.15 and r["ward_k10"]["ARI"] <= sw[10]["ARI"], n)   # clusters "do not follow the drivers"; "Ward linkage is no better"
kv = R_CLUSTER["WavLM " + R_WAVLM["WavLM + LR"]["rep"]]["k_sil_vs"]
big, small = int(np.argmax(kv["cluster_sizes"])), int(np.argmin(kv["cluster_sizes"]))
check(len(kv["cluster_sizes"]) == 2)   # "the two WavLM clusters"
put("cluLongBig", kv["n_ge16s_by_cluster"][big], "%d"); put("cluNLong", sum(kv["n_ge16s_by_cluster"]), "%d")
put("cluShortSmall", kv["n_lt4s_by_cluster"][small], "%d"); put("cluNShort", sum(kv["n_lt4s_by_cluster"]), "%d")
put("cluMedBig", kv["duration_median_by_cluster"][big], "%.1f"); put("cluMedSmall", kv["duration_median_by_cluster"][small], "%.1f")
put("cluSizeSmall", kv["cluster_sizes"][small], "%d")
check(kv["n_ge16s_by_cluster"][big] > 0.9 * sum(kv["n_ge16s_by_cluster"]) and kv["n_lt4s_by_cluster"][small] > 0.5 * sum(kv["n_lt4s_by_cluster"])
      and kv["cluster_sizes"][small] < 0.5 * sum(kv["cluster_sizes"]))   # "the two WavLM clusters follow clip length"
ybc = R_CLUSTER["MFCC"]["k_sil_vs"]["year_by_cluster"]
check(any(col.get("2023", 0) > 0.5 * sum(col.values()) for col in ybc.values()), ybc)   # "one cluster contains mostly 2023 clips"
check(R_CLUSTER["MFCC"]["k_sil_vs"]["year_ARI"] > R_CLUSTER["MFCC"]["k_sil_vs"]["driver_ARI"] and kv["duration_bin_ARI"] > kv["driver_ARI"])   # season and clip length, not the driver

# error analysis
for key, n in (("Svm", "RBF SVM"), ("Wav", "WavLM + LR"), ("Fin", FINAL)):
    t = R_ANALYSIS[n]["teammate"]
    put("mate" + key, 100 * t["share"], "%.1f"); put("mateN" + key, t["to_teammate"], "%d"); put("err" + key, t["errors"], "%d")
    put("chance" + key, 100 * t["chance"], "%.1f"); put("permMean" + key, 100 * t["perm_mean"], "%.1f")
    put("permP" + key, "$p<0.001$" if t["perm_p"] < 0.001 else "$p=%.3f$" % t["perm_p"], "%s")
    check(t["perm_p"] < 0.05 and t["share"] > t["perm_mean"] > t["chance"], (n, t))   # significant excess for all three systems
put("nPerm", "{:,}".format(R_ANALYSIS[FINAL]["teammate"]["n_perm"]), "%s")
put("nMateClips", R_ANALYSIS["mate_clips"]["n"], "%d"); put("mateOkFin", R_ANALYSIS["mate_clips"][FINAL], "%d")
rc = R_ANALYSIS["ricciardo_2018"]
check(rc["trainval_2018_ricciardo"] == 0 and rc["trainval_2018_verstappen"] > 0, rc)
for k, key in (("ricVer", "to_verstappen"), ("ricVerOld", "to_verstappen_2018"), ("ricOldN", "n_2018"), ("ricOldOk", "correct_2018"),
               ("ricNewN", "n_other"), ("ricNewOk", "correct_other"), ("verOldTrain", "trainval_2018_verstappen")):
    put(k, rc[key], "%d")
cm_ = np.array(R_ANALYSIS[FINAL]["confusion"]); off = cm_ - np.diag(np.diag(cm_))
check(off.max() == off[NAMES.index("Ricciardo"), NAMES.index("Verstappen")] == rc["to_verstappen"] and (off == off.max()).sum() == 1)
pdf = {n: R_ANALYSIS[n]["per_driver_f1"] for n in ("RBF SVM", "WavLM + LR", FINAL)}
gain = {d: pdf["WavLM + LR"][d] - pdf["RBF SVM"][d] for d in NAMES}
check([d for d in NAMES if gain[d] < 0] == ["Russell"] and set(sorted(gain, key=gain.get)[-2:]) == {"Perez", "Gasly"}, gain)
check(sum(pdf[FINAL][d] > max(pdf["RBF SVM"][d], pdf["WavLM + LR"][d]) for d in NAMES) == 8)   # fusion best for 8 drivers
check(set(sorted(NAMES, key=lambda d: pdf[FINAL][d])[:2]) == {"Ricciardo", "Russell"})   # the two hardest drivers
for key, n in (("Wav", "WavLM + LR"), ("Svm", "RBF SVM"), ("Fin", FINAL)):
    for bkey, b in (("Short", "<4 s"), ("Mid", "4-8 s"), ("Long", "8-16 s"), ("Vlong", ">=16 s"), ("ShortNoSil", "<4 s, not silent")):
        put("dur" + bkey + key, R_ANALYSIS[n]["by_duration"][b]["macro_f1"]); put("durN" + bkey, R_ANALYSIS[n]["by_duration"][b]["n"], "%d")
bd = lambda n, b: R_ANALYSIS[n]["by_duration"][b]["macro_f1"]
adv = [bd("WavLM + LR", b) - bd("RBF SVM", b) for b in ("<4 s", "4-8 s", "8-16 s", ">=16 s")]
check(adv[0] < 0 and all(a < b_ for a, b_ in zip(adv, adv[1:])), adv)   # WavLM's advantage grows with length, negative below 4 s
check(bd("RBF SVM", "<4 s, not silent") > bd("WavLM + LR", "<4 s, not silent"))   # the SVM keeps its short-clip advantage
check(bd("WavLM + LR", "<4 s") < bd(FINAL, "<4 s") < bd("RBF SVM", "<4 s")
      and bd(FINAL, "<4 s") - bd("WavLM + LR", "<4 s") > 0.5 * (bd("RBF SVM", "<4 s") - bd("WavLM + LR", "<4 s")))   # the fusion recovers most of it
check(R_ANALYSIS[FINAL]["teammate"]["errors"] < R_ANALYSIS["RBF SVM"]["teammate"]["errors"])
check(abs(R_ANALYSIS[FINAL]["teammate"]["share"] - R_ANALYSIS["RBF SVM"]["teammate"]["share"]) < 0.03)   # the share "stays": both kinds of error fall in about the same proportion
with open(os.path.join(BASE, "report", "numbers.tex"), "w", encoding="utf-8") as f:
    for k, v in N.items():
        f.write("\\newcommand{\\%s}{%s}\n" % (k, v))
print("figures, tables and numbers written", flush=True)
