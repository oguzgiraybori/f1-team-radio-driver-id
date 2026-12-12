"""Step 1 of the final-report pipeline: extract every feature used in the paper from the raw dataset.

Data: Hugging Face MikCil/f1-team-radio at the pinned revision a0b99e1 (CC BY 4.0). The 10 drivers with the most clips
are kept, and from each of the five parquet files two row groups are chosen with numpy default_rng(470). This is the
same 3,818-clip subset used in every weekly notebook (U2-U10); clips shorter than 1 s are dropped later (3,802 remain).

Per clip (audio decoded at 16 kHz, first 30 s):
  * mfcc   : mean and standard deviation over time of 40 MFCCs (80 values)                       [U2-U8, U10]
  * logmel : 64-band log-mel spectrogram of the first 8 s, zero padded, hop 512 (64 x 251)        [U8 CNN]
  * text   : the dataset's English transcription                                                  [U9]
  * xvec / hidden : frozen microsoft/wavlm-base-plus-sv (pinned Hub commit) -> x-vector (512) and the time
                    average of all 13 hidden states (Transformer input + 12 layer outputs, 13 x 768);
                    zeros for clips < 1 s (the x-vector head needs a few frames, and these clips are
                    dropped anyway)                                                                 [U10]

Row groups are downloaded first with retries, and results are checkpointed per row group, so an interrupted run
resumes where it stopped. Output: <cache>/features.npz
Usage: python extract_features.py [cache_dir]      (CPU: about 70 minutes, almost all of it WavLM)
"""
import io, os, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch, librosa, pyarrow.parquet as pq
from threadpoolctl import threadpool_limits
from huggingface_hub import HfFileSystem
from transformers import AutoFeatureExtractor, WavLMForXVector

torch.set_num_threads(8)   # the thread count used for the paper (PyTorch's default on its 8-core CPU); see analysis.py
threadpool_limits(12, user_api="blas")   # OpenBLAS (used by librosa's MFCC) too: its default on that 12-thread CPU
SEED = 470
REV = "a0b99e1a325d92d63b574541a24902a660a352ea"
WAVLM, WAVLM_REV = "microsoft/wavlm-base-plus-sv", "feb593a6c23c1cc3d9510425c29b0a14d2b07b1e"
SR, N_MFCC, N_MEL, HOP, SEC_MEL = 16000, 40, 64, 512, 8
CACHE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ.get("LOCALAPPDATA", "."), "bil470cache", "final")
PARTS = os.path.join(CACHE, "parts")
os.makedirs(PARTS, exist_ok=True)


def retry(f, tries=10, wait=30):
    """Run a network call, retrying after short outages."""
    for i in range(tries):
        try:
            return f()
        except Exception as e:
            if i == tries - 1:
                raise
            print("network error (%s), retrying in %d s" % (type(e).__name__, wait), flush=True)
            time.sleep(wait)


fs = HfFileSystem()
FILES = ["datasets/MikCil/f1-team-radio@%s/data/train-%05d-of-00005.parquet" % (REV, i) for i in range(5)]
meta = pd.concat([retry(lambda p=p: pq.read_table(fs.open(p), columns=["driver_id"]).to_pandas()) for p in FILES], ignore_index=True)
TOP10 = meta["driver_id"].value_counts().index[:10].tolist()
rng = np.random.default_rng(SEED)
RGS = [sorted(rng.choice(5, size=2, replace=False).tolist()) for _ in FILES]
print("all clips: %d | drivers: %s | row groups: %s" % (len(meta), TOP10, RGS), flush=True)

fe = retry(lambda: AutoFeatureExtractor.from_pretrained(WAVLM, revision=WAVLM_REV))
wavlm = retry(lambda: WavLMForXVector.from_pretrained(WAVLM, revision=WAVLM_REV)).eval()


def features(mp3):
    y, sr = librosa.load(io.BytesIO(mp3), sr=SR, duration=30)
    m = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    y8 = np.zeros(SEC_MEL * sr, dtype=np.float32)
    y8[:min(len(y), SEC_MEL * sr)] = y[:SEC_MEL * sr]
    mel = librosa.power_to_db(librosa.feature.melspectrogram(y=y8, sr=sr, n_fft=1024, hop_length=HOP, n_mels=N_MEL), ref=1.0, top_db=None)
    if len(y) < sr:
        xv, hid = np.zeros(512, np.float32), np.zeros((13, 768), np.float16)
    else:
        with torch.inference_mode():
            out = wavlm(**fe(y, sampling_rate=sr, return_tensors="pt"), output_hidden_states=True)
        xv = out.embeddings[0].numpy().astype(np.float32)
        hid = torch.stack([h[0].mean(0) for h in out.hidden_states]).numpy().astype(np.float16)
    return np.r_[m.mean(axis=1), m.std(axis=1)], mel.astype(np.float16), xv, hid, len(y) / sr


KEYS = ["id", "driver", "race", "sure", "text", "mfcc", "logmel", "xvec", "hidden"]
t0 = time.time()
for fi, (p, rgs) in enumerate(zip(FILES, RGS)):
    for rg in rgs:
        part = os.path.join(PARTS, "f%d_rg%d.npz" % (fi, rg))
        if os.path.exists(part):
            continue
        cols = ["id", "driver_id", "race_id", "audio", "transcription"]
        df = retry(lambda p=p, rg=rg: pq.ParquetFile(fs.open(p)).read_row_group(int(rg), columns=cols).to_pandas())
        df = df[df["driver_id"].isin(TOP10)]
        rec = {k: [] for k in KEYS}
        for _, r in df.iterrows():
            mf, mel, xv, hid, dur = features(r["audio"]["bytes"])
            for k, v in zip(KEYS, [r["id"], r["driver_id"], r["race_id"], dur,
                                   r["transcription"] if isinstance(r["transcription"], str) else "", mf, mel, xv, hid]):
                rec[k].append(v)
        np.savez(part, **{k: np.array(v) if k in ("id", "driver", "race", "sure", "text") else np.stack(v) for k, v in rec.items()})
        print("file %d row group %d: %d clips | %.0f s" % (fi, rg, len(rec["id"]), time.time() - t0), flush=True)

parts = [np.load(os.path.join(PARTS, "f%d_rg%d.npz" % (fi, rg)), allow_pickle=True) for fi, rgs in enumerate(RGS) for rg in rgs]
out = {k: np.concatenate([q[k] for q in parts]) for k in KEYS}
np.savez(os.path.join(CACHE, "features.npz"), **out)
print("saved %s | clips %d | total %.0f s" % (os.path.join(CACHE, "features.npz"), len(out["id"]), time.time() - t0), flush=True)
