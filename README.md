# Who Is on the Radio? Identifying Formula 1 Drivers from Team-Radio Clips

Code for the final project report of BIL 470 (Machine Learning, TOBB University of Economics and Technology, Fall 2026).
The task is closed-set driver identification: given a Formula 1 team-radio clip, predict which of the ten drivers with the
most clips it belongs to. Eleven audio methods (from k-NN on MFCC statistics to a frozen WavLM speaker model), transcript
models, late fusion and clustering are compared on one race-grouped split. The paper is `report/main.pdf`.

## Data
[F1 Team Radio Dataset](https://huggingface.co/datasets/MikCil/f1-team-radio) by Michele Ciletti (CC BY 4.0), pinned to
revision `a0b99e1a325d92d63b574541a24902a660a352ea`. Nothing needs to be downloaded by hand: `extract_features.py` streams
the needed parquet row groups from the Hugging Face Hub. The pre-trained models are pinned to Hub commits as well:

* `microsoft/wavlm-base-plus-sv` @ `feb593a6c23c1cc3d9510425c29b0a14d2b07b1e`
* `distilbert-base-uncased` @ `12040accade4e8a0f71eabdb258fecc2e7e948be`
* `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` @ `e8f8c211226b894fcb81acc59f3b34ba3efd5f42`

Subset and split:

* Subset: the 10 drivers with the most clips; two row groups per parquet file chosen with `numpy.random.default_rng(470)`
  (3,818 clips; each row group is a block of consecutive races); clips shorter than 1 s are dropped (3,802 clips,
  69 races). 46 of these clips are silent in their decoded part; they are kept, as in the weekly notebooks.
* Split: race-grouped `GroupShuffleSplit` (`random_state=470`): test = 20% of races, validation = 25% of the remaining
  races. Train 2,347 clips / 41 races, validation 646 / 14, test 809 / 14.

## Reproducing the paper
Python 3.14, CPU only (about 2 hours on a laptop CPU in total).

```bash
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # CPU build used for the paper (avoids the CUDA wheels on Linux)
pip install -r requirements.txt
python extract_features.py [cache_dir]   # ~70 min: MFCC, log-mel, transcripts, frozen WavLM features -> cache_dir/features.npz
python analysis.py [cache_dir]           # ~1 h without results/: every experiment -> results/, report/figures/, report/tables/, report/numbers.tex
cd report && tectonic main.tex           # or pdflatex/Overleaf with main.tex and the generated files
```

`cache_dir` (about 0.5 GB) defaults to `%LOCALAPPDATA%/bil470cache/final` on Windows. Where `LOCALAPPDATA` is not set
(Linux/macOS) it defaults to `./bil470cache/final` relative to the current directory, so run both scripts from the same
directory or pass the same `cache_dir`. Both scripts checkpoint their work, so an interrupted run resumes where it stopped.

`results/` ships the cached output of every stage of `analysis.py` (JSON results and `pred_*.npz` predictions), so a plain
`python analysis.py` only rebuilds the figures, tables and `report/numbers.tex` from it (it still reads the labels, races,
clip lengths and features from `cache_dir/features.npz`, so run `extract_features.py` first); delete `results/` to recompute
every experiment. `--force stage1,stage2` re-runs only the named stages (`classical`, `leak`, `mlp`, `cnn`, `wavlm`, `text`,
`text_words`, `fusion`, `clustering`, `analysis`), not the stages that depend on them: `fusion` reads the predictions of
`classical`, `mlp`, `wavlm` and `text`; `analysis` those of all audio models and the fusions; `text_words` uses the `text`
result and `clustering` the `wavlm` result. `--smoke` runs a fast end-to-end check with tiny settings into `smoke/`.

All tables come from `report/tables/` and the results quoted in the paper text from the macros in `report/numbers.tex`,
both written by `analysis.py`, which also asserts the main qualitative statements that the paper makes about these results.
Apart from the outcomes of the weekly model-selection searches (see the last paragraph), the only experimental values in
the paper that the scripts do not produce are quoted from our earlier reports and marked as such in the text: the week-2
k-NN comparison (k = 15, macro-F1 0.586) and the interim report's RBF SVM AUC (0.933).

## Protocol
Every choice (hyperparameters, WavLM layer, fusion partner and weight, number of clusters) is made on the validation races.
The selected model is then refit on train+validation (neural networks for the number of epochs chosen by early stopping
on validation) and evaluated once on the test races. Metric: macro-F1 over the 10 drivers; 95% intervals from a
race-level bootstrap. All seeds are 470. Because of floating-point summation order, results depend slightly on the
number of CPU threads, so both scripts fix them to the defaults of the 8-core, 12-thread CPU used for the paper: PyTorch
to 8 threads (`torch.set_num_threads(8)`) and OpenBLAS, which numpy and scipy use (e.g. in the logistic regressions), to 12
(`threadpool_limits(12, user_api="blas")`). Other thread counts change neural-network and logistic-regression results
(e.g. WavLM + LR) in the third decimal; on other CPU types the last digits may still differ.

## Files
| File | Purpose |
|---|---|
| `extract_features.py` | MFCC statistics (80), log-mel spectrogram (64x251), transcripts, WavLM x-vector and 13 hidden-state averages |
| `analysis.py` | classical models, MLPs, CNN, WavLM probe, transcript models with name masking, late fusion, clustering, bootstrap, error analysis, figures and tables |
| `results/` | cached output of every `analysis.py` stage (see above) |
| `teams_test_races.json` | team of each of the 10 drivers in each test race (for the teammate-confusion analysis) |
| `report/` | LaTeX source of the paper (IEEEtran); `numbers.tex`, `tables/` and `figures/` are generated |

The validation searches behind the settings of the seven classical models (U2-U6) and of the 256-128 MLP (U8) were run
in the weekly course notebooks, which are not part of this repository; their selected settings are hard-coded in
`analysis.py` and listed in Sections IV-B and V of the paper. All other selections (WavLM representation and C,
text-model C and class weights, fusion weights, number of clusters) are made by `analysis.py` on the validation races.
