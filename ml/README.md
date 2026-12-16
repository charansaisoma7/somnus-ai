# somnus (ML package)

Data loading, features, models, training and evaluation for SomnusAI.

```
somnus/
  constants.py        stage vocabulary, sampling rate, Sleep-EDF annotation map
  config.py           YAML configs, seeding, data-source resolution
  data/edf.py         EDF -> 30 s epochs (shared with the API; numpy/scipy/mne only)
  data/dataset.py     .npz storage, subject-level splitting
  data/synthetic.py   offline synthetic EEG generator
  features/bandpower.py  delta/theta/alpha/sigma/beta + Hjorth features
  eval/metrics.py     macro-F1, Cohen's kappa, per-class F1, confusion matrix
  eval/plots.py       report figures
  baseline.py         band-power + LightGBM / logistic regression
```

Install: `pip install -e "ml[train,dev]"` (core only, for inference: `pip install -e ml`).

Educational project. Not a medical device.
