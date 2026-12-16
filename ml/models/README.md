# Exported models

| File | Purpose |
| --- | --- |
| `somnus.onnx` | Inference model used by the API (ONNX Runtime, CPU). Input `eeg` float32 `(batch, L, 3000)`, output `logits` `(batch, L, 5)` |
| `somnus.torchscript.pt` | Same weights as TorchScript, for PyTorch-only consumers |
| `model.json` | Metadata: L, stride, sampling rate, band-pass, normalisation, stage names, test metrics, SHA-256 of each file, export parity checks |

Regenerate with `python -m somnus.export` after `python -m somnus.ablation`.
The exporter checks that ONNX and TorchScript outputs match PyTorch to within
1e-3 and times a full 8-hour night through ONNX Runtime.

See [docs/model_card.md](../../docs/model_card.md) before using these weights.
Not a medical device.
