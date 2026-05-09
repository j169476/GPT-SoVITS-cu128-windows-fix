# Changes in This Maintenance Fork

This repository is an unofficial maintenance fork of
[RVC-Boss/GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS).

The original project is licensed under the MIT License. This fork keeps the
original license and attribution intact.

## Compatibility Updates

- Added support for running the bundled `runtime\python.exe` path through a
  CUDA 12.8 / PyTorch 2.8 environment for RTX 50-series GPUs.
- Added project-local WebUI dependency overlay support so Gradio can keep using
  compatible FastAPI, Starlette, Jinja2, Uvicorn, and AnyIO versions while
  PyTorch remains on CUDA 12.8.
- Improved Windows single-GPU training behavior by avoiding unnecessary
  distributed initialization for S1/GPT and S2/SoVITS training.
- Fixed S1 bucket sampling so single-GPU non-distributed training does not call
  `torch.distributed` before a process group exists.
- Improved path setup for training and dataset preparation scripts when started
  from WebUI subprocesses or direct command-line calls.
- Replaced one inference-time `librosa.load` path with `torchaudio` loading and
  resampling to avoid environment-specific Numba cache stalls.

## Privacy and Distribution Notes

- Personal voice datasets, training logs, generated outputs, temporary Gradio
  media, and fine-tuned `MyVoice` weights are intentionally ignored by Git.
- Pretrained model binaries, integrated runtime folders, and large packaged
  archives are not committed to this repository. Follow the upstream README or
  the original repository to download official pretrained models:
  <https://github.com/RVC-Boss/GPT-SoVITS>.
- This repository is intended to store source-level compatibility fixes, not to
  redistribute model checkpoints or personal voice data.
- This fork is not affiliated with or endorsed by the upstream GPT-SoVITS
  maintainers.
