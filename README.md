# ImageGuard 4

A desktop tool for checking a still image for signs of AI generation. Drop or paste a photo into a local browser window, inspect the model score and save a JSON report. The photo stays on the computer.

**Python · PyTorch · Flask · Vision Transformer · CPU inference**

## Run on Windows

1. Download **ImageGuard_4.zip** from the [v4.0.0 release](https://github.com/Deepak-code-beep/imageguard/releases/tag/v4.0.0). This package includes the trained model. The automatic GitHub source archives omit the weights.
2. Extract everything into a fresh folder and double-click **Start_IMAGEGUARD.cmd**. First launch needs internet access for Python dependencies. The launcher checks for 64-bit Python 3.11 or 3.12 and can install Python 3.11 with WinGet.
3. In the local browser window, choose a JPG, PNG or WebP image. Close the session with Ctrl+C in the console.

[Setup guide](START_IMAGEGUARD.md) · [Evaluation report](RESEARCH_REPORT.md) · [Research reproduction](REPRODUCTION.md) · [Model attribution](models/NOTICE.txt)

## What the results mean

ImageGuard uses a ViT-S/16 encoder and a calibrated binary classification head. It reads the pixels of a central crop. A score below 0.25 yields **Likely real** and a score above 0.75 yields **Likely AI-generated**. The middle range returns **Inconclusive**. Very small and almost uniform images also receive an inconclusive result.

The score cannot establish authorship or authenticity. Cropping, screenshots, compression, digital art and unfamiliar generators can change the outcome. Avoid using an automated verdict as sole evidence against a person.

## Evaluation

The frozen checkpoint was evaluated on a balanced sample of 800 OpenFake images. These numbers describe that sample only.

| Sample | Correct at a fixed 0.50 threshold | Accuracy |
| --- | ---: | ---: |
| Core | 374 / 400 | 93.50% |
| Reddit | 340 / 400 | 85.00% |
| Combined | 714 / 800 | 89.25% |

Applying the app's score thresholds would give **672 decisions and 128 inconclusive results**. Of those 672 decisions, 634 were correct (94.35%). The fixed-threshold evaluation includes every image. See the [per-image scores](results/final_holdout.csv) and [summary](results/final_holdout.json).

## Developer setup

From a clone, copy `models/imageguard.pth` from the desktop release into the same relative path. The application checks its SHA-256 digest against the [evaluation record](results/metrics.json) before loading. Use a clean Python 3.11 or 3.12 environment.

```sh
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-desktop.txt pytest
python -m pytest tests -q
python launch.py
```

| File | Role |
| --- | --- |
| [detector.py](detector.py) | Pixel preprocessing and inference |
| [app.py](app.py) | Input validation, local API and decision thresholds |
| [launch.py](launch.py) | Loopback server and startup self-test |
| [training](training/) | Feature extraction, classifier fitting and holdout evaluation |
| [tests](tests/) | Interface, input handling, model and evaluation checks |

## Attribution and scope

This AI-assisted academic project adapts the Thermostatic detector built on Community Forensics. The upstream licenses and notices are in [models](models/). Raw research datasets are excluded. Review source-specific dataset terms before reuse.
