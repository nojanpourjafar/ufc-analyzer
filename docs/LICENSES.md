# Licences

Checked 2026-12-19 from files in this checkout and the installed package metadata (`.venv/bin/pip show`, no network). Versions are the ones in `.venv` on that date.

## Pretrained pose models (the one pretrained exception)

A generic person and pose detector locates bodies and joints. It knows nothing about fighting; everything about fighting is trained here.

| Model | Files | Source | Licence | Check |
|---|---|---|---|---|
| RTMO-s (default) | `data/models/rtmo-s/` | official OpenMMLab release, `rtmo-s_8xb32-600e_body7-640x640-dac2bf74_20231211`, mmpose 1.2.0 export | Apache-2.0 (OpenMMLab's published licence for mmpose and its RTMO releases) | `end2end.onnx` sha256 `d0703d40d19f3921da51ae725402d5fdae4d2478c7442072d3101bd396f370d8`; the zip is 3da7ad88b209f9da8be87ba5c325610639af04de3b5c8a96649b98cd9e2848a2 |
| RTMO-m (tested, not default) | `data/models/rtmo-m/` | official OpenMMLab onnx_sdk zip, `rtmo-m_16xb16-600e_body7-640x640-39e78cc4_20231211`, mmpose 1.2.0 export | Apache-2.0, as above | `end2end.onnx` sha256 `750d872151ff4652f02c738efc3a547e112ce9b688fe920bc17f948e8c3afdac` |

What the files themselves show: each folder holds `deploy.json`, `detail.json`, `pipeline.json` and `end2end.onnx`, and `detail.json` names the mmpose 1.2.0 codebase and the checkpoint above. They contain **no licence text**, so the Apache-2.0 statement rests on the founder-approved download from OpenMMLab's official release and on upstream's published licence, not on a file here. RTMO-m was downloaded on 2026-12-18 from https://download.openmmlab.com/mmpose/v1/projects/rtmo/onnx_sdk/rtmo-m_16xb16-600e_body7-640x640-39e78cc4_20231211.zip; the sha256 above is the check for the file on disk. Weights are ignored by git (`*.onnx`) and not redistributed.

`data/mobilenet.onnx` (an ImageNet-trained classifier) is also on disk and ignored by git. The MobileNet loader has been deleted, a test fails if any code mentions it, and no fighting model may use it (see MODEL_CARD.md); its licence has not been checked, so it must not be redistributed or used.

`data/models/broadcast_templates.npz` is not a third-party model: it holds crops of the supplied broadcasts that the score-bug reader matches against. It is local footage under the Footage section below, ignored by git, and never published.

## Runtime

| Package | Licence |
|---|---|
| onnxruntime 1.32.0 (runs the pose models; approved from PyPI) | MIT (package metadata "MIT License") |

## Python dependencies (pyproject.toml, versions installed in `.venv`)

| Group | Package | Version | Licence |
|---|---|---|---|
| core | pandas | 3.1.2 | BSD-3-Clause |
| core | numpy | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| core | scipy | 1.18.1 | BSD-3-Clause (package text; classifier "BSD License"). Its wheels also bundle code under other licences, listed in its metadata |
| charts | matplotlib | 3.11.2 | Matplotlib licence (PSF-based, classifier "Python Software Foundation License"); its metadata lists the bundled fonts and colour maps under OFL-1.1, Bitstream-Charter, Apache-2.0 and others |
| vision | opencv-python-headless | 4.14.0.94 | Apache-2.0 for OpenCV (package metadata "Apache 2.0"); the packaging wrapper's own `LICENSE.txt` is MIT; the wheel bundles FFmpeg and other third-party libraries, listed in its `LICENSE-3RD-PARTY.txt` |
| vision | onnxruntime | 1.32.0 | MIT |
| clip | tokenizers | not installed | not checked |
| bench | torch, xgboost, catboost, lightgbm | not installed | not checked |
| dev | pytest | 9.2.0 | MIT |
| dev | ruff | 0.17.8 | MIT |

Installed transitive packages: python-dateutil 4.0.0 (BSD-3-Clause), tzdata 2026.6 (Apache-2.0), contourpy 1.4.0 (BSD-3-Clause), cycler 0.12.1 (BSD, matplotlib project), fonttools 4.69.1 (MIT), kiwisolver 1.5.1 (BSD), pillow 13.0.0 (MIT-CMU), pyparsing 3.3.3 (MIT), packaging 26.4 (Apache-2.0 OR BSD-2-Clause), flatbuffers 26.12.11 (Apache-2.0), protobuf 7.37.0 (BSD-3-Clause), joblib 1.6.0 and threadpoolctl 3.8.0 (BSD-3-Clause), cloudpickle 3.1.3 (BSD-3-Clause), narwhals 2.31.0 (MIT), iniconfig 2.3.1 and pluggy 1.7.0 (MIT), Pygments 2.21.0 (BSD-2-Clause), pip 26.0.1 (MIT).

## Footage

Fight video is supplied by the founder for private research. It stays local under the ignored `data/` folder and is never committed, uploaded or published. Frames and crops are treated the same way. The one exception is a single GIF published with the founder's explicit approval. Footage is not redistributed under any licence of ours.
