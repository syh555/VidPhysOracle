<div align="center">

# VidPhysOracle

### Benchmarking Video World Models Against Physically Grounded Futures

**A simulation-grounded benchmark for evaluating physical prediction across rigid bodies, soft bodies, liquids, and gases.**

[Leaderboard](https://huggingface.co/spaces/VidPhysOracle/leaderboard) · [Dataset Overview](#dataset-overview) · [Evaluation](#reference-based-physical-evaluation) · [Release Status](#release-status)

</div>

![VidPhysOracle overview: hierarchical scene construction, cross-material simulation references, appearance transfer, and material-aware physical evaluation.](assets/overview.png)

## Overview

Video world models can generate visually convincing futures while predicting incorrect motion, deformation, or flow. **VidPhysOracle** makes the target future explicit: a physical simulator produces a reference rollout under controlled conditions, and a video model predicts a continuation from the corresponding initial observation.

We compare generated futures with these simulation references using material-specific measurements. The benchmark contains **960 source scenes across 12 scenario families**, together with **6,272 appearance-transferred videos** for selected scenarios. It supports reference-based evaluation and physics-aware model adaptation.

- **Cross-material coverage:** rigid-body motion and contact, soft-body deformation, liquid flow, and gas dynamics, including interactions between materials.
- **Controlled scene construction:** a three-layer domain-specific language separates object geometry and materials, scenario composition, and camera and lighting settings.
- **Material-aware evaluation:** geometry and point motion for rigid bodies, projected deformation for soft bodies, and spatial occupancy and temporal support changes for liquids and smoke.
- **Appearance diversity:** depth-controlled appearance transfer broadens visual variation for selected scenario families.

The evaluation measures agreement with a **specified simulated evolution**. A different continuation may be physically plausible while receiving a lower reference-agreement score.

## Release Status

This repository is being prepared for the public release. Resource links and runnable instructions will be added as the corresponding artifacts become available.

| Resource | Status |
| --- | --- |
| Leaderboard | [Hugging Face Space](https://huggingface.co/spaces/VidPhysOracle/leaderboard) |
| Project page | Source available in [`project-page/`](project-page/); public URL to be added |
| Paper / technical report | Public link to be added |
| Dataset | Download instructions to be added |
| Evaluation code and configurations | To be released |
| Model inference and submission instructions | To be released |

## Dataset Overview

VidPhysOracle covers four material categories, with three scenario families in each category. Raw simulation rollouts contain **48 frames at 24 fps**, rendered at **1920 × 1080**, for a nominal duration of **2 seconds**.

| Material | Scenario | Raw videos | Appearance-transferred videos |
| --- | --- | ---: | ---: |
| Rigid bodies | Falling objects | 128 | 1,024 |
| Rigid bodies | Rolling objects | 128 | 1,024 |
| Rigid bodies | Dominoes | 128 | 1,024 |
| Soft bodies | Falling objects on soft pad | 128 | 1,024 |
| Soft bodies | Gravity-draping flag | 128 | 896 |
| Soft bodies | Gravity-tightening rope | 128 | 1,024 |
| Liquids | Rigid objects in water tank | 32 | 0 |
| Liquids | Draining tank | 32 | 256 |
| Liquids | U connector | 32 | 0 |
| Gases | Smoke stack | 32 | 0 |
| Gases | Impact smoke dispersion | 32 | 0 |
| Gases | Flame heating | 32 | 0 |
| **Total** | **12 scenario families** | **960** | **6,272** |

These counts describe the dataset inventory; they do not specify a training/test split or the number of valid samples used in a particular evaluation.

### Simulation references and annotations

Simulation provides controlled reference futures and evaluation annotations. Solid and liquid scenes include camera-space normals, metric depth, and object-identity masks; gas scenes provide continuous opacity channels. Annotation availability and file formats will be documented with the dataset release.

Scene construction and quality control include initial-configuration validation and manual rollout inspection. Invalid configurations, interpenetration, poor visibility, and incorrect physical evolution are rejected.

### Depth-controlled appearance transfer

We use **Cosmos-Transfer2.5-2B** with depth conditioning to vary visual appearance while aiming to retain the source scene's structure and motion. Transfer was explored across scenario families, but quality varied. We retained transferred videos only for the scenarios listed above; the reported dataset contains no transferred gas videos.

Appearance transfer does not guarantee exact preservation of geometry or dynamics. The underlying simulation defines the physical reference.

## Reference-Based Physical Evaluation

A generated rollout is compared with its matching simulation reference using a fixed spatial mapping and frame-rate-based temporal correspondence. Per-frame registration and temporal warping are not fitted, so displacement and timing errors remain observable.

| Material | Main observables |
| --- | --- |
| Rigid bodies | Silhouette overlap, foreground geometry, centroid displacement, and surface-point motion |
| Soft bodies | Region and boundary agreement, projected deformation response, and visible presence/component consistency |
| Liquids | Spatial occupancy, boundary agreement, and temporal support changes |
| Gases / smoke | Opacity-derived reference support, coarse occupancy, and temporal support changes |

The material scores summarize complementary measurements of reference agreement. Segmentation, tracking, visibility, and temporal sampling affect these measurements; valid-sample counts and observation coverage should be considered alongside scores. Image-space measurements do not directly recover material strain, physical density, or every governing physical law.

Evaluation commands, dependencies, input/output formats, score definitions, and the configurations used for reported results will accompany the code release.

## Evaluated Models

The manuscript evaluates seven open-weight video generation and world models:

- Wan2.2-TI2V-5B
- Cosmos-Predict2.5-2B
- Cosmos3-Edge
- HunyuanVideo-1.5
- CogVideoX1.5-5B-I2V
- Wan2.1-I2V-14B
- Wan2.2-I2V-A14B

Models receive the same initial images and prompts for matching benchmark instances, while using their respective official inference implementations and native inference settings. See the [leaderboard](https://huggingface.co/spaces/VidPhysOracle/leaderboard) for results. Reproduction configurations and submission instructions will be added with the evaluation release.

## Data Access

The full video dataset will be distributed through Hugging Face. This GitHub repository will host code, documentation, configurations, and lightweight examples.

The dataset link, directory schema, reference/appearance-variant mapping, and download instructions will be added here when published.

## Citation

The paper is titled **“VidPhysOracle: Benchmarking Video World Models Against Physically Grounded Futures.”** An official BibTeX entry will be added when the public paper metadata is available.

## License

Code and dataset licensing information will be provided with their respective releases. Third-party models, libraries, and assets remain subject to their own licenses.
