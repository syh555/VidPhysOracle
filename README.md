<div align="center">

# VidPhysOracle

### Benchmarking Video World Models Against Physically Grounded Futures

[Overview](#overview) · [Result](#result) · [Usage](#usage) · [Leaderboard](https://huggingface.co/spaces/VidPhysOracle/leaderboard)

</div>

## Overview

![VidPhysOracle overview: hierarchical scene construction, cross-material simulation references, appearance transfer, and material-aware physical evaluation.](assets/overview.png)

Video world models can generate visually convincing futures while predicting incorrect motion, deformation, or flow. **VidPhysOracle** makes the target future explicit: a physical simulator produces a reference rollout under controlled conditions, and a video model predicts a continuation from the corresponding initial observation.

We compare generated futures with these simulation references using material-specific measurements. The benchmark contains **960 source scenes across 12 scenario families**, together with **6,272 appearance-transferred videos** for selected scenarios. It supports reference-based evaluation and physics-aware model adaptation.

- **Cross-material coverage:** rigid-body motion and contact, soft-body deformation, liquid flow, and gas dynamics, including interactions between materials.
- **Controlled scene construction:** a three-layer domain-specific language separates object geometry and materials, scenario composition, and camera and lighting settings.
- **Material-aware evaluation:** geometry and point motion for rigid bodies, projected deformation for soft bodies, and spatial occupancy and temporal support changes for liquids and smoke.
- **Appearance diversity:** depth-controlled appearance transfer broadens visual variation for selected scenario families.

The evaluation measures agreement with a **specified simulated evolution**. A different continuation may be physically plausible while receiving a lower reference-agreement score.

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

**Simulation references and annotations.**

Simulation provides controlled reference futures and evaluation annotations. Solid and liquid scenes include camera-space normals, metric depth, and object-identity masks; gas scenes provide continuous opacity channels. Annotation availability and file formats will be documented with the dataset release.

Scene construction and quality control include initial-configuration validation and manual rollout inspection. Invalid configurations, interpenetration, poor visibility, and incorrect physical evolution are rejected.

**Depth-controlled appearance transfer.**

We use **Cosmos-Transfer2.5-2B** with depth conditioning to vary visual appearance while aiming to retain the source scene's structure and motion. Transfer was explored across scenario families, but quality varied. We retained transferred videos only for the scenarios listed above; the reported dataset contains no transferred gas videos.

Appearance transfer does not guarantee exact preservation of geometry or dynamics. The underlying simulation defines the physical reference.

## Result

The manuscript evaluates seven open-weight video generation and world models:

- Wan2.2-TI2V-5B
- Cosmos-Predict2.5-2B
- Cosmos3-Edge
- HunyuanVideo-1.5
- CogVideoX1.5-5B-I2V
- Wan2.1-I2V-14B
- Wan2.2-I2V-A14B

Models receive the same initial images and prompts for matching benchmark instances, while using their respective official inference implementations and native inference settings. See the [leaderboard](https://huggingface.co/spaces/VidPhysOracle/leaderboard) for results. Reproduction configurations and submission instructions will be added as they become available.

## Usage

The benchmark workflow takes a model from a shared initial observation to a reference-based assessment of its predicted future:

```text
Benchmark instance
(initial image + scenario prompt + simulation reference)
        │
        ▼
Video generation with your model
        │
        ▼
Predicted video + inference settings
        │
        ▼
Observation preparation and reference alignment
        │
        ▼
Per-instance physical metrics
        │
        ▼
Per-scenario / per-material summaries → Model evaluation report
```

### 1. Select benchmark data

The [`data/`](data/) directory provides one example from each of the twelve scenario families. Use the [manifest](data/manifest.json) to locate the reference video and paired appearance variant, and read the [sample inventory](data/README.md) for annotation availability.

For each instance, retain:

- **Initial observation:** the first frame of the reference video or its corresponding RGB frame.
- **Scenario prompt:** the text description supplied for that evaluation instance.
- **Simulation reference:** the rollout and material-specific annotations used for scoring.
- **Instance identity:** a stable sample ID linking the input, prediction, reference, and results.

The current examples contain source videos and available annotations, but do not include an official inference-prompt manifest or evaluation split. Use a documented prompt for local experiments; reproducing the reported benchmark requires the official prompts and sample selection, which will be added with the full release. The dataset download link will also be added when published.

Appearance-transfer videos illustrate visual variants. They are not benchmark model predictions. Evaluating appearance-conditioned inputs additionally requires an explicit mapping to compatible references and annotations. Seven examples include retained transfer videos. Water tank, U connector, and the three gas scenarios contain raw data only; gas examples include per-object opacity annotations.

### 2. Generate video predictions

Use the [seven-model generation guide](docs/generation.md). A demonstration manifest is provided at [`manifests/generation.examples.json`](manifests/generation.examples.json); it is not the official paper evaluation split.

Run your model's image-to-video inference using the initial observation and scenario prompt. Use the same inputs across models for each instance, and record the model version, seed, resolution, frame rate, duration, sampling steps, and guidance settings.

Save each prediction under its sample ID, for example:

```text
predictions/
└── MODEL_KEY/
    └── SAMPLE_ID/
        ├── conditioning.png
        ├── generated.mp4
        └── generation_metadata.json
```

The generation scripts write this layout by default. Pass the actual generated video and reference paths to worldModelMetric or its evaluation manifests. Standard generation entry points for all seven models are provided in [`scripts/generation/`](scripts/generation/). They share one manifest and output contract; see the [generation protocol](docs/generation.md) for environments, checkpoint layouts, presets, and commands.

Preserve the predicted motion and timing when saving videos. Record whether frame 0 is included and ensure the output covers the required reference duration. Do not splice raw frames into predictions, change playback speed, or register frames to improve agreement. The source examples have 48 frames at 24 fps; the evaluator handles differing prediction frame rates according to its alignment protocol.

### 3. Prepare evaluation inputs

Pair each predicted video with the matching simulation instance. Prepare candidate masks and, where required, tracks or depth using the **[worldModelMetric input guide](https://github.com/DacianShaw/worldModelMetric#repository-and-input-layout)**.

Check object identities, observation coverage, temporal sampling, and reference compatibility before scoring. The supplied renderer masks need reviewed actor semantics. Full rigid scoring requires compatible 3D reference information; the bundled rigid example supports mask evaluation rather than the ATE-dependent total. Gas references include per-object opacity channels; interpret them using the evaluator’s smoke input contract.

### 4. Evaluate generated videos

Use **[worldModelMetric](https://github.com/DacianShaw/worldModelMetric)** for environment/model configuration and evaluation. Its tutorials are the source of installation and command instructions:

- [Environment installation and model dependencies](https://github.com/DacianShaw/worldModelMetric#install-and-test)
- [Single-instance evaluation](https://github.com/DacianShaw/worldModelMetric#evaluate-locally)
- [Batch evaluation and output files](https://github.com/DacianShaw/worldModelMetric#batch-evaluation-and-outputs)
- [Metric definitions and protocols](https://github.com/DacianShaw/worldModelMetric/blob/main/docs/metrics.md)

Create an evaluation manifest for each material/model combination using the evaluator's documented fields. Keep generated predictions as candidate inputs and simulation data as references. Run each evaluation into a fresh output directory and retain the per-instance JSON, diagnostics, configuration, and evaluator revision.

### 5. Summarize model scores

Collect the per-instance results and report performance by scenario and material. Raw measurements and composite scores are different outputs; a requested composite may be unavailable when its required observations are missing.

A model evaluation report should include:

| Field | What to record |
| --- | --- |
| Model and inference setup | Model/checkpoint version, generation parameters, and seeds |
| Evaluation inputs | Sample IDs, prompts, raw/appearance-conditioned setting, and reference mapping |
| Evaluation protocol | Evaluator revision, configuration, and metric/protocol versions |
| Scenario/material results | Metric values and applicable composite scores, with units and direction |
| Validity and coverage | Attempted/valid sample counts, missing observations, and exclusion reasons |
| Aggregation | Sample/scenario/material weighting and treatment of invalid results |

The evaluator's batch runners export sample summaries, not an automatically defined benchmark-wide model score. Use the same evaluation subset and aggregation rule for every model; do not mix protocols or average missing scores as zero. A twelve-example demonstration is not a full benchmark evaluation. The official benchmark aggregation and submission specification will be documented with the reproducible evaluation release; until then, label any local averages with their explicit aggregation rule.

Compare results with the [leaderboard](https://huggingface.co/spaces/VidPhysOracle/leaderboard) only when the inputs, protocol, and aggregation match.
