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

From the **VidPhysOracle repository root**, download the twelve-scenario examples into **`example_data/`** (excluded from Git):

```bash
hf download VidPhysOracle/example_data \
  --repo-type dataset \
  --local-dir ./example_data
```

The downloaded files should be located at `example_data/manifest.json`, `example_data/rigid/`, `example_data/soft/`, `example_data/liquid/`, and `example_data/gas/`. Use `--dataset example` to load this directory.

The downloaded `manifest.json` locates raw references and retained appearance variants. Read its `README.md` for annotation availability. The complete dataset will use the separate `data/` directory. Both directories follow the same inventory contract. The restructured local examples use `raw/<material>/<scenario>/<sample_id>/` and `transfer/<material>/<scenario>/<sample_id>/`; this layout has not yet been uploaded to Hugging Face. Existing hosted examples may still use the earlier per-sample `reference/` and `transfer/` layout; paths are read from their manifest.

For each instance, retain:

- **Initial observation:** the first frame of the reference video or its corresponding RGB frame.
- **Scenario prompt:** the text description supplied for that evaluation instance.
- **Simulation reference:** the rollout and material-specific annotations used for scoring.
- **Instance identity:** a stable sample ID linking the input, prediction, reference, and results.

The current examples contain source videos and available annotations, but do not include an official inference-prompt manifest or evaluation split. Use a documented prompt for local experiments; reproducing the reported benchmark requires the official prompts and sample selection, which will be added with the full release. The dataset download link will also be added when published.

Appearance-transfer videos illustrate visual variants. They are not benchmark model predictions. Evaluating appearance-conditioned inputs additionally requires an explicit mapping to compatible references and annotations. Seven examples include retained transfer videos. Water tank, U connector, and the three gas scenarios contain raw data only; gas examples include per-object opacity annotations.

### 2. Generate video predictions

Use `--dataset example` for samples downloaded to `example_data/`, or `--dataset full` for the complete dataset in `data/`. Select one of the twelve scenarios and choose `raw`, `transfer`, or `auto` conditioning:

```bash
python scripts/generation/generate_wan22_ti2v.py \
  --dataset example \
  --scenario dominoes \
  --model-path /path/to/Wan2.2-TI2V-5B \
  --input auto \
  --output-root predictions/demo \
  --limit 1
```

All seven model entry points accept these options. `auto` uses retained transfer inputs where available and raw otherwise; `transfer` errors if no retained transfer is listed. Add `--dry-run` for a CPU-only path/selection check. `--limit` counts final generation tasks, including individual appearance variants. See the [generation guide](docs/generation.md) for the twelve scenario identifiers and dataset-manifest requirements.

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

Check object identities, observation coverage, temporal sampling, and reference compatibility before scoring. The supplied renderer masks need reviewed actor semantics. Full rigid scoring requires compatible 3D reference information; the bundled rigid example supports mask evaluation rather than the ATE-dependent total. Gas references include per-object opacity channels; interpret them using the evaluator’s smoke input contract. For downloaded raw gas exports without canonical metadata, run `python scripts/prepare_gas_metadata.py --data-root example_data` once before evaluation; this preserves source files and adds the metadata index.

### 4. Evaluate generated videos

The unified entry point [`scripts/evaluate.py`](scripts/evaluate.py) reads saved generation metadata, pairs predictions with their recorded simulation references, invokes [worldModelMetric](https://github.com/DacianShaw/worldModelMetric), and summarizes the available scores. Follow the **worldModelMetric README** for environment/model setup and input requirements.

Clone worldModelMetric **inside this repository**, at `VidPhysOracle/worldModelMetric/`. Run this command from the VidPhysOracle repository root:

```bash
git clone https://github.com/DacianShaw/worldModelMetric.git worldModelMetric
```

The directory layout should be:

```text
VidPhysOracle/
├── scripts/
├── example_data/
└── worldModelMetric/
```

The evaluation script uses `worldModelMetric/` by default, so `--metric-root` can be omitted. This external checkout is excluded from Git. Follow the worldModelMetric README to configure its environment. Then, from the **VidPhysOracle repository root**, in the metric environment:

```bash
python scripts/evaluate.py \
  --predictions-root predictions/demo/wan22_ti2v \
  --output-root results/demo/wan22_ti2v
```

The default SAM 2 config is `configs/sam2.1/sam2.1_hiera_l.yaml` (SAM 2.1 Hiera Large), as illustrated in worldModelMetric’s smoke guide; use matching weights or override `--sam2-model-cfg`. This wrapper defaults to `worldModelMetric/checkpoints/sam2.1_hiera_large.pt`; with `--rigid-ate`, CoTracker defaults to `worldModelMetric/checkpoints/scaled_offline.pth`. Place downloaded weights there or override the checkpoint arguments. These local weight locations are this repository’s convention, not paths mandated by upstream, and no weights are downloaded automatically. Alternatively use `--masks-root` for prepared candidate masks. Add `--data-root example_data` when moving the generation run to a new machine, or `--dry-run` to inspect commands and paths. See the [evaluation guide](docs/evaluation.md) for expected directories, material-specific options and validity handling. Raw/transfer selection is inherited from generation, not selected again here. Transfer-conditioned tasks use the matching transfer video as reference RGB and the corresponding Raw sample for physical annotations; Raw-conditioned tasks use Raw for both. The wrapper prepares a separate reference view under the result directory and records its time/space mapping without modifying source data. See the evaluation guide for the protocol and compatibility limits. Reference annotations must satisfy the upstream contract; running generation successfully does not ensure every total can be computed.

### 5. Summarize model scores

The same evaluation command writes `per_sample.json`, `per_scenario.csv`, and `summary.json` under the selected output root; original upstream diagnostics are kept under `per_sample/TASK_ID/`. No separate aggregation command is required. These are local summaries over discovered outputs, not a certified overall leaderboard score.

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
