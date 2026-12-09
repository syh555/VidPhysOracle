<div align="center">

# VidPhysOracle

### Benchmarking Video World Models Against Physically Grounded Futures

[![Paper on arXiv](https://img.shields.io/badge/Paper-30363D?style=flat-square&logo=arxiv&logoColor=FF9B93)](https://arxiv.org/abs/2612.11319) &nbsp;
[![Project Page](https://img.shields.io/badge/Project%20Page-30363D?style=flat-square&logo=githubpages&logoColor=A5D6FF)](https://syh555.github.io/VidPhysOracle-project/) &nbsp;
[![Leaderboard on Hugging Face](https://img.shields.io/badge/Leaderboard-30363D?style=flat-square&logo=huggingface&logoColor=FFD21E)](https://huggingface.co/spaces/VidPhysOracle/leaderboard)

[Overview](#overview) · [Result](#result) · [Usage](#usage)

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

Our appearance-transfer pipeline uses the implementation from **[Seeing Realism from Simulation](https://github.com/nanfangxiansheng/Seeing-Realism-from-Simulation)**, with **Cosmos-Transfer2.5-2B** and depth conditioning to vary visual appearance while aiming to retain the source scene's structure and motion. Refer to that repository's efficient-transfer instructions for environment setup and transfer execution. This preprocessing produces the appearance variants in the dataset; benchmark model predictions are generated separately in the evaluation workflow below.

Transfer was explored across scenario families, but quality varied. We retained transferred videos only for the scenarios listed above; the reported dataset contains no transferred gas videos.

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

Models receive the same initial images and prompts for matching benchmark instances, using their respective official inference implementations and the [model-specific generation settings below](#generation-settings-for-paper-models). See the [leaderboard](https://huggingface.co/spaces/VidPhysOracle/leaderboard) for results. Official evaluation manifests and submission instructions will be added as they become available.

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

### 0. Install environments and download model weights

Follow the **[environment installation and model-weight guide](docs/installation.md)** before running generation or evaluation. It includes Conda environment creation, framework installation, GPU/import checks, official weight sources and download commands.

| What you want to run | Environment | Weights to download first | Local path used by our commands |
| --- | --- | --- | --- |
| Wan2.2-TI2V-5B generation | `vidphys-wan` (DiffSynth-Studio) | [Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B), including DiT, text encoder, VAE and tokenizer | `models/Wan2.2-TI2V-5B/`, passed as `--model-path` |
| Evaluation with inline segmentation | `vidphys-metric` (worldModelMetric + SAM 2) | [SAM 2.1 Hiera Large](https://github.com/facebookresearch/sam2#download-checkpoints) | `worldModelMetric/checkpoints/sam2.1_hiera_large.pt` |
| Optional rigid ATE | `vidphys-metric` (+ CoTracker) | [CoTracker3 offline](https://huggingface.co/facebook/cotracker3) | `worldModelMetric/checkpoints/scaled_offline.pth` |

**Download weights separately before running the scripts.** Generation requires a local model **directory**; evaluation checkpoint options require local **files**. A Hugging Face URL is a download source, not a value for `--model-path` or `--sam2-checkpoint`. Existing weights can be reused by supplying their actual local paths. Only evaluating saved predictions requires the metric environment; Wan installation and weights are optional. Prepared candidate masks can replace inline SAM 2 extraction with `--masks-root`.

The metric environment also requires access to the external worldModelMetric repository and completion of its README installation steps. The new installation guide is a source-install recipe, not a validated frozen environment export.

### 1. Select benchmark data

Browse the available datasets on the **[VidPhysOracle Hugging Face datasets page](https://huggingface.co/VidPhysOracle/datasets)**.

#### Download the examples

The [twelve-scenario example dataset](https://huggingface.co/datasets/VidPhysOracle/example_data) bundles Raw references and the available transfer variants. Run this command from the **VidPhysOracle repository root**:

```bash
hf download VidPhysOracle/example_data \
  --repo-type dataset \
  --local-dir ./example_data
```

The example root contains `manifest.json`, `raw/`, and `transfer/`. Use `--dataset example`; its manifest supplies the relative paths and reference mapping. Read the downloaded dataset's README for annotation availability. Both `example_data/` and `data/` are excluded from Git.

#### Download Raw and transfer separately

Download **[Raw simulation data](https://huggingface.co/datasets/VidPhysOracle/simulation)** (`VidPhysOracle/simulation`) and **[appearance-transfer videos](https://huggingface.co/datasets/VidPhysOracle/transfer)** (`VidPhysOracle/transfer`) from the VidPhysOracle repository root:

```bash
# Raw references and the combined benchmark manifest.
hf download VidPhysOracle/simulation \
  --repo-type dataset \
  --local-dir ./data

# Appearance-transfer videos and their separate inventory.
hf download VidPhysOracle/transfer \
  --repo-type dataset \
  --local-dir ./data/transfer
```

| Hugging Face dataset | Release contents | Download destination | Script selection |
| --- | --- | --- | --- |
| `VidPhysOracle/simulation` | Root `manifest.json` plus `raw/<material>/<scenario>/<sample_id>/`, including reference videos, metadata and physical annotations | `./data` | `--dataset full`; `--input raw` selects simulation conditioning |
| `VidPhysOracle/transfer` | Material directories containing retained appearance videos, plus a transfer-only inventory and checksums | `./data/transfer` | `--dataset full --input transfer`, or `--input auto` |

**The Hugging Face repository name and the script's dataset selector have different roles.** `simulation` is the remote Raw dataset name; the CLI selector is `full`, and Raw conditioning is selected with `--input raw`. Do not pass `--dataset simulation` or `--dataset transfer`. Both downloads share the local dataset root `data/` and its combined `manifest.json`.

The Raw release layout follows the generation/evaluation input protocol: its root contains `manifest.json` and `raw/`. Download it directly into `data/`, without adding a `simulation/` directory or another `raw/` prefix. The transfer release starts at the material directories, so download it into `data/transfer/`, without adding another `transfer/` prefix. These destinations produce the layout below without manually moving sample folders or rewriting manifest paths.

The Raw release's `manifest.json` is the combined benchmark inventory: it supplies generation prompts, Raw reference paths and retained transfer mappings, all relative to `data/`. The transfer release's `manifest.json` remains at `data/transfer/manifest.json` and describes only transfer files. Transfer-only downloading is insufficient for reference-based evaluation; download the matching Raw references as well.

#### Local directories and sample pairing

The two download commands above produce the full-data layout used by the scripts:

```text
data/
├── manifest.json                       # combined benchmark inventory; paths relative to data/
├── raw/
│   ├── rigid/dominoes/dominoes_0000/
│   │   ├── metadata.json               # sample metadata, next to render.mp4 and frames/
│   │   ├── render.mp4
│   │   ├── frames/
│   │   └── render_assets/
│   ├── soft/
│   ├── liquid/
│   └── gas/
└── transfer/
    ├── manifest.json                   # transfer inventory; paths relative to data/transfer/
    ├── file_manifest.json              # variant paths, byte sizes and SHA-256 hashes
    ├── verification.json               # release verification summary
    ├── rigid/dominoes/dominoes_0000/
    │   ├── appearance_00.mp4
    │   └── appearance_01.mp4
    ├── soft/gravity_draping_flag/gravity_draping_flag_0033/
    │   └── black_disc.mp4
    └── liquid/draining_tank/draining_tank_0000/
        └── appearance_00.mp4
```

The combined examples follow the same `raw/` and `transfer/` layout under `example_data/`.

The prepared transfer release contains **6,272 videos across seven scenario families**. Materials are named `rigid`, `soft`, and `liquid`; preserve named flag variants such as `black_disc.mp4` rather than renaming every file to `appearance_XX.mp4`. No retained transfers are provided for water tank, U connector, or the three gas scenarios. The inventory is authoritative: different source scenes can have different variant names or counts.

Pair Raw and transfer by material, scenario and **source sample ID**. For example, every `transfer/rigid/dominoes/dominoes_0000/*.mp4` variant maps to the single Raw reference directory `raw/rigid/dominoes/dominoes_0000/`. Transfer videos contain no replacement physical annotations: transfer-conditioned evaluation uses the matching transfer video for reference RGB and the corresponding Raw sample for masks, depth or opacity.

The generation scripts read **`data/manifest.json`**, not `data/transfer/manifest.json`. The transfer inventory alone is insufficient: it lists appearance variants but does not provide Raw reference paths or generation prompts. The combined benchmark inventory must supply those fields, with all paths relative to `data/`. A schematic source entry is:

```json
[
  {
    "sample_id": "dominoes_0000",
    "material": "rigid",
    "scenario": "dominoes",
    "reference_video": "raw/rigid/dominoes/dominoes_0000/render.mp4",
    "reference_sample_dir": "raw/rigid/dominoes/dominoes_0000",
    "transfer_videos": [
      "transfer/rigid/dominoes/dominoes_0000/appearance_00.mp4",
      "transfer/rigid/dominoes/dominoes_0000/appearance_01.mp4"
    ],
    "prompt": "The released generation prompt for this source instance."
  }
]
```

This illustrates the schema, not the complete variant list, prompt or evaluation split. When assembling a custom inventory, prefix paths from the transfer inventory with `transfer/` and associate each entry with its matching Raw sample. Keep `data/manifest.json` and `data/transfer/manifest.json` separate; do not overwrite one with the other.

| Conditioning choice | Downloads required | Generation options |
| --- | --- | --- |
| Raw only | Raw | `--dataset full --input raw` |
| Retained transfer variants | Raw + transfer | `--dataset full --input transfer` for a scenario with retained transfers |
| Transfer when listed, Raw otherwise | Raw + all transfer files listed for the selected scenario | `--dataset full --input auto` |

For example, generate one full-data dominoes prediction and evaluate it using the same paths as the walkthrough below:

```bash
conda activate vidphys-wan
python scripts/generation/generate_wan22_ti2v.py \
  --dataset full \
  --scenario dominoes \
  --model-path ./models/Wan2.2-TI2V-5B \
  --input auto \
  --output-root predictions/demo \
  --limit 1

conda activate vidphys-metric
python scripts/evaluate.py \
  --predictions-root predictions/demo/wan22_ti2v \
  --data-root ./data \
  --output-root results/demo/wan22_ti2v
```

Generation reads `data/manifest.json` and saves the chosen reference mapping in `generation_metadata.json`. Evaluation reads that saved mapping; it has no second `--dataset` or `--input` selection. `--data-root ./data` resolves the same relative Raw and transfer paths. Transfer conditioning uses the `transfer_rgb_raw_annotations_v1` reference protocol; Raw conditioning uses `raw_reference_v1`. The dominoes command computes mask metrics by default; full rigid ATE additionally requires compatible reference geometry and `--rigid-ate`, as explained in the evaluation guide. Use fresh prediction/result directories when changing an experiment.

`auto` follows the inventory; it does not fall back to Raw when a listed transfer file is missing from disk. Use `--input raw` when only Raw has been downloaded. Use `--dataset example` instead of `--dataset full` for the twelve-example download. If data lives elsewhere, `--data-root /path/to/data` must point to the parent containing `manifest.json`, `raw/`, and `transfer/`, rather than an individual sample or the transfer directory.

For each instance, retain:

- **Initial observation:** the first frame of the reference video or its corresponding RGB frame.
- **Scenario prompt:** the text description supplied for that evaluation instance.
- **Simulation reference:** the rollout and material-specific annotations used for scoring.
- **Instance identity:** a stable sample ID linking the input, prediction, reference, and results.

The current examples contain source videos and available annotations, but do not include an official inference-prompt manifest or evaluation split. Use a documented prompt for local experiments; reproducing the reported benchmark requires the official prompts and sample selection, which will be added with the full release.

Appearance-transfer videos illustrate visual variants. They are not benchmark model predictions. Evaluating appearance-conditioned inputs additionally requires an explicit mapping to compatible references and annotations. Seven examples include retained transfer videos. Water tank, U connector, and the three gas scenarios contain raw data only; gas examples include per-object opacity annotations.

### 2. Generate video predictions

This repository retains only the Wan2.2-TI2V-5B generation example, which was exercised on an A800 with the three gas examples. Generation requires its separate DiffSynth-Studio environment; users evaluating existing predictions need only the metric environment and the saved prediction metadata.

#### Generation settings for paper models

**When evaluating any of the seven models studied in our paper, generate predictions using the corresponding settings in this table.** Configure the model's official inference implementation explicitly with these values; its upstream defaults may differ. The settings below are from **Table 8, page 28, of the VidPhysOracle technical report, version 8**.

| Model | Resolution (width × height) | Frames | FPS | Sampling steps | CFG scale |
| --- | --- | ---: | ---: | ---: | ---: |
| Wan2.2-TI2V-5B | 1024 × 576 | 49 | 24 | 30 | 5.0 |
| Cosmos-Predict2.5-2B | 1024 × 576 | 33 | 16 | 36 | 7.0 |
| Cosmos3-Edge | 768 × 432 | 49 | 24 | 20 | 6.0 |
| HunyuanVideo-1.5 | 1280 × 720 | 49 | 24 | 12 | 1.0 |
| CogVideoX1.5-5B-I2V | 512 × 288 | 49 | 16 | 30 | 6.0 |
| Wan2.1-I2V-14B | 1280 × 720 | 41 | 16 | 40 | 5.0 |
| Wan2.2-I2V-A14B | 1280 × 720 | 41 | 16 | 40 | 3.5 |

The retained Wan2.2-TI2V-5B script applies its row by default through [`configs/generation/wan22_ti2v.json`](configs/generation/wan22_ti2v.json). For the other six models, generate predictions with their official implementations using the settings above, then pass the saved predictions and matching metadata to the evaluation workflow below. Their generation scripts are not included in this repository.

FPS specifies the saved video's playback rate. Preserve the generated frame sequence and evaluate its native timing; do not change playback speed or splice reference frames into predictions to match the reference duration. Record the actual checkpoint, prompt, seed, inference settings and frame-0 convention with each prediction. Matching this table is required for comparisons under the paper's generation settings; reproducing reported scores also requires the matching official inputs, sample selection and evaluation protocol. The example prompts and sample manifest are demonstrations, as described in [Select benchmark data](#1-select-benchmark-data).

#### Run the validated Wan2.2-TI2V-5B example

Use `--dataset example` for samples downloaded to `example_data/`, or `--dataset full` for the complete dataset in `data/`. Select one of the twelve scenarios and choose `raw`, `transfer`, or `auto` conditioning:

```bash
python scripts/generation/generate_wan22_ti2v.py \
  --dataset example \
  --scenario dominoes \
  --model-path ./models/Wan2.2-TI2V-5B \
  --input auto \
  --output-root predictions/demo \
  --limit 1
```

The retained Wan2.2-TI2V-5B entry point accepts these options. `auto` uses retained transfer inputs where available and raw otherwise; `transfer` errors if no retained transfer is listed. Add `--dry-run` for a CPU-only path/selection check. `--limit` counts final generation tasks, including individual appearance variants. See the [generation guide](docs/generation.md) for the twelve scenario identifiers and dataset-manifest requirements.

Use the [Wan2.2-TI2V-5B generation guide](docs/generation.md). A demonstration manifest is provided at [`manifests/generation.examples.json`](manifests/generation.examples.json); it is not the official paper evaluation split.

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

The Wan2.2-TI2V-5B generation script writes this layout by default. Pass the actual generated video and reference paths to worldModelMetric or its evaluation manifests. The validated Wan2.2-TI2V-5B generation entry point is provided in [`scripts/generation/`](scripts/generation/); see the [generation protocol](docs/generation.md) for environments, checkpoint layouts, presets, and commands.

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
