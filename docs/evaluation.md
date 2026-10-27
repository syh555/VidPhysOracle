# Evaluate saved predictions

`python scripts/evaluate.py` connects this repository's generated outputs to a local [worldModelMetric](https://github.com/DacianShaw/worldModelMetric) checkout. Follow that repository's README for the evaluator environment, SAM 2/CoTracker installation, checkpoints, reference contracts, and mask preparation. This guide documents only the benchmark handoff and result paths.

Clone the evaluator inside this repository, from the VidPhysOracle root:

```bash
git clone https://github.com/DacianShaw/worldModelMetric.git worldModelMetric
```

All commands below run from VidPhysOracle. The default evaluator path is `VidPhysOracle/worldModelMetric/`; no `--metric-root` argument is needed. Override it only when using another checkout. The external checkout is Git-ignored.

## Default model paths

Place the separately downloaded weights in:

```text
VidPhysOracle/
└── worldModelMetric/
    └── checkpoints/
        ├── sam2.1_hiera_large.pt
        └── scaled_offline.pth
```

| Component | Default | When used |
| --- | --- | --- |
| Evaluator | `VidPhysOracle/worldModelMetric/` | Always |
| SAM 2 weights | `METRIC_ROOT/checkpoints/sam2.1_hiera_large.pt` | Inline mask extraction; ignored with `--masks-root` |
| SAM 2 config | `configs/sam2.1/sam2.1_hiera_l.yaml` | Config identifier resolved by the installed SAM 2 package, not relative to the VidPhysOracle working directory |
| CoTracker weights | `METRIC_ROOT/checkpoints/scaled_offline.pth` | Only with `--rigid-ate` |

These are this wrapper's local placement conventions. SAM 2 and CoTracker packages must still be installed according to worldModelMetric's tutorial. The checkpoint files alone do not install their Python packages. Override `--sam2-checkpoint`, `--sam2-model-cfg`, or `--cotracker-checkpoint` for different locations or compatible model variants. Weights for video generation are separate and remain specified by the generation command's `--model-path`.

## Inputs

Point `--predictions-root` to **one model directory**, containing task subdirectories with `generated.mp4` and `generation_metadata.json`. No second raw/transfer choice is needed: the generation record fixes conditioning and the reference mapping. The wrapper verifies the prediction hash and loads the reference directory recorded during generation. `--data-root example_data` can relocate relative reference paths if data was moved to another machine.

The wrapper does not derive semantic reference masks, repair missing GT geometry, or prepare a canonical GT adapter. Existing renderer annotations must satisfy the upstream evaluator's actor semantics and input contract. A completed generation does not guarantee that reference annotations are valid for every metric.

## Run with SAM 2 extraction

Activate the worldModelMetric environment, then run from the VidPhysOracle checkout:

```bash
python scripts/evaluate.py \
  --predictions-root predictions/demo/wan22_ti2v \
  --output-root results/demo/wan22_ti2v
```

The default `--sam2-model-cfg` is `configs/sam2.1/sam2.1_hiera_l.yaml`, matching the upstream smoke guide’s SAM 2.1 Hiera Large example. Supply the corresponding Large checkpoint, or explicitly override the config for another checkpoint. The wrapper uses the local weight paths below by convention; upstream does not mandate them. No weights are downloaded automatically. Explicit checkpoint arguments override these defaults, and changing `--metric-root` also relocates default checkpoint paths. If invoking the wrapper outside the metric environment, use `--metric-python /path/to/evaluator/environment/bin/python`. Add `--dry-run` to check pairing and print commands without starting evaluation or writing results; this does not validate learned models or the full GT annotation semantics.

Alternatively supply precomputed prediction masks with `--masks-root /path/to/masks` instead of the SAM 2 arguments:

```text
masks/
└── TASK_ID/
    ├── obj_0001/000000.png
    └── ...
```

Mask IDs, coordinates, FPS, and complete-frame requirements follow worldModelMetric. Initially empty smoke needs precomputed masks; inline frame-0 SAM 2 prompting may not be valid there.

## Options and protocols

- `--scenario dominoes`: optionally restrict evaluation to one scenario present in saved generation records.
- `--limit N`: process the first N discovered tasks; 0 processes all.
- `--spatial-policy strict|letterbox|center_crop`: passed to the evaluator; default `strict`. Choose explicitly to match the experiment. This wrapper does not infer how transfer images were spatially altered.
- `--rigid-ate` (optionally `--cotracker-checkpoint PATH`): opt into rigid mask + ATE only with compatible reference geometry, camera/poses and visibility. The bundled rigid sample is not certified to satisfy that contract. Without this flag rigid evaluation requests mask metrics only and does not claim a complete rigid total.

Soft evaluation requests `fullmetric`; liquid requests `--fluid_kind liquid --metric_mode fullmetric`; smoke requests the opt-in experimental `--smoke_total`. All summaries exclude conditioning frame 0. The wrapper uses the installed checkout's definitions, not an inferred historical version. It records evaluator Python source hashes and invocation arguments; the interfaces were inspected against revision `6df3bc869c086a80bfd3608b7a0f9e9ddaa1dba7`. Reproducing paper scores requires the verified paper evaluator/data/configuration, not just installing any current checkout.

## Outputs

Use a fresh output directory for every evaluation. Existing per-task output directories are not silently reused.

```text
results/demo/wan22_ti2v/
├── per_sample/
│   └── TASK_ID/
│       ├── invocation.json
│       ├── evaluation.log
│       └── sample_*metrics.json    # original upstream summary plus diagnostics
├── per_sample.json                # wrapper status and material total, if valid
├── per_scenario.csv
└── summary.json
```

The default output root is `results/MODEL_DIRECTORY_NAME/`. Failed subprocesses are recorded and return a nonzero overall exit status after aggregation. Missing/invalid totals remain null and are not converted to zero. Upstream measurements remain in their original JSON files even if no valid composite can be calculated.

The local aggregation (`local_source_macro_v1`) first averages appearance tasks within each source, then averages sources equally within each **scenario and input-variant group**. Raw and transfer groups remain separate. A group's primary `score` is null unless every discovered source has all valid task totals and the metric/generation configuration is consistent. `valid_sources_mean` is explicitly a diagnostic over fully valid sources, with counts; it must not be substituted for the complete score. No cross-material overall score is invented (`overall_score` remains null).

Coverage counts describe discovered generation directories only. Inputs never started cannot be counted from these outputs; a complete official evaluation additionally needs the fixed expected-task manifest. These local summaries are not certified leaderboard or paper aggregation.

## Verification scope

CPU tests cover all four evaluator CLI routes through subprocess fixtures, prediction integrity checks, fresh-output protection, source-level averaging, raw/transfer separation, invalid-score handling and protocol mismatch rejection. Real GPU segmentation/tracking and end-to-end official metric evaluation have not yet been run on the A800. No illustrative fixture score is a benchmark result.
