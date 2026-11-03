# Video generation protocol

The retained adapter generates Wan2.2-TI2V-5B predictions using DiffSynth-Studio. Generation, SAM 2 mask extraction, and smoke evaluation were exercised on an A800 for the three gas examples. This is a local example workflow, not a certified reproduction of the paper results. Other model generation adapters are not included.

For evaluation of any model studied in the paper, use the [seven-model generation settings in the README](../README.md#generation-settings-for-paper-models). This guide documents the retained Wan2.2-TI2V-5B script; generate the other models' predictions with their official implementations and the corresponding table settings.

## Environment and checkpoints

Start with the [installation and weight-download guide](installation.md#1-optional-wan-generation-environment). It provides the `vidphys-wan` environment commands, DiffSynth-Studio installation, GPU/import checks and the official Wan weight download. Activate `vidphys-wan` before running the generation commands below. `--model-path` must point to the downloaded local directory, not the Hugging Face URL.

Generation is optional. To generate Wan2.2-TI2V-5B predictions, install DiffSynth-Studio and its dependencies in a separate generation environment. The metric environment remains separate; evaluating existing predictions does not require installing the generation model.

| Entry point (`scripts/generation/`) | Runtime | Local checkpoint layout |
| --- | --- | --- |
| `generate_wan22_ti2v.py` | DiffSynth-Studio | Wan2.2 TI2V 5B: 3 DiT shards, UMT5, Wan2.2 VAE, tokenizer |

The generation environment needs Pillow and OpenCV (`opencv-python-headless`) for conditioning extraction and video validation. Framework video writers also need their documented video-encoding dependencies. Checkpoints are local and are never automatically downloaded by these adapters. `--runtime-root` optionally adds an installed framework checkout to Python's import path; it does not install dependencies or apply patches. A successful dry-run does not validate those imports.

Checkpoint filenames and model API calls are explicit in `scripts/generation/backends.py`. Retain your framework commit, checkpoint revision, environment lockfile, and any patches with the run; not all historical runtime revisions were recovered. Do not silently substitute a different pipeline or checkpoint if an API fails.

## Manifest and data paths

See the [Raw and transfer download guide](../README.md#download-raw-and-transfer-separately) for separate releases, download destinations and the combined directory layout. The runner reads the inventory at the dataset root; the transfer-only inventory is not a generation manifest.

The local data layout is `raw/MATERIAL/SCENARIO/SOURCE_ID/` and optional `transfer/MATERIAL/SCENARIO/SOURCE_ID/VARIANT.mp4`. Preserve raw reference internals. A generation manifest is a nonempty JSON list with one record per generation task:

```json
[
  {
    "sample_id": "dominoes_0000_appearance_00",
    "source_scene_id": "dominoes_0000",
    "material": "rigid",
    "conditioning_video": "transfer/rigid/dominoes/dominoes_0000/appearance_00.mp4",
    "conditioning_transform": "pad_1280x704_to_1280x720",
    "reference_sample_dir": "raw/rigid/dominoes/dominoes_0000",
    "prompt": "A documented generation prompt for this instance.",
    "seed": 42
  }
]
```

All data paths are relative to `--data-root`. Absolute paths and paths escaping the data root are rejected. `sample_id` is unique and filesystem-safe; preserve separate identities for appearance variants (including named flag patterns). Generation prompts are separate from appearance-transfer editing prompts. An explicitly empty prompt is allowed and recorded.

Supply exactly one of `conditioning_video` or `first_frame`. Video mode extracts frame 0. `first_frame` points to an already selected image. `identity` leaves its dimensions unchanged; `pad_1280x704_to_1280x720` adds 8 black pixels above/below and rejects other source sizes. The Wan pipeline then applies its configured resolution handling. Record this preprocessing when evaluating geometry.

`reference_sample_dir` is provenance for downstream evaluation; it is not supplied to the generator. Generation uses only the initial image and text, never future reference frames. These adapters do not decide which raw/transfer variants belong in the official evaluation split. Publish that fixed manifest separately. The twelve-example manifest uses retained transfer inputs for the six rigid/soft scenarios and draining tank, and raw inputs for water tank, U connector and the three gas scenarios. Its prompts are demonstrations, not recovered official prompts. Gas references include opacity annotations that need the evaluator’s smoke-specific handling.

## Run

Choose one scenario and a dataset. For a local sample run:

```bash
python scripts/generation/generate_wan22_ti2v.py \
  --dataset example \
  --scenario dominoes \
  --model-path ./models/Wan2.2-TI2V-5B \
  --input auto \
  --output-root predictions/demo \
  --limit 1
```

For the full dataset, change `--dataset example` to `--dataset full`. DiffSynth-Studio must already be installed in the active generation environment; `--runtime-root` remains an advanced option for a local framework checkout.

| Common option | Meaning | Default |
| --- | --- | --- |
| `--dataset` | `example` uses `example_data/`; `full` uses `data/` | Required unless using advanced `--manifest` |
| `--scenario` | One of the twelve scenario identifiers below | Required with `--dataset` |
| `--model-path` | Existing local checkpoint directory | Required |
| `--input` | `raw`, `transfer`, or `auto` | `auto` |
| `--output-root` | Output root, followed by model key and task ID | `predictions/` |
| `--limit` | First N tasks in deterministic order, including already completed tasks | `0`: all selected tasks |

Supported scenario identifiers:

```text
falling_objects                 rolling_objects                  dominoes
falling_objects_on_soft_pad      gravity_draping_flag              gravity_tightening_soft_rope
rigid_objects_in_water_tank      draining_tank                     u_connector
gas_smoke_stack                  impact_smoke_dispersion           gas_flame_heating
```

`raw` selects the raw first frame. `transfer` requires a retained transfer for every selected source instance and errors rather than falling back. `auto` uses retained transfer when listed, otherwise raw. When a source lists multiple `transfer_videos`, every listed variant becomes a distinct generation task, sorted by relative path; `--limit` counts these final tasks, not source instances. A single `transfer_video` lists one task. The published manifest defines the evaluation variants; the runner never selects a best-looking output.

Download the example dataset to the repository root:

```bash
hf download VidPhysOracle/example_data --repo-type dataset --local-dir example_data
```

Download `VidPhysOracle/simulation` into `data/` and `VidPhysOracle/transfer` into `data/transfer/`, following the [Raw and transfer guide](../README.md#download-raw-and-transfer-separately). Select this shared root with `--dataset full`; the Hugging Face names `simulation` and `transfer` are not values for `--dataset`. Both roots require `manifest.json`. The example selector temporarily recognizes the earlier illustrative inventory in `data/` if `example_data/` is absent, printing a compatibility notice; `full` refuses to treat that illustrative inventory as the full benchmark.

The inventory has one record per source instance, with `sample_id`, `scenario`, `reference_video` (or `raw_video`), `reference_sample_dir`, and optional retained `transfer_video` or `transfer_videos`. Paths are relative to the chosen dataset root. For the full dataset each record must also provide its approved generation `prompt`; optional `seed` fixes its seed. Without `seed`, the selector derives a deterministic seed from the final task ID, independent of task order and resume state. This new seed policy is not claimed to reproduce historical runs. The example set uses the explicitly nonofficial prompt mapping in `manifests/generation.examples.json` when its inventory has no prompt. Full data never falls back to demonstration prompts.

For transfer inputs, the inventory may override `transfer_conditioning_transform` (default: `pad_1280x704_to_1280x720`); raw uses `raw_conditioning_transform` (default: `identity`). These options only choose generation conditioning. `reference_sample_dir` stays unchanged, so switching raw/transfer does not silently change the physical scoring reference.

Add `--dry-run` to validate selection, data paths, and checkpoint-directory existence without loading GPU frameworks. Start with `--limit 1` in the Wan generation environment. `--data-root` overrides the dataset directory. Advanced users can instead supply `--manifest` and `--data-root` with the explicit task schema above; do not combine that mode with `--dataset`, `--scenario`, or `--input`.

The generation preset is stored in `configs/generation/wan22_ti2v.json`; `--config path.json` replaces the entire config. Select a GPU using the runtime's device environment, such as `CUDA_VISIBLE_DEVICES=0`. Keep model weights outside the repository.

| Model key | Width × height | Frames | FPS | Steps | Guidance |
| --- | --- | ---: | ---: | ---: | ---: |
| wan22_ti2v | 1024 × 576 | 49 | 24 | 30 | 5 |

The six numerical fields in the table above are taken directly from **Table 8 (page 28) of the supplied VidPhysOracle technical report, version 8**. The config records this provenance in `settings_source`. The Wan negative prompt is restored verbatim from the recovered runner. Treat changes to prompts, model versions, frames, FPS, and preprocessing as different protocols; evaluation must use declared timestamps and coverage.

## Outputs, resume and evaluation handoff

```text
predictions/MODEL_KEY/SAMPLE_ID/
├── conditioning.png
├── generated.mp4
└── generation_metadata.json
```

Metadata records the original manifest row, source-file hash, transformed conditioning image, checkpoint location, effective config, seed, adapter hashes, installed package versions, video integrity measurements and output hash. Checkpoint contents and external source commits are not fully hashed automatically; archive their revisions separately. The saved conditioning image shows the explicit input before any internal model preprocessing.

Resume requires matching recorded input/configuration and output hash. Actual inference also decodes existing videos before skipping them. Incompatible or incomplete existing results are never overwritten; move them aside or use a fresh `--output-root`. Failed samples receive `failure.json`; an interrupted process may leave `.generation.lock`, which should only be removed after confirming no worker is active. No best-of-seed selection or replacement of generated first frames is performed.

Pass `generated.mp4` as the candidate and the explicitly chosen reference directory as `gt_sample_dir` to [worldModelMetric](https://github.com/DacianShaw/worldModelMetric). A generation manifest is not itself an evaluator manifest. The recovered rigid scripts use transfer-derived conditioning but raw simulation references; the final benchmark must explicitly fix reference annotation provenance and spatial mapping. Use the [evaluation wrapper](evaluation.md) to invoke the evaluator and summarize saved predictions. Metric environment/model setup remains documented upstream.

## Paper settings and unspecified inputs

Table 8 specifies resolution, frame count, frame rate, sampling steps, and CFG. It does not specify the complete generation prompt, per-instance seed, negative prompt, scheduler shifts, or all framework revisions. Do not describe those additional settings as manuscript-specified. Scheduler/expert/offload details in the configs come from recovered runners.

Historical rigid generation prompts are preserved verbatim in [`configs/generation/recovered_rigid_prompts.json`](../configs/generation/recovered_rigid_prompts.json), as a historical archive rather than a list of supported generation backends. Their final mapping to the paper's model results has not been verified. The demonstration manifest remains explicitly nonofficial, including its seed 42 and short example prompts. A paper reproduction requires a verified, model-specific generation manifest; no inferred or newly written prompt is silently substituted as an official paper prompt.
