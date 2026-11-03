# Install environments and download model weights

Run the commands from the **VidPhysOracle repository root**, on the Linux NVIDIA GPU machine where generation/evaluation will run. Install Git, curl and Conda/Miniforge first. `nvidia-smi` must show the GPU and driver. The retained generator uses CUDA and bfloat16; it was exercised on an A800. CPU-only installation is sufficient for some path checks, not for this GPU workflow.

These are source-installation instructions based on the upstream projects. They are not a frozen export of the previously tested A800 environments, and a fresh installation of current upstream dependencies has not been validated here. Keep the upstream commit IDs and package versions with your results.

## Choose environments

| Task | Environment used in this guide | Required weights |
| --- | --- | --- |
| Download datasets or Hugging Face models | Either environment with `huggingface_hub` installed | None for downloading |
| Generate Wan2.2-TI2V-5B predictions | `vidphys-wan` | Wan2.2-TI2V-5B complete checkpoint directory |
| Evaluate saved predictions with inline mask extraction | `vidphys-metric` | SAM 2.1 Hiera Large |
| Evaluate with prepared candidate masks (`--masks-root`) | `vidphys-metric` | SAM 2 checkpoint not needed for candidate mask extraction |
| Add rigid ATE (`--rigid-ate`) | `vidphys-metric` | CoTracker3 offline, plus compatible reference geometry |

Evaluating existing predictions does not require the Wan environment or Wan weights. Installing a Python package does **not** download its weights. This repository's generation and evaluation wrappers expect local weights and do not download them automatically.

## 1. Optional Wan generation environment

```bash
conda create -n vidphys-wan python=3.11 -y
conda activate vidphys-wan
python -m pip install --upgrade pip
python -m pip install torch torchvision
mkdir -p .runtime
git clone https://github.com/modelscope/DiffSynth-Studio.git .runtime/DiffSynth-Studio
python -m pip install -e .runtime/DiffSynth-Studio
python -m pip install pillow opencv-python-headless "imageio[ffmpeg]" huggingface_hub
python -m pip check
```

The PyTorch command uses the default pip distribution. If it is incompatible with your NVIDIA driver, select the matching Linux/CUDA installation command from the [official PyTorch installer](https://pytorch.org/get-started/locally/) before continuing. DiffSynth-Studio's [source installation guide](https://github.com/modelscope/DiffSynth-Studio#installation) is the upstream reference.

Check the active interpreter, GPU and the imports used by our adapter:

```bash
python -c "import sys, torch; print(sys.executable); print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(), 'CUDA unavailable'; assert torch.cuda.is_bf16_supported(), 'bfloat16 unavailable'; print(torch.cuda.get_device_name(0))"
python -c "import cv2; from PIL import Image; from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline; from diffsynth.utils.data import save_video; print('Wan imports OK')"
```

These checks do not load the model or guarantee enough GPU memory. If an import fails, resolve the installed framework/dependency version before generation; `--dry-run` skips GPU imports and cannot verify this installation.

### Download Wan weights

Official model: **[Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B)**. Download the original checkpoint repository, preserving filenames and subdirectories:

```bash
conda activate vidphys-wan
hf download Wan-AI/Wan2.2-TI2V-5B \
  --local-dir ./models/Wan2.2-TI2V-5B
```

The adapter requires this layout:

```text
models/Wan2.2-TI2V-5B/
├── diffusion_pytorch_model-00001-of-00003.safetensors
├── diffusion_pytorch_model-00002-of-00003.safetensors
├── diffusion_pytorch_model-00003-of-00003.safetensors
├── models_t5_umt5-xxl-enc-bf16.pth
├── Wan2.2_VAE.pth
└── google/umt5-xxl/                     # tokenizer files from the model repository
```

**`--model-path` is the local directory above, not a website URL, model ID or single weight file.** With this download location, use `--model-path ./models/Wan2.2-TI2V-5B`. If weights already exist elsewhere, skip downloading and supply that complete local directory instead. Quantized/GGUF or Diffusers-converted checkpoints do not have this adapter's required layout.

Return to [generation](generation.md#run) after downloading data and weights.

## 2. Metric evaluation environment

The evaluator is an external repository. Obtain access to [worldModelMetric](https://github.com/DacianShaw/worldModelMetric) before this step; a private repository requires an authorized GitHub account. A clone failure or 404 must be resolved with the repository maintainer. The VidPhysOracle checkout alone does not contain the evaluator.

```bash
conda create -n vidphys-metric python=3.11 -y
conda activate vidphys-metric
python -m pip install --upgrade pip
git clone https://github.com/DacianShaw/worldModelMetric.git worldModelMetric
```

**Next, complete the environment/dependency installation in `worldModelMetric/README.md` inside `vidphys-metric`. This step is required.** Its evaluator-specific dependencies and supported PyTorch/CUDA versions are maintained upstream; installing SAM 2 alone is insufficient. Follow its pinned versions when provided. Run any commands requiring its working directory inside `worldModelMetric/`, then return to the VidPhysOracle root for the commands below. If you already have a working metric environment, activate it instead of creating another one.

For inline mask extraction, SAM 2 must be installed in that same environment. If upstream setup has not installed it, the official [SAM 2 installation guide](https://github.com/facebookresearch/sam2#installation) uses:

```bash
# In vidphys-metric, after completing worldModelMetric dependency setup.
mkdir -p .runtime
git clone https://github.com/facebookresearch/sam2.git .runtime/sam2
python -m pip install -e .runtime/sam2
python -m pip install huggingface_hub
python -m pip check
python -c "import sys, torch; from sam2.build_sam import build_sam2_video_predictor; print(sys.executable); print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(), 'CUDA unavailable'; print('SAM 2 imports OK')"
```

SAM 2 currently requires Python >= 3.10, PyTorch >= 2.5.1 and torchvision >= 0.20.1. Its optional CUDA extension requires a matching CUDA toolkit; see the upstream installation guide for build diagnostics. An import check does not replace an actual segmentation/evaluation run.

### Download evaluation weights

**SAM 2.1 Hiera Large**, used by default for inline segmentation:

```bash
mkdir -p worldModelMetric/checkpoints
curl --fail --location --retry 3 \
  'https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt' \
  --output worldModelMetric/checkpoints/sam2.1_hiera_large.pt
```

This is the [official SAM 2.1 checkpoint](https://github.com/facebookresearch/sam2#download-checkpoints). The matching config is `configs/sam2.1/sam2.1_hiera_l.yaml`, resolved inside the installed SAM 2 package. Keep the checkpoint and config model size consistent.

**CoTracker3 offline**, needed only for `--rigid-ate`:

```bash
hf download facebook/cotracker3 scaled_offline.pth \
  --local-dir ./worldModelMetric/checkpoints
```

The weight source is [facebook/cotracker3](https://huggingface.co/facebook/cotracker3). Follow the [CoTracker installation guide](https://github.com/facebookresearch/co-tracker#installation-instructions) and worldModelMetric instructions to install its package if using rigid ATE. Downloading this checkpoint alone does not enable rigid ATE: the required reference camera, geometry and visibility must also be available. Skip this download for the gas walkthrough and rigid mask-only evaluation.

Default placement:

```text
worldModelMetric/checkpoints/
├── sam2.1_hiera_large.pt                 # inline SAM 2 segmentation
└── scaled_offline.pth                   # optional rigid ATE
```

If weights already exist elsewhere, no copy is necessary. Pass the **local file path** with `--sam2-checkpoint /absolute/path/sam2.1_hiera_large.pt` or `--cotracker-checkpoint /absolute/path/scaled_offline.pth`. The default paths apply only when these arguments are omitted. A URL is a download source, not a valid value for these checkpoint arguments.

Return to [evaluation](evaluation.md#run-with-sam-2-extraction) after preparing predictions. Run the evaluation command in `vidphys-metric`; alternatively use `--metric-python /absolute/path/to/metric/environment/bin/python` to select its interpreter explicitly.

## Downloads, authentication and run records

`hf` is installed by `python -m pip install huggingface_hub` in the active environment. Both environments can download datasets and model weights. For Hugging Face authentication or rate limits, run `hf auth login`; public downloads can also work anonymously. If your network needs a proxy, configure your own reachable proxy before downloading. Do not put access tokens or proxy credentials into this repository.

Record the environments and framework revisions after successful installation:

```bash
# Run once in each environment, using its corresponding output filename.
mkdir -p .runtime/environment-records
conda activate vidphys-wan
python -m pip freeze > .runtime/environment-records/wan-pip-freeze.txt
git -C .runtime/DiffSynth-Studio rev-parse HEAD > .runtime/environment-records/diffsynth-commit.txt
conda activate vidphys-metric
python -m pip freeze > .runtime/environment-records/metric-pip-freeze.txt
git -C worldModelMetric rev-parse HEAD > .runtime/environment-records/metric-commit.txt
```

Skip the Wan record commands when only evaluating existing predictions. `.runtime/`, datasets and evaluation outputs are Git-ignored. Keep downloaded model weights outside Git as well.
