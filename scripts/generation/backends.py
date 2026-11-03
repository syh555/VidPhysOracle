"""Wan2.2-TI2V-5B inference using the validated DiffSynth-Studio backend.

GPU dependencies are imported only when constructing the backend.
"""
import sys


def build_backend(args, c):
    if args.model != 'wan22_ti2v':
        raise ValueError('Only Wan2.2-TI2V-5B generation is supported')
    if args.runtime_root:
        sys.path.insert(0, str(args.runtime_root.resolve()))
    return wan_backend(args, c)


def require(path):
    if not path.exists():
        raise FileNotFoundError(path)
    return str(path)


def shards(folder, count):
    paths = sorted(folder.glob('diffusion_pytorch_model-*-of-*.safetensors'))
    if len(paths) != count:
        raise ValueError(f'Expected {count} checkpoint shards in {folder}, found {len(paths)}')
    return [str(p) for p in paths]


def wan_backend(args, c):
    import torch
    from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
    from diffsynth.utils.data import save_video
    root = args.model_path.resolve()
    configs = [ModelConfig(path=shards(root, 3))]
    configs.extend(ModelConfig(path=require(root / file))
                   for file in ('models_t5_umt5-xxl-enc-bf16.pth', 'Wan2.2_VAE.pth'))
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16, device='cuda', redirect_common_files=False,
        model_configs=configs, tokenizer_config=ModelConfig(path=require(root / 'google/umt5-xxl')))

    def generate(image, row, out):
        frames = pipe(prompt=row['prompt'], negative_prompt=c['negative_prompt'], input_image=image,
                      seed=row['seed'], rand_device='cpu', width=c['width'], height=c['height'],
                      num_frames=c['num_frames'], num_inference_steps=c['steps'], cfg_scale=c['guidance'],
                      sigma_shift=c['sigma_shift'], tiled=True, tile_size=(30, 52), tile_stride=(15, 26))
        save_video(frames, str(out), fps=c['fps'], quality=5)
    return generate
