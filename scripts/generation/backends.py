"""Model calls adapted from the recovered benchmark runners.

Requires the corresponding upstream framework/checkpoint layout. No weights are
loaded or downloaded at import time. See docs/generation.md for verification scope.
"""
import json
import os
import sys
from pathlib import Path


def build_backend(args, c):
    if args.runtime_root:
        sys.path.insert(0, str(args.runtime_root.resolve()))
    if args.model in ('wan22_ti2v', 'wan21_i2v', 'wan22_i2v'):
        return wan_backend(args, c)
    if args.model in ('cosmos25', 'hunyuan15'):
        return fastvideo_backend(args, c)
    return diffusers_backend(args, c)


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
    offload = {}
    if args.model != 'wan22_ti2v':
        for stage in ('offload', 'onload', 'preparing', 'computation'):
            offload[stage + '_dtype'] = torch.bfloat16
            offload[stage + '_device'] = 'cpu' if stage in ('offload', 'onload') else 'cuda'
    configs = []
    if args.model == 'wan22_i2v':
        configs.extend(ModelConfig(path=shards(root / part, 6), **offload)
                       for part in ('high_noise_model', 'low_noise_model'))
    else:
        configs.append(ModelConfig(path=shards(root, 3 if args.model == 'wan22_ti2v' else 7), **offload))
    vae = 'Wan2.2_VAE.pth' if args.model == 'wan22_ti2v' else 'Wan2.1_VAE.pth'
    configs.extend(ModelConfig(path=require(root / file), **offload)
                   for file in ('models_t5_umt5-xxl-enc-bf16.pth', vae))
    if args.model == 'wan21_i2v':
        configs.append(ModelConfig(path=require(root / 'models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth'), **offload))
    options = {'vram_limit': c['vram_limit_gib']} if args.model != 'wan22_ti2v' else {}
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16, device='cuda', redirect_common_files=False,
        model_configs=configs, tokenizer_config=ModelConfig(path=require(root / 'google/umt5-xxl')), **options)
    if args.model != 'wan22_ti2v':
        if pipe.dit.patch_embedding.in_channels != 36:
            raise ValueError('Expected 36-channel I2V checkpoint')
        if args.model == 'wan21_i2v' and pipe.image_encoder is None:
            raise ValueError('Wan2.1 requires the CLIP image encoder')
        if args.model == 'wan22_i2v' and (pipe.dit2 is None or pipe.dit2 is pipe.dit):
            raise ValueError('Wan2.2 requires two distinct noise experts')

    def generate(image, row, out):
        extra = {'switch_DiT_boundary': c['expert_boundary']} if args.model == 'wan22_i2v' else {}
        frames = pipe(prompt=row['prompt'], negative_prompt=c['negative_prompt'], input_image=image,
                      seed=row['seed'], rand_device='cpu', width=c['width'], height=c['height'],
                      num_frames=c['num_frames'], num_inference_steps=c['steps'], cfg_scale=c['guidance'],
                      sigma_shift=c['sigma_shift'], tiled=True, tile_size=(30, 52), tile_stride=(15, 26), **extra)
        save_video(frames, str(out), fps=c['fps'], quality=5)
    return generate


def fastvideo_backend(args, c):
    root = args.model_path.resolve()
    if args.model == 'cosmos25':
        os.environ['FASTVIDEO_REASON1_PROCESSOR_PATH'] = require(root / 'text_encoder')
    from fastvideo import VideoGenerator
    from fastvideo.api.sampling_param import SamplingParam
    options = dict(num_gpus=1, use_fsdp_inference=False, pin_cpu_memory=True)
    if args.model == 'hunyuan15':
        import numpy as np
        from fastvideo.configs.pipelines.hunyuan15 import Hunyuan15I2V480PStepDistilledConfig
        options.update(workload_type='i2v', pipeline_config=Hunyuan15I2V480PStepDistilledConfig(),
                       override_pipeline_cls_name='HunyuanVideo15ImageToVideoPipeline',
                       override_transformer_cls_name='HunyuanVideo15Transformer3DModel',
                       dit_cpu_offload=True, dit_layerwise_offload=False, vae_cpu_offload=True,
                       text_encoder_cpu_offload=True, image_encoder_cpu_offload=True)
        sampling = SamplingParam()
        sampling.sigmas = np.linspace(1., 0., c['steps'] + 1).tolist()[:-1]
    else:
        options.update(dit_cpu_offload=False, vae_cpu_offload=False, text_encoder_cpu_offload=False)
        sampling = SamplingParam.from_pretrained(str(root))
    generator = VideoGenerator.from_pretrained(str(root), **options)

    def generate(image, row, out):
        image_path = out.parent / 'conditioning.png'
        result = generator.generate_video(
            row['prompt'], sampling_param=sampling, image_path=str(image_path), num_cond_frames=1,
            output_path=str(out), save_video=True, return_frames=False, width=c['width'], height=c['height'],
            num_frames=c['num_frames'], num_inference_steps=c['steps'], guidance_scale=c['guidance'],
            negative_prompt=c['negative_prompt'], fps=c['fps'], seed=row['seed'])
        produced = Path(result['video_path'])
        if not produced.is_file() or produced.stat().st_size == 0:
            raise RuntimeError(f'No video produced: {produced}')
        if produced.resolve() != out.resolve():
            produced.replace(out)
    generate.close = generator.shutdown
    return generate


def diffusers_backend(args, c):
    import torch
    from diffusers.utils import export_to_video
    if args.model == 'cosmos3':
        from diffusers import Cosmos3OmniPipeline
        from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler
        pipe = Cosmos3OmniPipeline.from_pretrained(str(args.model_path.resolve()), torch_dtype=torch.bfloat16,
                                                  enable_safety_checker=False).to('cuda')
        pipe.scheduler = UniPCMultistepScheduler.from_config(
            pipe.scheduler.config, flow_shift=c['flow_shift'], use_karras_sigmas=False)
    else:
        from diffusers import CogVideoXImageToVideoPipeline
        pipe = CogVideoXImageToVideoPipeline.from_pretrained(
            str(args.model_path.resolve()), torch_dtype=torch.bfloat16).to('cuda')
        pipe.vae.enable_slicing()
        pipe.vae.enable_tiling()

    def generate(image, row, out):
        kwargs = dict(prompt=row['prompt'], image=image.resize((c['width'], c['height'])),
                      width=c['width'], height=c['height'], num_frames=c['num_frames'],
                      num_inference_steps=c['steps'], guidance_scale=c['guidance'],
                      generator=torch.Generator(device='cuda').manual_seed(row['seed']))
        if args.model == 'cosmos3':
            result = pipe(**kwargs, negative_prompt=c['negative_prompt'], fps=float(c['fps']),
                          add_resolution_template=False, add_duration_template=False)
            frames = result.video
        else:
            kwargs['negative_prompt'] = c['negative_prompt']
            frames = pipe(**kwargs, num_videos_per_prompt=1).frames[0]
        export_to_video(frames, str(out), fps=c['fps'], macro_block_size=1)
    return generate
