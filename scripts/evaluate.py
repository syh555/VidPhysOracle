"""Evaluate saved generation tasks with a local worldModelMetric checkout."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts/generation'))
from runner import digest, safe_id, write_json
from selection import SCENARIOS, scenario_name

SPECS = {
    'rigid': ('evaluate_rigidbench.py', 'sample_metrics.json', 'rigid_total_score'),
    'soft': ('evaluate_softbody.py', 'sample_softbody_metrics.json', 'softbody_total_score'),
    'liquid': ('evaluate_fluid.py', 'sample_fluid_metrics.json', 'fluid_total_score'),
    'gas': ('evaluate_smoke.py', 'sample_smoke_metrics.json', 'smoke_total_score'),
}


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def evaluator_hash(root):
    h = hashlib.sha256()
    files = sorted(p for p in root.rglob('*.py') if '.git' not in p.parts and '__pycache__' not in p.parts)
    for path in files:
        h.update(str(path.relative_to(root)).encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def discover(args):
    base = args.predictions_root.resolve()
    if not base.is_dir():
        raise ValueError(f'Predictions directory does not exist: {base}')
    dirs = sorted({p.parent for p in base.glob('*/generation_metadata.json')}
                  | {p.parent for p in base.glob('*/failure.json')}
                  | {p.parent for p in base.glob('*/generated.mp4')})
    jobs = []
    for directory in dirs:
        meta = directory / 'generation_metadata.json'
        if not meta.exists():
            if args.scenario:
                raise ValueError(f'Cannot filter incomplete prediction without metadata: {directory}')
            jobs.append({'task_id': safe_id(directory.name), 'error': 'missing_generation_metadata'})
            continue
        data = json.loads(meta.read_text())
        row = data['sample']
        scenario = scenario_name(row)
        if args.scenario and scenario != args.scenario:
            continue
        task = safe_id(row['sample_id'])
        if task != directory.name:
            raise ValueError(f'Task ID does not match prediction directory: {directory}')
        material = row.get('material')
        if material not in SPECS:
            raise ValueError(f'Unsupported material for {task}: {material}')
        video = directory / 'generated.mp4'
        ref = (args.data_root.resolve() / row['reference_sample_dir']).resolve() if args.data_root else Path(data['reference_sample_dir']).resolve()
        if args.data_root and not ref.is_relative_to(args.data_root.resolve()):
            raise ValueError('Reference path escapes --data-root')
        variant = row.get('input_variant')
        if variant is None:
            conditioning = Path(row.get('conditioning_video', ''))
            variant = 'transfer' if 'transfer' in conditioning.parts else 'raw'
        visual = None
        if variant == 'transfer':
            relative = row.get('evaluation_reference_video', row.get('conditioning_video'))
            if not relative:
                raise ValueError(f'{task}: transfer task is missing its reference video path')
            if args.data_root:
                data_root = args.data_root.resolve()
            elif data.get('data_root'):
                data_root = Path(data['data_root']).resolve()
            else:
                # Older generation metadata stores the absolute Raw directory.
                suffix = Path(row['reference_sample_dir'])
                if suffix.is_absolute() or tuple(ref.parts[-len(suffix.parts):]) != suffix.parts:
                    raise ValueError(f'{task}: supply --data-root to resolve transfer reference')
                data_root = ref
                for _ in suffix.parts:
                    data_root = data_root.parent
            visual = (data_root / relative).resolve()
            if Path(relative).is_absolute() or not visual.is_relative_to(data_root):
                raise ValueError('Transfer reference escapes data root')
        error = None
        if not video.is_file():
            error = 'missing_prediction'
        elif digest(video) != data.get('video_sha256'):
            error = 'prediction_hash_mismatch'
        elif not ref.is_dir():
            error = 'missing_reference'
        elif visual is not None and not visual.is_file():
            error = 'missing_transfer_reference'
        elif visual is not None and digest(visual) != data.get('conditioning_sha256'):
            error = 'transfer_reference_hash_mismatch'
        elif row.get('reference_annotations_available') is False:
            error = 'missing_reference_annotations'
        jobs.append(dict(task_id=task, source_scene_id=row.get('source_scene_id', task),
                         material=material, scenario=scenario, input_variant=variant,
                         video=video, reference=ref, visual_reference=visual,
                         reference_protocol='transfer_rgb_raw_annotations_v1' if visual else 'raw_reference_v1',
                         generation_metadata=data, error=error))
    if not jobs:
        raise ValueError('No saved generation tasks found; point --predictions-root at a single model directory')
    models = {j['generation_metadata']['model'] for j in jobs if 'generation_metadata' in j}
    if len(models) > 1:
        raise ValueError('Evaluate one model per invocation')
    return jobs[:args.limit] if args.limit else jobs


def command(args, job, output):
    script = args.metric_root / SPECS[job['material']][0]
    if not script.is_file():
        raise FileNotFoundError(script)
    cmd = [str(args.metric_python), str(script.resolve()), '--gt_sample_dir', str(job.get('evaluation_reference', job['reference'])),
           '--pred_video', str(job['video']), '--output_dir', str(output),
           '--rollout_start_frame', '1', '--spatial_policy', args.spatial_policy]
    if args.masks_root:
        mask = args.masks_root.resolve() / job['task_id']
        if not mask.is_dir():
            raise FileNotFoundError(f'Prediction masks missing: {mask}')
        cmd += ['--generated_masks_dir', str(mask)]
    else:
        if not args.sam2_checkpoint or not args.sam2_model_cfg:
            raise ValueError('Supply --masks-root or both --sam2-checkpoint and --sam2-model-cfg')
        if not args.sam2_checkpoint.is_file():
            raise FileNotFoundError(f'SAM 2 weights not found: {args.sam2_checkpoint}. '
                                    'Place matching weights there or pass --sam2-checkpoint.')
        cmd += ['--sam2_checkpoint', str(args.sam2_checkpoint.resolve()),
                '--sam2_model_cfg', args.sam2_model_cfg, '--sam2_prompt', 'mask']
    if job['material'] == 'rigid':
        cmd += ['--metrics', 'mask', 'ate'] if args.rigid_ate else ['--metrics', 'mask']
        if args.rigid_ate:
            if not args.cotracker_checkpoint or not args.cotracker_checkpoint.is_file():
                raise ValueError('--rigid-ate requires a local --cotracker-checkpoint and compatible GT geometry')
            cmd += ['--cotracker_checkpoint', str(args.cotracker_checkpoint.resolve())]
    elif job['material'] == 'soft':
        cmd += ['--metric_mode', 'fullmetric']
    elif job['material'] == 'liquid':
        cmd += ['--fluid_kind', 'liquid', '--metric_mode', 'fullmetric']
    else:
        cmd += ['--smoke_total']
    return cmd


def result_record(job, summary):
    key = SPECS[job['material']][2]
    score = summary.get(key)
    valid = summary.get(key + '_valid') is True and finite(score)
    return {k: job[k] for k in ('task_id', 'source_scene_id', 'material', 'scenario', 'input_variant')} | {
        'reference_protocol': job.get('reference_protocol', 'legacy_unspecified'),
        'raw_reference': str(job['reference']),
        'visual_reference': str(job.get('visual_reference') or job['reference']),
        'status': 'completed', 'score_field': key, 'score': score if valid else None,
        'score_valid': valid,
        'reason': summary.get(key + '_reason', 'ok' if valid else 'total_unavailable_or_invalid'),
        'protocol': summary.get('protocol'),
        'preprocessing_protocol': summary.get('preprocessing_protocol'),
        'score_protocol': summary.get(key + '_protocol'),
        'generation_config': job['generation_metadata'].get('config'),
    }


def aggregate(records):
    groups = {}
    for row in records:
        group = (row.get('material', 'unknown'), row.get('scenario', 'unknown'), row.get('input_variant', 'unspecified'))
        groups.setdefault(group, []).append(row)
    result = []
    for (material, scenario, variant), rows in sorted(groups.items()):
        protocols = {json.dumps([r.get('protocol'), r.get('preprocessing_protocol'), r.get('score_protocol'), r.get('generation_config'), r.get('reference_protocol')], sort_keys=True)
                     for r in rows if r['status'] == 'completed'}
        sources = {}
        for row in rows:
            sources.setdefault(row.get('source_scene_id', row['task_id']), []).append(row)
        source_scores = []
        for values in sources.values():
            if all(v.get('score_valid') and finite(v.get('score')) for v in values):
                source_scores.append(sum(v['score'] for v in values) / len(values))
        complete = len(source_scores) == len(sources) and len(protocols) == 1
        valid_only = sum(source_scores) / len(source_scores) if source_scores and len(protocols) == 1 else None
        result.append(dict(material=material, scenario=scenario, input_variant=variant,
                           discovered_tasks=len(rows), completed_tasks=sum(x['status'] == 'completed' for x in rows),
                           valid_score_tasks=sum(bool(x.get('score_valid')) for x in rows),
                           discovered_sources=len(sources), valid_sources=len(source_scores),
                           score=valid_only if complete else None, complete=complete,
                           valid_sources_mean=valid_only,
                           reason='mixed_protocols' if len(protocols) > 1 else ('ok' if complete else 'missing_or_invalid_totals')))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--predictions-root', type=Path, required=True, help='Single model directory containing task subdirectories')
    p.add_argument('--metric-root', type=Path, default=ROOT / 'worldModelMetric',
                   help='Local evaluator checkout (default: VidPhysOracle/worldModelMetric)')
    p.add_argument('--metric-python', default=sys.executable, help='Python executable in the evaluator environment')
    p.add_argument('--output-root', type=Path, help='Fresh result directory; default results/MODEL_KEY')
    p.add_argument('--data-root', type=Path, help='Optional data relocation; resolves reference paths from saved task metadata')
    p.add_argument('--scenario', choices=SCENARIOS)
    p.add_argument('--limit', type=int, default=0)
    masks = p.add_mutually_exclusive_group()
    masks.add_argument('--masks-root', type=Path, help='Precomputed prediction mask root, one task ID directory per prediction')
    masks.add_argument('--sam2-checkpoint', type=Path,
                       help='Default: METRIC_ROOT/checkpoints/sam2.1_hiera_large.pt')
    p.add_argument('--sam2-model-cfg', default='configs/sam2.1/sam2.1_hiera_l.yaml',
                   help='Default from upstream smoke guide: SAM 2.1 Hiera Large; override for other checkpoints')
    p.add_argument('--spatial-policy', choices=('strict', 'letterbox', 'center_crop'), default='strict')
    p.add_argument('--rigid-ate', action='store_true', help='Opt in only with complete compatible GT geometry/poses')
    p.add_argument('--cotracker-checkpoint', type=Path,
                   help='With --rigid-ate, default: METRIC_ROOT/checkpoints/scaled_offline.pth')
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    if args.limit < 0:
        p.error('--limit must be nonnegative')
    args.metric_root = args.metric_root.resolve()
    if not args.metric_root.is_dir():
        p.error('--metric-root must exist')
    if not args.masks_root and args.sam2_checkpoint is None:
        args.sam2_checkpoint = args.metric_root / 'checkpoints/sam2.1_hiera_large.pt'
    if args.rigid_ate and args.cotracker_checkpoint is None:
        args.cotracker_checkpoint = args.metric_root / 'checkpoints/scaled_offline.pth'
    jobs = discover(args)
    root = (args.output_root or ROOT / 'results' / args.predictions_root.resolve().name).resolve()
    records = []
    failures = False
    code_hash = evaluator_hash(args.metric_root)
    # Reference annotations are trusted inputs: their contents are not hashed by this wrapper.
    for job in jobs:
        if job.get('error'):
            failures = True
            records.append({k: v for k, v in job.items() if k not in ('generation_metadata', 'video', 'reference', 'visual_reference')} |
                           {'status': 'failed', 'score': None, 'score_valid': False, 'reason': job['error']})
            print('INVALID', job['task_id'], job['error'])
            continue
        output = root / 'per_sample' / job['task_id']
        prepare_cmd = None
        if job['visual_reference'] is not None:
            job['evaluation_reference'] = output / '_reference'
            prepare_cmd = [str(args.metric_python), str(ROOT/'scripts/prepare_evaluation_reference.py'),
                           '--metric-root', str(args.metric_root), '--raw-reference', str(job['reference']),
                           '--transfer-video', str(job['visual_reference']),
                           '--output', str(job['evaluation_reference']), '--transform',
                           job['generation_metadata']['sample'].get('conditioning_transform', 'identity')]
            print('PREPARE_REFERENCE', job['task_id'], json.dumps(prepare_cmd))
        cmd = command(args, job, output)
        print('EVALUATE', job['task_id'], json.dumps(cmd))
        if args.dry_run:
            continue
        # Fresh outputs prevent stale evaluator artifacts from masquerading as new results.
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / 'invocation.json', {'command': cmd, 'evaluator_source_sha256': code_hash,
                   'reference_preparation_command': prepare_cmd,
                   'reference_preparer_sha256': digest(ROOT/'scripts/prepare_evaluation_reference.py'),
                   'reference_protocol': job['reference_protocol'],
                   'raw_reference': str(job['reference']),
                   'visual_reference': str(job['visual_reference']) if job['visual_reference'] else None,
                   'wrapper_source_sha256': digest(__file__), 'generation_fingerprint': job['generation_metadata']['fingerprint']})
        try:
            with (output / 'evaluation.log').open('w') as log:
                if prepare_cmd:
                    subprocess.run(prepare_cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
                subprocess.run(cmd, cwd=args.metric_root, stdout=log, stderr=subprocess.STDOUT, check=True)
            summary_file = output / SPECS[job['material']][1]
            summary = json.loads(summary_file.read_text())
            record = result_record(job, summary)
            if not record['score_valid']:
                print('NO_VALID_TOTAL', job['task_id'], record['reason'])
            records.append(record)
        except Exception as exc:
            failures = True
            records.append({k: job[k] for k in ('task_id', 'source_scene_id', 'material', 'scenario', 'input_variant')} |
                           {'status': 'failed', 'score': None, 'score_valid': False, 'reason': str(exc)})
    if args.dry_run:
        if failures:
            raise SystemExit(1)
        return
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / 'per_sample.json', records)
    scenarios = aggregate(records)
    write_json(root / 'summary.json', {
        'aggregation_protocol': 'local_source_macro_v1',
        'note': 'Local summary, not a certified paper/leaderboard protocol. Coverage is over discovered generation outputs only; tasks never started cannot be counted.',
        'evaluator_source_sha256': code_hash, 'scenarios': scenarios, 'overall_score': None})
    with (root / 'per_scenario.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(scenarios[0]))
        writer.writeheader()
        writer.writerows(scenarios)
    print('RESULTS', root)
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
