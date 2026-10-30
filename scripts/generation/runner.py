"""Portable manifest, provenance and output contract; GPU imports are lazy."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MODELS = ('wan22_ti2v', 'wan21_i2v', 'wan22_i2v', 'cosmos25', 'cosmos3', 'hunyuan15', 'cogvideox15')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def data_path(root, value):
    p = Path(value)
    if p.is_absolute():
        raise ValueError('Manifest data paths must be relative to --data-root')
    p = (root / p).resolve()
    if not p.is_relative_to(root) or not p.exists():
        raise ValueError(f'Missing or escaping data path: {value}')
    return p


def safe_id(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', value):
        raise ValueError(f'Unsafe sample_id: {value!r}')
    return value


def load_jobs(args, config, rows=None):
    root = args.data_root.resolve()
    rows = read_json(args.manifest) if rows is None else rows
    if not isinstance(rows, list) or not rows:
        raise ValueError('Manifest must be a nonempty JSON list')
    seen = set()
    jobs = []
    for row in rows:
        name = safe_id(row['sample_id'])
        if name in seen:
            raise ValueError(f'Duplicate sample_id: {name}')
        seen.add(name)
        if not isinstance(row.get('prompt'), str):
            raise ValueError('Every entry requires an explicit prompt (empty string allowed)')
        if type(row.get('seed')) is not int or not 0 <= row['seed'] < 2**63:
            raise ValueError('Every entry requires an integer seed in [0, 2**63)')
        if bool(row.get('first_frame')) == bool(row.get('conditioning_video')):
            raise ValueError('Supply exactly one of first_frame or conditioning_video')
        source = data_path(root, row.get('first_frame') or row['conditioning_video'])
        reference = data_path(root, row['reference_sample_dir'])
        if not reference.is_dir() or not source.is_file():
            raise ValueError('Reference must be a directory; conditioning input must be a file')
        policy = row.get('conditioning_transform', 'identity')
        if policy not in ('identity', 'pad_1280x704_to_1280x720'):
            raise ValueError(f'Unknown conditioning transform: {policy}')
        contract = {
            'schema_version': 1, 'model': args.model,
            'model_path': str(args.model_path.resolve()), 'config': config,
            'backend_source_sha256': digest(Path(__file__).with_name('backends.py')),
            'runner_source_sha256': digest(__file__),
            'runtime_root': str(args.runtime_root.resolve()) if args.runtime_root else None,
            'sample': row, 'conditioning_sha256': digest(source),
            'reference_sample_dir': str(reference),
            'data_root': str(root), 'conditioning_source': str(source),
        }
        fingerprint = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
        out = args.output_root.resolve() / args.model / name
        jobs.append((source, row, contract, fingerprint, out))
    return jobs[:args.limit] if args.limit else jobs


def condition_image(source, row):
    from PIL import Image, ImageOps
    if row.get('first_frame'):
        image = Image.open(source).convert('RGB')
    else:
        import cv2
        cap = cv2.VideoCapture(str(source))
        try:
            ok, frame = cap.read()
        finally:
            cap.release()
        if not ok:
            raise ValueError(f'Cannot decode frame 0: {source}')
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if row.get('conditioning_transform') == 'pad_1280x704_to_1280x720':
        if image.size != (1280, 704):
            raise ValueError(f'Padding requires 1280x704, got {image.size}')
        image = ImageOps.expand(image, border=(0, 8, 0, 8), fill='black')
    return image


def video_info(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    count = 0
    size = None
    fps = cap.get(cv2.CAP_PROP_FPS)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            current = (frame.shape[1], frame.shape[0])
            if size is not None and size != current:
                raise ValueError('Inconsistent video frame sizes')
            size = current
            count += 1
    finally:
        cap.release()
    return {'frames': count, 'fps': fps, 'size': size}


def validate_video(path, config):
    info = video_info(path)
    if (info['frames'] != config['num_frames'] or info['size'] != (config['width'], config['height'])
            or not math.isclose(info['fps'], config['fps'], abs_tol=.02)):
        raise ValueError(f'Video integrity check failed: {info}')
    return info


def write_json(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def main(model=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if model is None:
        parser.add_argument('--model', required=True, choices=MODELS)
    from selection import SCENARIOS, select_tasks
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--dataset', choices=('example', 'full'), help='example_data/ or data/')
    source.add_argument('--manifest', type=Path, help='Advanced: explicit generation manifest')
    parser.add_argument('--scenario', choices=SCENARIOS, help='One of the twelve scenarios; required with --dataset')
    parser.add_argument('--input', choices=('raw', 'transfer', 'auto'), default='auto', help='Conditioning video selection (default: auto)')
    parser.add_argument('--data-root', type=Path, help='Advanced: override dataset root')
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--runtime-root', type=Path, help='Optional local framework checkout added to Python import path')
    parser.add_argument('--output-root', type=Path, default=REPO / 'predictions')
    parser.add_argument('--config', type=Path, help='Complete model config; defaults to configs/generation/MODEL.json')
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--dry-run', action='store_true', help='Validate paths/manifests without loading GPU dependencies')
    args = parser.parse_args()
    if model:
        args.model = model
    if args.limit < 0:
        parser.error('--limit must be nonnegative')
    if not args.model_path.is_dir():
        parser.error('--model-path must be an existing local checkpoint directory')
    if args.runtime_root and not args.runtime_root.is_dir():
        parser.error('--runtime-root must be an existing checkout directory')
    config = read_json(args.config or REPO / 'configs/generation' / (args.model + '.json'))
    for key in ('width', 'height', 'num_frames', 'steps', 'fps'):
        if type(config.get(key)) is not int or config[key] <= 0:
            raise ValueError(f'Config {key} must be a positive integer')
    if (config['num_frames'] - 1) % 4:
        raise ValueError('num_frames must be 4n+1 for these adapters')
    if args.dataset:
        if not args.scenario:
            parser.error('--scenario is required with --dataset')
        args.data_root, rows = select_tasks(args, REPO)
    else:
        if args.scenario or any(x == '--input' or x.startswith('--input=') for x in sys.argv):
            parser.error('--scenario/--input require --dataset; explicit manifests already fix inputs')
        args.data_root = args.data_root or REPO / 'data'
        rows = None
    jobs = load_jobs(args, config, rows)
    pending = []
    for job in jobs:
        source, row, contract, fingerprint, out = job
        video, meta = out / 'generated.mp4', out / 'generation_metadata.json'
        if video.exists() or meta.exists():
            if not (video.is_file() and meta.is_file()):
                raise ValueError(f'Incomplete existing result; move it aside before rerunning: {out}')
            old = read_json(meta)
            if old.get('fingerprint') != fingerprint or old.get('video_sha256') != digest(video):
                raise ValueError(f'Existing result differs; use a new output root: {out}')
            if not args.dry_run:
                validate_video(video, config)
            print('SKIP', row['sample_id'])
        else:
            pending.append(job)
            print('PLAN', row['sample_id'], '->', video)
    if args.dry_run or not pending:
        return
    from backends import build_backend
    backend = build_backend(args, config)
    try:
        for source, row, contract, fingerprint, out in pending:
            out.mkdir(parents=True, exist_ok=True)
            # Exclusive claim prevents concurrent workers from overwriting a sample.
            lock = out / '.generation.lock'
            with lock.open('x'):
                pass
            temporary = out / 'generated.tmp.mp4'
            try:
                if (out / 'generated.mp4').exists() or (out / 'generation_metadata.json').exists():
                    raise ValueError('Result appeared after preflight; refusing overwrite')
                image = condition_image(source, row)
                image.save(out / 'conditioning.png')
                backend(image, row, temporary)
                info = validate_video(temporary, config)
                versions = {}
                for package in ('torch', 'diffusers', 'diffsynth', 'fastvideo', 'transformers'):
                    try:
                        versions[package] = importlib.metadata.version(package)
                    except importlib.metadata.PackageNotFoundError:
                        pass
                metadata = {**contract, 'fingerprint': fingerprint, 'video_info': info,
                            'video_sha256': digest(temporary), 'package_versions': versions}
                temporary.replace(out / 'generated.mp4')
                write_json(out / 'generation_metadata.json', metadata)
                (out / 'failure.json').unlink(missing_ok=True)
                print('SAVED', row['sample_id'])
            except Exception as exc:
                write_json(out / 'failure.json', {'sample_id': row['sample_id'], 'error': str(exc)})
                raise
            finally:
                temporary.unlink(missing_ok=True)
                lock.unlink(missing_ok=True)
    finally:
        close = getattr(backend, 'close', None)
        if close:
            close()


if __name__ == '__main__':
    main()
