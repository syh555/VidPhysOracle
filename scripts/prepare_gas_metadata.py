"""Adapt released raw gas exports to worldModelMetric's smoke metadata contract.

Keeps raw scene files and pixels unchanged. Occluder policies are explicit by
scenario; only smoke is declared as an evaluated object.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parents[1]
POLICIES = {
    'gas_smoke_stack': ['container'],
    'smoke_stack': ['container'],
    'impact_smoke_dispersion': ['impact_body'],
    'gas_flame_heating': ['container', 'body'],
    'flame_heating': ['container', 'body'],
}


def load(path):
    return json.loads(path.read_text())


def checked_path(root, value):
    path = (root / value).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f'Path escapes sample directory: {value}')
    return path


def validate_pngs(folder, count, width, height):
    files = sorted(folder.glob('*.png'))
    expected = [f'frame_{i:04d}.png' for i in range(count)]
    if [p.name for p in files] != expected:
        raise ValueError(f'Expected complete frame_0000..frame_{count-1:04d} opacity sequence in {folder}')
    for path in files:
        with path.open('rb') as stream:
            header = stream.read(29)
        if len(header) != 29 or header[:8] != b'\x89PNG\r\n\x1a\n' or header[12:16] != b'IHDR':
            raise ValueError(f'Invalid PNG header: {path}')
        w, h, bits, color = struct.unpack('>IIBB', header[16:26])
        if (w, h) != (width, height) or bits not in (8, 16) or color != 0:
            raise ValueError(f'Expected grayscale uint8/uint16 opacity at {width}x{height}: {path}')


def build_metadata(reference, scenario):
    if scenario not in POLICIES:
        raise ValueError(f'No reviewed occluder policy for {scenario}')
    reference = reference.resolve()
    runtime_path = reference / 'runtime_scene.json'
    ids_path = reference / 'render_assets/mask_ids.json'
    pass_path = reference / 'render_assets/pass_metadata.json'
    runtime, ids, passes = load(runtime_path), load(ids_path), load(pass_path)
    render = runtime['render']
    width, height = render['resolution']
    fps, count = render['fps'], render['frame_count']
    if not isinstance(fps, (int, float)) or fps <= 0 or type(count) is not int or count < 2:
        raise ValueError('Render FPS and frame count must be positive')
    mask = passes['mask']
    if mask.get('encoding') != 'opacity_0_1' or mask.get('occlusion') != 'depth_ordered':
        raise ValueError('Requires depth-ordered opacity_0_1 passes')
    if mask.get('dtype') not in ('uint8', 'uint16'):
        raise ValueError('Only uint8/uint16 opacity passes are supported')
    if float(mask.get('truncation_floor', -1)) != 0.002:
        raise ValueError('Unexpected opacity truncation floor; verify evaluator protocol')
    if mask['ids'] != ids:
        raise ValueError('Object ID maps disagree between mask_ids and pass_metadata')
    by_name = {}
    for key, name in ids.items():
        if name in by_name:
            raise ValueError(f'Duplicate object label: {name}')
        by_name[name] = key
    labels = ['smoke'] + POLICIES[scenario]
    paths = {}
    for label in labels:
        if label not in by_name:
            raise ValueError(f'Missing {label} opacity channel')
        index = by_name[label]
        relative = mask['paths'][index]
        validate_pngs(checked_path(reference, relative), count, width, height)
        paths[label] = relative
    rgb = checked_path(reference, 'frames/rgb')
    expected = [f'frame_{i:04d}.png' for i in range(count)]
    if sorted(p.name for p in rgb.glob('*.png')) != expected:
        raise ValueError('Incomplete RGB reference sequence')
    video_name = render.get('video_name', 'render.mp4')
    if not checked_path(reference, video_name).is_file():
        raise ValueError('Missing reference video')
    sources = {str(p.relative_to(reference)): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in (runtime_path, ids_path, pass_path)}
    return {
        'fps': fps, 'width': width, 'height': height, 'num_frames': count,
        'objects': [{'obj_id': int(by_name['smoke']), 'name': 'smoke'}],
        'fluid_kind': 'smoke', 'rgb_dir': 'frames/rgb', 'render_video': video_name,
        'smoke_opacity_dir': paths['smoke'],
        'opacity_pass_metadata': 'render_assets/pass_metadata.json',
        'smoke_occluder_opacity_dirs': [paths[x] for x in POLICIES[scenario]],
        'adapter_protocol': 'vidphysoracle_gas_metadata_v1',
        'adapter_sources_sha256': sources,
        'adapter_occluder_labels': POLICIES[scenario],
        'adapter_exclusion_note': 'Background/platform and separate flame channels are not automatically treated as smoke occluders. Actor exclusions use the evaluator opacity threshold.',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT/'example_data')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    root = args.data_root.resolve()
    inventory = load(root/'manifest.json')
    plans = []
    for row in inventory:
        if row.get('material') != 'gas':
            continue
        scenario = row['scenario'].removeprefix('gas-')
        reference = checked_path(root, row['reference_sample_dir'])
        metadata = build_metadata(reference, scenario)
        target = reference/'metadata.json'
        if target.exists() and load(target) != metadata:
            raise ValueError(f'Existing metadata differs; review before replacing: {target}')
        plans.append((target, metadata))
    if not plans:
        raise ValueError('No gas samples in dataset manifest')
    # Validate every sample before writing any metadata.
    for target, metadata in plans:
        if not args.dry_run and not target.exists():
            tmp = target.with_suffix('.json.tmp')
            tmp.write_text(json.dumps(metadata, indent=2)+'\n')
            tmp.replace(target)
        print('VALIDATED' if args.dry_run else 'READY', target,
              'smoke=', metadata['smoke_opacity_dir'], 'occluders=', metadata['adapter_occluder_labels'])


if __name__ == '__main__':
    main()
