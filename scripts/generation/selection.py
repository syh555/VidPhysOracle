"""Select generation tasks from a dataset's explicit manifest."""
from pathlib import Path
import hashlib
import json

SCENARIOS = (
    'falling_objects', 'rolling_objects', 'dominoes',
    'falling_objects_on_soft_pad', 'gravity_draping_flag', 'gravity_tightening_soft_rope',
    'rigid_objects_in_water_tank', 'draining_tank', 'u_connector',
    'gas_smoke_stack', 'impact_smoke_dispersion', 'gas_flame_heating',
)


def scenario_name(row):
    value = row.get('scenario', '')
    for prefix in ('rigid-', 'soft-', 'fluid-', 'liquid-', 'gas-'):
        if value.startswith(prefix):
            value = value[len(prefix):]
            break
    if value in SCENARIOS:
        return value
    source_id = row.get('source_scene_id', row.get('sample_id', ''))
    for name in sorted(SCENARIOS, key=len, reverse=True):
        suffix = source_id.removeprefix(name + '_')
        if source_id.startswith(name + '_') and suffix.isdigit():
            return name
    raise ValueError(f'Unknown scenario in manifest entry: {source_id}')


def is_example_inventory(rows):
    return (isinstance(rows, list) and bool(rows)
            and all('illustrative' in row.get('purpose', '') for row in rows))


def resolve_dataset_root(args, repo):
    if args.data_root:
        return args.data_root.resolve()
    target = repo / ('example_data' if args.dataset == 'example' else 'data')
    if target.is_dir():
        if args.dataset == 'full':
            index = target / 'manifest.json'
            if index.is_file() and is_example_inventory(json.loads(index.read_text())):
                raise ValueError('data/ contains illustrative examples, not the full dataset. '
                                 'Use --dataset example or download full data before using --dataset full.')
        return target
    # Compatibility with the sample folder distributed before the two-root protocol.
    legacy = repo / 'data/manifest.json'
    if args.dataset == 'example' and legacy.is_file():
        if is_example_inventory(json.loads(legacy.read_text())):
            print('NOTICE: using legacy example directory data/; new downloads should use example_data/.')
            return legacy.parent
    raise FileNotFoundError(f'Dataset directory not found: {target}')


def select_tasks(args, repo):
    root = resolve_dataset_root(args, repo)
    index = root / 'manifest.json'
    if not index.is_file():
        raise FileNotFoundError(f'Dataset requires an explicit manifest: {index}')
    inventory = json.loads(index.read_text())
    if not isinstance(inventory, list) or not inventory:
        raise ValueError('Dataset manifest must be a nonempty JSON list of source instances')
    if args.dataset == 'full' and is_example_inventory(inventory):
        raise ValueError('--dataset full cannot use the illustrative example inventory')
    selected = [row for row in inventory if scenario_name(row) == args.scenario]
    if not selected:
        raise ValueError(f'No {args.scenario} samples in {root}')
    selected.sort(key=lambda row: row.get('source_scene_id', row['sample_id']))
    examples = {}
    if args.dataset == 'example':
        demo_path = repo / 'manifests/generation.examples.json'
        if demo_path.exists():
            examples = {row['source_scene_id']: row for row in json.loads(demo_path.read_text())}
    rows = []
    sources = set()
    for item in selected:
        source_id = item.get('source_scene_id', item['sample_id'])
        if source_id in sources:
            raise ValueError(f'Duplicate source instance in dataset manifest: {source_id}')
        sources.add(source_id)
        material = item.get('material')
        if material is None:
            prefix = item.get('scenario', '').split('-', 1)[0]
            material = {'fluid': 'liquid'}.get(prefix, prefix)
        if material not in ('rigid', 'soft', 'liquid', 'gas'):
            raise ValueError(f'{source_id}: missing or unsupported material: {material}')
        raw = item.get('raw_video', item.get('reference_video'))
        ref = item.get('reference_sample_dir')
        if not raw or not ref:
            raise ValueError(f'{source_id}: raw/reference_video and reference_sample_dir are required')
        transfers = item.get('transfer_videos')
        if transfers is None:
            transfers = [item['transfer_video']] if item.get('transfer_video') else []
        if not isinstance(transfers, list) or any(not isinstance(x, str) for x in transfers):
            raise ValueError(f'{source_id}: transfer_videos must be a list of relative paths')
        if transfers and item.get('transfer_status', 'retained') != 'retained':
            transfers = []
        if args.input == 'transfer' and not transfers:
            raise ValueError(f'{source_id}: no retained transfer; use --input raw or auto')
        use_transfer = args.input != 'raw' and bool(transfers)
        videos = sorted(transfers) if use_transfer else [raw]
        example = examples.get(source_id, {})
        prompt = item.get('prompt', example.get('prompt'))
        if not isinstance(prompt, str):
            raise ValueError(f'{source_id}: missing generation prompt in dataset manifest')
        for video in videos:
            if use_transfer:
                original = item.get('transfer_source_filename', Path(video).name)
                # Include a path digest to avoid colliding named variants or generic transfer.mp4 names.
                variant = Path(original).stem
                suffix = hashlib.sha256(video.encode()).hexdigest()[:8]
                task_id = f'{source_id}__transfer__{variant}__{suffix}'
            else:
                task_id = f'{source_id}__raw'
            seed = item.get('seed')
            if seed is None:
                seed = int.from_bytes(hashlib.sha256(task_id.encode()).digest()[:4], 'big')
            rows.append(dict(
                sample_id=task_id, source_scene_id=source_id, scenario=args.scenario, material=material,
                dataset=args.dataset, input_variant='transfer' if use_transfer else 'raw',
                conditioning_video=video,
                conditioning_transform=item.get('transfer_conditioning_transform',
                    'pad_1280x704_to_1280x720') if use_transfer else item.get('raw_conditioning_transform', 'identity'),
                reference_sample_dir=ref, reference_video=raw,
                evaluation_reference_video=video, prompt=prompt, seed=seed,
                reference_annotations_available=item.get('reference_annotations_available'),
                selection_protocol='dataset_selection_v1',
                prompt_source='dataset_manifest' if 'prompt' in item else 'example_demonstration',
                purpose=item.get('purpose', 'dataset selection'),
            ))
    return root, rows
