"""Build a reference view with transferred RGB and unchanged Raw annotations.

Executed in the worldModelMetric environment. Source data is never modified.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys


def prepare(raw, transfer, output, transform):
    import cv2
    from io_utils import load_gt_sample
    sample = load_gt_sample(raw)
    cap = cv2.VideoCapture(str(transfer))
    try:
        if not cap.isOpened():
            raise ValueError(f'Cannot decode transfer reference: {transfer}')
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps > 0:
            raise ValueError('Transfer reference has invalid FPS')
        # The reference timeline is defined by Raw annotation timestamps.
        indices = [round(i * fps / sample.fps) for i in range(sample.num_frames)]
        output.mkdir(parents=True, exist_ok=False)
        for source in raw.iterdir():
            if source.name not in ('metadata.json', '_transfer_rgb'):
                (output / source.name).symlink_to(source, target_is_directory=source.is_dir())
        rgb = output / '_transfer_rgb'
        rgb.mkdir()
        frame_idx = 0
        target_idx = 0
        native_size = None
        while target_idx < len(indices):
            ok, frame = cap.read()
            if not ok:
                raise ValueError('Transfer video does not cover the complete Raw reference timeline')
            native_size = (frame.shape[1], frame.shape[0])
            if frame_idx == indices[target_idx]:
                if transform == 'pad_1280x704_to_1280x720':
                    if native_size != (1280, 704):
                        raise ValueError(f'Expected 1280x704 transfer, got {native_size}')
                    frame = cv2.copyMakeBorder(frame, 8, 8, 0, 0, cv2.BORDER_CONSTANT, value=0)
                elif transform != 'identity':
                    raise ValueError(f'Unsupported reference transform: {transform}')
                if abs(frame.shape[1] / frame.shape[0] - sample.width / sample.height) > 1e-3:
                    raise ValueError('Transfer/Raw aspect ratio mismatch after declared conditioning transform')
                frame = cv2.resize(frame, (sample.width, sample.height), interpolation=cv2.INTER_LINEAR)
                while target_idx < len(indices) and indices[target_idx] == frame_idx:
                    if not cv2.imwrite(str(rgb / f'{target_idx:06d}.png'), frame):
                        raise RuntimeError('Failed to write reference RGB frame')
                    target_idx += 1
            frame_idx += 1
        meta = dict(sample.metadata)
        meta.update(rgb_dir='_transfer_rgb', render_video=str(transfer))
        protocol = {'name': 'transfer_rgb_raw_annotations_v1', 'raw_sample_dir': str(raw),
                    'transfer_video': str(transfer), 'transfer_sha256': hashlib.sha256(transfer.read_bytes()).hexdigest(),
                    'conditioning_transform': transform, 'native_size': list(native_size),
                    'target_size': [sample.width, sample.height], 'transfer_fps': fps,
                    'reference_fps': sample.fps, 'num_frames': sample.num_frames,
                    'temporal_mapping': 'nearest_timestamp_python_round', 'source_frame_indices': indices,
                    'spatial_mapping': 'declared_conditioning_transform_then_bilinear_resize_to_raw_grid',
                    'annotation_source': 'unchanged_raw'}
        meta['evaluation_reference'] = protocol
        (output / 'metadata.json').write_text(json.dumps(meta, indent=2)+'\n')
        (output / 'reference_protocol.json').write_text(json.dumps(protocol, indent=2)+'\n')
        return protocol
    finally:
        cap.release()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--metric-root', type=Path, required=True)
    p.add_argument('--raw-reference', type=Path, required=True)
    p.add_argument('--transfer-video', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--transform', required=True, choices=('identity','pad_1280x704_to_1280x720'))
    args = p.parse_args()
    sys.path.insert(0, str(args.metric_root.resolve()))
    prepare(args.raw_reference.resolve(), args.transfer_video.resolve(), args.output.resolve(), args.transform)


if __name__ == '__main__':
    main()
