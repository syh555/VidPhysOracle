"""Exercise evaluator subprocess handoff and aggregation without model weights."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('evaluation_wrapper', ROOT / 'scripts/evaluate.py')
evaluation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluation)


class EvaluationTests(unittest.TestCase):
    def record(self, task, source, score, valid=True, variant='transfer'):
        return dict(task_id=task, source_scene_id=source, material='soft', scenario='falling_objects_on_soft_pad',
                    input_variant=variant, status='completed', score_valid=valid, score=score,
                    protocol='soft_v3', preprocessing_protocol='v2', score_protocol={'name': 'total_v2'})

    def test_source_macro_not_variant_weighted(self):
        result = evaluation.aggregate([self.record('a1', 'a', 10), self.record('a2', 'a', 30), self.record('b', 'b', 80)])
        self.assertEqual(result[0]['score'], 50)

    def test_invalid_or_missing_total_not_silently_dropped(self):
        result = evaluation.aggregate([self.record('a', 'a', 10), self.record('b', 'b', None, False)])
        self.assertIsNone(result[0]['score'])
        self.assertEqual(result[0]['valid_sources_mean'], 10)
        self.assertFalse(result[0]['complete'])

    def test_mixed_protocols_rejected_and_variants_separate(self):
        a, b = self.record('a', 'a', 10), self.record('b', 'b', 80)
        b['protocol'] = 'different'
        result = evaluation.aggregate([a, b])[0]
        self.assertIsNone(result['score'])
        self.assertEqual(result['reason'], 'mixed_protocols')
        b['input_variant'] = 'raw'
        self.assertEqual(len(evaluation.aggregate([a, b])), 2)

    def test_transfer_reference_relocation_and_integrity(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base/'relocated'
            raw = root/'raw/rigid/dominoes/dominoes_0000'
            raw.mkdir(parents=True)
            transfer = root/'transfer/rigid/dominoes/dominoes_0000/appearance_00.mp4'
            transfer.parent.mkdir(parents=True)
            transfer.write_bytes(b'original transfer')
            task = 'dominoes_0000__transfer'
            folder = base/'predictions/model'/task
            folder.mkdir(parents=True)
            video = folder/'generated.mp4'
            video.write_bytes(b'prediction')
            metadata = dict(model='model', reference_sample_dir='/old/raw',
                            data_root='/old/root', conditioning_sha256=evaluation.digest(transfer),
                            video_sha256=evaluation.digest(video), sample=dict(
                                sample_id=task, source_scene_id='dominoes_0000', material='rigid',
                                scenario='dominoes', input_variant='transfer',
                                reference_sample_dir=str(raw.relative_to(root)),
                                conditioning_video=str(transfer.relative_to(root))))
            (folder/'generation_metadata.json').write_text(json.dumps(metadata))
            args = SimpleNamespace(predictions_root=folder.parent, data_root=root, scenario=None, limit=0)
            job = evaluation.discover(args)[0]
            self.assertIsNone(job['error'])
            self.assertEqual(job['reference'], raw.resolve())
            self.assertEqual(job['visual_reference'], transfer.resolve())
            self.assertEqual(job['reference_protocol'], 'transfer_rgb_raw_annotations_v1')
            # Legacy metadata can recover the original data root from the Raw suffix.
            metadata.pop('data_root')
            metadata['reference_sample_dir'] = str(raw)
            (folder/'generation_metadata.json').write_text(json.dumps(metadata))
            args.data_root = None
            self.assertEqual(evaluation.discover(args)[0]['visual_reference'], transfer.resolve())
            transfer.write_bytes(b'tampered')
            self.assertEqual(evaluation.discover(args)[0]['error'], 'transfer_reference_hash_mismatch')

    def test_reference_protocols_cannot_be_silently_mixed(self):
        a, b = self.record('a', 'a', 10), self.record('b', 'b', 20)
        a['reference_protocol'] = 'transfer_rgb_raw_annotations_v1'
        b['reference_protocol'] = 'raw_reference_v1'
        self.assertEqual(evaluation.aggregate([a,b])[0]['reason'], 'mixed_protocols')

    def test_external_cli_handoff_and_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            pred = base / 'predictions/model'
            metric = base / 'metric'
            metric.mkdir()
            ref = base / 'reference'
            ref.mkdir()
            masks = base / 'masks'
            materials = [('rigid','dominoes'), ('soft','falling_objects_on_soft_pad'), ('liquid','draining_tank'), ('gas','gas_smoke_stack')]
            for material, scenario in materials:
                task = scenario + '_0000__raw'
                folder = pred / task
                folder.mkdir(parents=True)
                video = folder / 'generated.mp4'
                video.write_bytes(b'test generated video')
                (masks / task).mkdir(parents=True)
                meta = dict(model='model', fingerprint='original', reference_sample_dir=str(ref),
                            video_sha256=evaluation.digest(video),
                            sample=dict(sample_id=task, source_scene_id=scenario+'_0000', material=material,
                                        scenario=scenario, input_variant='raw', reference_sample_dir='reference'))
                (folder/'generation_metadata.json').write_text(json.dumps(meta))
                script, output, score = evaluation.SPECS[material]
                # Fixture stands in for an external evaluator, checking CLI routing.
                body = '''import argparse,json
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--gt_sample_dir',required=True)
p.add_argument('--pred_video',required=True)
p.add_argument('--output_dir',required=True)
p.add_argument('--generated_masks_dir',required=True)
a,extra=p.parse_known_args()
assert Path(a.gt_sample_dir).is_dir()
assert Path(a.pred_video).is_file()
assert Path(a.generated_masks_dir).is_dir()
'''
                summary = {'protocol': material+'_v1', score: 70, score+'_valid': True}
                (metric/script).write_text(body+f"Path(a.output_dir, {output!r}).write_text(json.dumps({summary!r}))\n")
            cmd = [sys.executable, str(ROOT/'scripts/evaluate.py'), '--predictions-root', str(pred),
                   '--metric-root', str(metric), '--masks-root', str(masks), '--output-root', str(base/'result')]
            dry = subprocess.run(cmd+['--dry-run'],capture_output=True,text=True)
            self.assertEqual(dry.returncode,0,dry.stderr)
            self.assertFalse((base/'result').exists())
            checkpoints = metric / 'checkpoints'
            checkpoints.mkdir()
            (checkpoints/'sam2.1_hiera_large.pt').write_bytes(b'fixture checkpoint')
            (checkpoints/'scaled_offline.pth').write_bytes(b'fixture tracker')
            default_cmd = list(cmd)
            mask_index = default_cmd.index('--masks-root')
            del default_cmd[mask_index:mask_index+2]
            defaults = subprocess.run(default_cmd+['--rigid-ate','--dry-run'], capture_output=True, text=True)
            self.assertEqual(defaults.returncode, 0, defaults.stderr)
            self.assertIn(str(checkpoints/'sam2.1_hiera_large.pt'), defaults.stdout)
            self.assertIn(str(checkpoints/'scaled_offline.pth'), defaults.stdout)
            result = subprocess.run(cmd,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            report = json.loads((base/'result/summary.json').read_text())
            self.assertEqual(len(report['scenarios']),4)
            self.assertTrue(all(x['score']==70 for x in report['scenarios']))
            self.assertIsNone(report['overall_score'])
            # Existing outputs cannot be silently reused.
            rerun = subprocess.run(cmd,capture_output=True,text=True)
            self.assertNotEqual(rerun.returncode,0)
            # Tampered model output must fail preflight.
            next(pred.glob('*/generated.mp4')).write_bytes(b'changed')
            invalid = subprocess.run(cmd+['--dry-run'],capture_output=True,text=True)
            self.assertNotEqual(invalid.returncode,0)


if __name__ == '__main__':
    unittest.main()
