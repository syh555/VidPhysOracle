"""CPU-only contract tests; no claim of GPU model validation."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts/generation'))
SPEC = importlib.util.spec_from_file_location('generation_runner', ROOT / 'scripts/generation/runner.py')
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / 'reference').mkdir()
        (self.root / 'model').mkdir()
        (self.root / 'frame.png').write_bytes(b'fixture image')
        self.rows = [dict(sample_id='case_00', first_frame='frame.png', reference_sample_dir='reference', prompt='', seed=42)]
        self.manifest = self.root / 'manifest.json'
        self.save()

    def save(self):
        self.manifest.write_text(json.dumps(self.rows))

    def command(self, model='wan22_ti2v'):
        return [sys.executable, str(ROOT / f'scripts/generation/generate_{model}.py'),
                '--manifest', str(self.manifest), '--data-root', str(self.root),
                '--model-path', str(self.root / 'model'), '--output-root', str(self.root / 'predictions')]

    def test_all_seven_cpu_dry_runs(self):
        for model in runner.MODELS:
            result = subprocess.run(self.command(model) + ['--dry-run'], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('PLAN case_00', result.stdout)
            self.assertFalse((self.root / 'predictions').exists())

    def test_all_seven_dataset_cli_and_limit(self):
        inventory = [dict(sample_id='dominoes_0000', scenario='rigid-dominoes',
                          reference_video='frame.png', reference_sample_dir='reference',
                          prompt='prompt', transfer_videos=['frame.png', 'second.png'])]
        (self.root / 'second.png').write_bytes(b'second input')
        (self.root / 'manifest.json').write_text(json.dumps(inventory))
        for model in runner.MODELS:
            command = self.command(model)
            i = command.index('--manifest')
            command[i:i+2] = ['--dataset', 'example', '--scenario', 'dominoes', '--input', 'transfer']
            result = subprocess.run(command + ['--limit', '1', '--dry-run'], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.count('PLAN '), 1)
        self.save()

    def test_bad_manifests_rejected(self):
        for changes in [dict(sample_id='../escape'), dict(first_frame='../frame.png'), dict(seed=None),
                        dict(conditioning_video='video.mp4'), dict(prompt=None)]:
            with self.subTest(changes=changes):
                original = dict(self.rows[0])
                self.rows[0].update(changes)
                self.save()
                result = subprocess.run(self.command() + ['--dry-run'], capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.rows[0] = original
        self.rows *= 2
        self.save()
        self.assertNotEqual(subprocess.run(self.command() + ['--dry-run'], capture_output=True).returncode, 0)

    def test_output_resume_and_changed_prompt_protection(self):
        class FakeImage:
            def save(self, path):
                Path(path).write_bytes(b'image')
        def build(args, config):
            def generate(image, row, path):
                Path(path).write_bytes(b'fixture video')
            return generate
        fake = types.SimpleNamespace(build_backend=build)
        argv = ['generate'] + self.command()[2:]
        with patch.object(sys, 'argv', argv), patch.dict(sys.modules, {'backends': fake}), \
             patch.object(runner, 'condition_image', return_value=FakeImage()), \
             patch.object(runner, 'validate_video', return_value={'frames': 49}):
            runner.main('wan22_ti2v')
            meta = self.root / 'predictions/wan22_ti2v/case_00/generation_metadata.json'
            self.assertTrue(meta.exists())
            with patch.object(fake, 'build_backend', side_effect=AssertionError('must skip')):
                runner.main('wan22_ti2v')
            self.rows[0]['prompt'] = 'changed input'
            self.save()
            with self.assertRaisesRegex(ValueError, 'differs'):
                runner.main('wan22_ti2v')

    def test_decode_validation_rejects_short_or_wrong_size(self):
        config = {'num_frames': 49, 'width': 1024, 'height': 576, 'fps': 24}
        for info in [dict(frames=48, size=(1024, 576), fps=24), dict(frames=49, size=(1280, 704), fps=24)]:
            with patch.object(runner, 'video_info', return_value=info):
                with self.assertRaises(ValueError):
                    runner.validate_video('video.mp4', config)


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = Path(self.tmp.name)
        self.data = self.repo / 'example_data'
        self.data.mkdir()
        (self.data / 'ref').mkdir()
        self.rows = [dict(sample_id='dominoes_0000', scenario='rigid-dominoes',
                          reference_video='ref/render.mp4', reference_sample_dir='ref',
                          transfer_video='transfer.mp4', prompt='original prompt', seed=23)]
        self.args = types.SimpleNamespace(dataset='example', scenario='dominoes', input='auto', data_root=None)
        self.save()

    def save(self):
        (self.data / 'manifest.json').write_text(json.dumps(self.rows))

    def select(self):
        from selection import select_tasks
        return select_tasks(self.args, self.repo)

    def test_raw_transfer_auto_and_prompt_preservation(self):
        for mode, expected in [('auto', 'transfer.mp4'), ('transfer', 'transfer.mp4'), ('raw', 'ref/render.mp4')]:
            self.args.input = mode
            root, jobs = self.select()
            self.assertEqual(root, self.data)
            self.assertEqual(jobs[0]['conditioning_video'], expected)
            self.assertEqual(jobs[0]['prompt'], 'original prompt')
            self.assertEqual(jobs[0]['seed'], 23)
            self.assertEqual(jobs[0]['reference_sample_dir'], 'ref')
            self.assertEqual(jobs[0]['material'], 'rigid')

    def test_liquid_prefix_and_material_are_supported(self):
        self.rows[0].update(sample_id='draining_tank_0010', scenario='liquid-draining_tank', material='liquid')
        self.args.scenario = 'draining_tank'
        self.save()
        self.assertEqual(self.select()[1][0]['material'], 'liquid')

    def test_missing_transfer_fallback_is_explicit(self):
        del self.rows[0]['transfer_video']
        self.save()
        self.assertEqual(self.select()[1][0]['input_variant'], 'raw')
        self.args.input = 'transfer'
        with self.assertRaisesRegex(ValueError, 'no retained transfer'):
            self.select()

    def test_named_variants_and_stable_task_seeds(self):
        self.rows[0].pop('transfer_video')
        self.rows[0].pop('seed')
        self.rows[0]['transfer_videos'] = ['variants/black_disc.mp4', 'variants/red_band.mp4']
        self.save()
        first = self.select()[1]
        self.assertEqual(len(first), 2)
        self.assertNotEqual(first[0]['sample_id'], first[1]['sample_id'])
        self.rows[0]['transfer_videos'].reverse()
        self.save()
        self.assertEqual(first, self.select()[1])

    def test_full_cannot_use_example_inventory(self):
        self.rows[0]['purpose'] = 'illustrative example; not official split'
        self.save()
        self.args.dataset = 'full'
        self.args.data_root = self.data
        with self.assertRaisesRegex(ValueError, 'illustrative'):
            self.select()

    def test_scenario_filter_and_missing_prompt(self):
        self.args.scenario = 'u_connector'
        with self.assertRaisesRegex(ValueError, 'No u_connector'):
            self.select()
        self.args.scenario = 'dominoes'
        self.rows[0].pop('prompt')
        self.save()
        with self.assertRaisesRegex(ValueError, 'missing generation prompt'):
            self.select()


if __name__ == '__main__':
    unittest.main()
