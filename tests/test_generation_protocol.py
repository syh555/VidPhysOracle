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


if __name__ == '__main__':
    unittest.main()
