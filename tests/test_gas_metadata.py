"""Metadata adapter contracts; PNG fixtures exercise headers, not pixel scoring."""
import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('gas_adapter', ROOT/'scripts/prepare_gas_metadata.py')
adapter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(adapter)


class GasMetadataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.ref = Path(self.tmp.name)
        (self.ref/'render_assets').mkdir()
        (self.ref/'frames/rgb').mkdir(parents=True)
        ids = {'0': 'background', '1': 'smoke', '2': 'flame', '3': 'container', '4': 'platform', '5': 'body'}
        header = b'\x89PNG\r\n\x1a\n'+struct.pack('>I',13)+b'IHDR'+struct.pack('>IIBBBBB',16,8,16,0,0,0,0)
        for key in ids:
            if key=='0':continue
            folder=self.ref/f'frames/mask/{key}'
            folder.mkdir(parents=True)
            for t in range(2):(folder/f'frame_{t:04d}.png').write_bytes(header)
        for t in range(2):(self.ref/f'frames/rgb/frame_{t:04d}.png').write_bytes(b'rgb fixture')
        (self.ref/'render.mp4').write_bytes(b'video fixture')
        (self.ref/'runtime_scene.json').write_text(json.dumps({'render':{'resolution':[16,8],'fps':24,'frame_count':2}}))
        (self.ref/'render_assets/mask_ids.json').write_text(json.dumps(ids))
        self.passes={'mask':{'encoding':'opacity_0_1','occlusion':'depth_ordered','dtype':'uint16',
                            'truncation_floor':.002,'ids':ids,'paths':{k:f'frames/mask/{k}' for k in ids if k!='0'}}}
        self.save_passes()

    def save_passes(self):
        (self.ref/'render_assets/pass_metadata.json').write_text(json.dumps(self.passes))

    def test_flame_metadata_has_one_smoke_object_and_explicit_occluders(self):
        m=adapter.build_metadata(self.ref,'gas_flame_heating')
        self.assertEqual(m['objects'],[{'obj_id':1,'name':'smoke'}])
        self.assertEqual(m['smoke_occluder_opacity_dirs'],['frames/mask/3','frames/mask/5'])
        self.assertNotIn('frames/mask/2',m['smoke_occluder_opacity_dirs'])
        self.assertNotIn('frames/mask/4',m['smoke_occluder_opacity_dirs'])
        self.assertEqual(m['num_frames'],2)
        self.assertFalse((self.ref/'metadata.json').exists())

    def test_missing_frame_or_wrong_encoding_rejected(self):
        p=self.ref/'frames/mask/1/frame_0001.png'
        p.unlink()
        with self.assertRaisesRegex(ValueError,'complete'):
            adapter.build_metadata(self.ref,'gas_flame_heating')
        self.passes['mask']['encoding']='segmentation_id'
        self.save_passes()
        with self.assertRaisesRegex(ValueError,'opacity_0_1'):
            adapter.build_metadata(self.ref,'gas_flame_heating')

    def test_id_disagreement_and_unknown_policy_rejected(self):
        self.passes['mask']['ids']['1']='not_smoke'
        self.save_passes()
        with self.assertRaisesRegex(ValueError,'disagree'):
            adapter.build_metadata(self.ref,'gas_flame_heating')
        with self.assertRaisesRegex(ValueError,'policy'):
            adapter.build_metadata(self.ref,'unknown_gas')


if __name__=='__main__':unittest.main()
