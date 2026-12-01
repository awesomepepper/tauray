import unittest,tempfile,json,os
from pathlib import Path
from unittest.mock import patch
import numpy as np
import adaptive_reference as a
import adaptive_run as runner
from common import OUT,write,save_array,read

class Adaptive(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=OUT/'validation',prefix='adaptive-check-')
        self.root=Path(self.tmp.name)
        self.patches=[patch.object(a,'OUT',self.root),patch.object(a,'BASE',self.root/'adaptive-reference'),patch.object(a,'H',2),patch.object(a,'W',3),patch.object(a,'status',lambda phase,**kw:None)]
        for p in self.patches:p.start()
    def tearDown(self):
        for p in reversed(self.patches):p.stop()
        self.tmp.cleanup()
    def source(self,path,n,v0,v1):
        for k,v in [('split0',v0),('split1',v1),('mean',(v0+v1)/2)]:save_array(path/f'{k}.npy',np.full((2,3,2,3),v,np.float32))
        return dict(directory=str(path),spp=n)
    def test_unequal_weights_and_disjoint_halves(self):
        x=self.source(self.root/'a',16,1,3);y=self.source(self.root/'b',48,5,9)
        d=self.root/'merged';m=a.merge([x,y],d)
        self.assertEqual(m['total_spp'],64)
        for k,v in [('split0',4),('split1',7.5),('mean',5.75)]:self.assertTrue(np.all(np.load(d/f'{k}.npy')==v))
    def test_single_source_is_immutable_reuse(self):
        x=self.source(self.root/'a',16,1,3);d=self.root/'merged';a.merge([x],d)
        self.assertEqual((d/'mean.npy').stat().st_ino,(self.root/'a/mean.npy').stat().st_ino)
    def make_plan(self):
        scene=self.root/'scene.gltf';write(scene,dict(animations=[]))
        frames=[dict(frame=i,cameras=dict(left={'x':0 if i<31 else 1},right={'x':0 if i<31 else 1})) for i in (29,30,31)]
        for model in a.MODELS:
            cap=self.root/'capture/lateral'/model
            write(cap/'command.json',dict(argv=['renderer',str(scene)]));write(cap/'capture/manifest.json',dict(frames=frames))
        for i in (29,30,31):
            d=self.root/'reference/lateral/spp16'/f'{i:06d}';self.source(d,16,i,i+1)
            write(d/'complete.json',dict(complete=True,total_spp=16,seeds=[[100+i*2],[101+i*2]]))
        with patch.object(a,'FRAMES',[29,30,31]):return a.initialize('lateral')
    def test_exact_pose_only_and_counts(self):
        p=self.make_plan();self.assertEqual(len(p['groups']),2)
        self.assertEqual(p['by_frame']['29'],p['by_frame']['30']);self.assertNotEqual(p['by_frame']['30'],p['by_frame']['31'])
        tag,path,v=a.snapshot('lateral');self.assertEqual(v['frames']['29']['spp'],32);self.assertEqual(v['frames']['31']['spp'],16)
        import core
        with patch.dict(os.environ,{'VR_REFERENCE_VIEW':str(path)}),patch.object(core,'_VIEW',None):
            self.assertEqual(core.reference_frame_dir('lateral',0,29),core.reference_frame_dir('lateral',0,30))
            self.assertNotEqual(core.reference_frame_dir('lateral',0,30),core.reference_frame_dir('lateral',0,31))
    def test_seed_resume_and_new_generation_independence(self):
        x=a.seeds('pose0-rev1',32768);self.assertEqual(x,a.seeds('pose0-rev1',32768))
        y=a.seeds('pose0-rev2',32768);self.assertFalse(set(a.flattened(x))&set(a.flattened(y)))
    def test_temporal_failure_refines_current_and_previous_without_cap(self):
        p=self.make_plan();s=dict(frames=[31],reference_acceptance=dict(failures=[dict(kind='reference_noise',frame=31,metric='temporal',ratio=.9)]))
        with patch.object(a,'state',return_value=dict(spp=1048576)):
            changes=a.adjustments('lateral',s)
        self.assertEqual({c['group'] for c in changes},set(p['groups']))
        self.assertTrue(all(c['target_spp']>1048576 for c in changes))
    def test_temporal_noise_attribution_avoids_refining_precise_previous_frame(self):
        p=self.make_plan();d=self.root/'metrics'
        write(d/'frame-000031.json',[dict(model='h16-lsd-on',eye='left',reference='mean',reference_noise_temporal_current=9.,reference_noise_temporal_previous=1.)])
        s=dict(frames=[31],per_frame_metric_dir=str(d),reference_acceptance=dict(failures=[dict(kind='reference_noise',model='h16-lsd-on',eye='left',frame=31,metric='temporal',ratio=.9)]))
        changes=a.adjustments('lateral',s)
        self.assertEqual([c['group'] for c in changes],[p['by_frame']['31']])
    def test_selected_numerical_gate_and_independent_video_flag(self):
        from scoring_windows import scored, support
        self.assertEqual(scored('lateral'),list(range(43,49))+list(range(72,78)))
        self.assertEqual(set(support('lateral'))-set(scored('lateral')),{42,71})
        for numerical,stable in [(False,False),(True,False),(True,True)]:
            with self.subTest(numerical=numerical,stable=stable):
                pending=a.BASE/'lateral/paired-windows-pending.json'
                pending.unlink(missing_ok=True);pending.parent.mkdir(parents=True,exist_ok=True)
                work={'lateral':dict(phase='windows',complete=False)}
                summary=dict(reference_acceptance=dict(passed=numerical,failures=[] if numerical else [dict(kind='reference_noise')]))
                view=dict(frames={str(i):dict(spp=32768,group='a') for i in support('lateral')})
                with patch.object(runner,'evaluate',return_value=(summary,self.root/'metric.json')),patch.object(runner,'video',return_value=(dict(complete=True,reference_stable=stable),self.root/'video.json')),patch.object(runner,'numerical_view',return_value=('tag',self.root/'view.json',view)),patch.object(a,'adjustments',return_value=[dict(group='a',target_spp=65536)]),patch.object(runner,'WORK',self.root/'workflow.json'),patch.object(runner,'status',lambda phase,**kw:None):
                    runner.step('lateral',work)
                self.assertEqual(work['lateral']['complete'],numerical)
                if numerical:self.assertEqual(work['lateral']['video_reference_stable'],stable)

if __name__=='__main__':unittest.main()
