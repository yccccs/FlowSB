import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

from flowsb.config import parse
from flowsb.data import Catalog, Streams, loader
from flowsb.distributed import World, digest, rng_state
from flowsb.evaluation import evaluate, summarize
from flowsb.model import FlowSB
from flowsb.pretrain import run as pretrain
from flowsb.storage import save, load
from flowsb.test import generators
from flowsb.train import restore, snapshot
from flowsb.unit import Prediction
from tests.test_v3_data import fixture
from tests.test_v3_gradients import meta, tiny


class Toy(nn.Module):
    def noise(self, x, generator):
        return torch.zeros_like(x)

    def forward(self, x, k, eps, return_latent):
        return Prediction(x*0+2+k[:,None,None,None], None, None, None)


class Runtime(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(147)
        self.tmp = tempfile.TemporaryDirectory(dir='.')
        self.root = Path(self.tmp.name)
        fixture(self.root)
        self.catalog = Catalog(self.root)
        self.cfg, self.w = tiny(), World('cpu')

    def tearDown(self):
        self.tmp.cleanup()

    def test_combined_pretraining_matches_individual_runs(self):
        args = ['--device','cpu','--dataroot',str(self.root),'--checkpoints_dir',str(self.root),
                '--epochs','1','--batch_size','3','--size','32','--width','4','--depth','2']
        both = parse('pretrain', args+['--name','both'])
        pretrain(both, self.w, None)
        for name in ('dt', 'dc'):
            pretrain(parse('pretrain',[name,*args,'--name','single']), self.w, None)
            a, b = [load(self.root/run/name/'latest.pt', name) for run in ('both', 'single')]
            self.assertEqual(a['options']['pretrain_policy'], 'rich_log' if name == 'dt' else 'R2')
            for key in ('model', 'holdout', 'update', 'rng'):
                self.assertEqual(digest(a[key]), digest(b[key]), (name, key))

    def test_end_to_end_resume(self):
        c, w = self.cfg, self.w
        data = Streams(self.catalog.pools(),c,2,True,True,True)
        model = FlowSB(c,w,self.catalog.digest,meta())
        stream = iter(loader(data,w))
        model.optimize(next(stream),2,1,k=0)
        ck = snapshot(model,self.catalog.digest,2,1,1,42.,{})
        save(self.root/'resume.pt',ck)
        before = digest((model.nets.state_dict(),model.queue.state_dict(),ck['updates'],rng_state(w.device)))
        evaluate({'AtoB':model.nets['G_AB']},c,self.root,'val',w,self.root/'val','x',[4],2,0)
        self.assertEqual(before,digest((model.nets.state_dict(),model.queue.state_dict(),
                         {k:v.state_dict() for k,v in model.updates.items()},rng_state(w.device))))
        self.assertTrue(model.nets['G_AB'].training)
        data2 = next(stream)
        expected = model.optimize(data2,2,2,k=0)
        replay = FlowSB(c,w,self.catalog.digest,meta())
        payload = load(self.root/'resume.pt','flowsb')
        epoch, cursor, step, best, _ = restore(replay,payload,self.catalog.digest)
        self.assertEqual((epoch,cursor,step,best),(2,1,1,42))
        data3 = next(iter(loader(data,w,cursor)))
        self.assertEqual(digest(data2),digest(data3))
        actual = replay.optimize(data3,epoch,step+1,k=0)
        for key, val in expected.items():
            if not key.endswith('_s'):
                self.assertEqual(val,actual[key],key)
        self.assertEqual(digest(snapshot(model,self.catalog.digest,2,2,2,42.,{})),
                         digest(snapshot(replay,self.catalog.digest,2,2,2,42.,{})))
        for d in ('AtoB','BtoA'):
            loaded = generators(payload['model'],c,w.device,d)
            self.assertEqual(list(loaded),[d])

    def test_legacy_v3_resume_and_new_dataset_guard(self):
        model = FlowSB(self.cfg,self.w,None,meta())
        with torch.no_grad():
            model.nets['G_AB'].logvar.bias.fill_(.3)
        old = snapshot(model,self.catalog.digest,2,3,4,5.,{})
        new = FlowSB(self.cfg,self.w,None,meta())
        self.assertEqual(restore(new,old,'png:other')[:3], (2,3,4))
        self.assertTrue(torch.all(new.nets['G_AB'].logvar.bias == .3))
        current = snapshot(new,'png:other',2,3,4,5.,{})
        with self.assertRaisesRegex(ValueError, 'file list'):
            restore(new,current,'png:changed')

    def test_saved_states(self):
        cfg, w = self.cfg, self.w
        out = self.root/'paths'
        cfg.tau = .3
        (self.root/'manifest.csv').write_text('unusable index')
        report = evaluate({'AtoB':Toy(),'BtoA':Toy()},cfg,self.root,'val',w,out,'toy',[0,7],2,0)
        self.assertFalse((out/'patients.csv').exists())
        with (out/'slices.csv').open() as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows),12)
        for row in rows:
            path = out/row['direction']/row['sample']/row['seed']
            self.assertEqual(len(list(path.glob('state_*.png'))),5)
            self.assertTrue((path/'target.png').exists())
            with np.load(path/'states.npz') as npz:
                states = torch.tensor(npz['states'])
            self.assertEqual(states.dtype,torch.float32)
            self.assertEqual(states.shape,(5,1,32,32))
            gen = torch.Generator().manual_seed(int(row['rng_seed']))
            noise = torch.randn((1,1,32,32),generator=gen)[0]
            self.assertTrue(torch.allclose(states[1],.75*states[0]+.5+(.3/4*.75)**.5*noise))
            self.assertTrue(torch.all(states[-1]==5))
        again = evaluate({'AtoB':Toy()},cfg,self.root,'val',w,out/'again','toy',[7],1,0)
        self.assertEqual(report['AtoB']['7'],again['AtoB']['7'])
        for path in (out/'AtoB').glob('*/7/states.npz'):
            with np.load(path) as x, np.load(out/'again'/path.relative_to(out)) as y:
                np.testing.assert_array_equal(x['states'],y['states'])

    def test_slice_weights_and_inf(self):
        rows = [dict(direction='BtoA',seed=0,subject=p,PSNR=float('inf'),SSIM=score,
                     out_of_range_mean=0.,out_of_range_max=0.) for p,score in [(0,1.),(0,1.),(1,0.)]]
        metrics = summarize(rows)
        self.assertEqual(metrics['BtoA']['0']['perfect'],3)
        self.assertEqual(metrics['BtoA']['0']['slice_mean']['SSIM'],2/3)
        self.assertNotIn('patient_mean', metrics['BtoA']['0'])
