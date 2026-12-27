"""Regression tests for the MLX studio, isolated from saved runs."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
# CUDA multiplies matrices in reduced-precision TF32 by default. Compare at full precision.
os.environ.setdefault('MLX_ENABLE_TF32','0')
import fast_engine as engine
from mlx.utils import tree_flatten

class EngineTests(unittest.TestCase):
    def test_shapes(self):
        for target in (100000, 4000000,25000000,100000000):
            plan=engine.plan(target)
            self.assertTrue(.985*target<=plan['params']<=target)
            self.assertEqual(plan['width']%plan['heads'],0)
            if target<=4000000:
                weights=engine.Decoder(plan).parameters()
                self.assertEqual(sum(x.size for _,x in tree_flatten(weights)),plan['params'])

    def test_device_label(self):
        mx=engine.mx
        for device,cuda,label in ((mx.gpu,True,'NVIDIA GPU · MLX CUDA'),(mx.gpu,False,'Apple GPU · MLX'),
                                  (mx.cpu,False,'CPU · MLX')):
            with patch.object(mx,'default_device',return_value=mx.Device(device)), \
                 patch.object(mx.cuda,'is_available',return_value=cuda):
                self.assertEqual(engine.plan(100000)['device'],label)

    def test_bucket_and_mask(self):
        pairs=[('apple','fruit'),('bread','food'),('hello','hey')]
        tok=engine._bpe(pairs,384)
        rows=engine._encode(tok,pairs,32,lambda:False)
        for row in rows:
            start=np.nonzero(row[0]==engine.ANSWER)[0][0]
            self.assertEqual(row[2,:start].sum(),0)
            self.assertEqual(row[1,np.nonzero(row[2])[0][-1]],engine.END)
        batches=list(engine._batches(rows,2,np.random.default_rng(1)))
        self.assertEqual(len(batches),2)
        for row in rows:
            self.assertTrue(any(np.array_equal(x,row) for b in batches for x in b))

    def test_cached_generation(self):
        mx=engine.mx
        model=engine.Decoder(engine.plan(100000))
        model.eval()
        seq=[1,45,16,2,99,34,22]
        cache=[[] for _ in model.blocks]
        model(mx.array([seq[:4]]),cache=cache)
        for i in range(4,len(seq)):
            full=model(mx.array([seq[:i+1]]),last=True)
            incremental=model(mx.array([[seq[i]]]),cache=cache)
            np.testing.assert_allclose(np.array(full),np.array(incremental),atol=1e-4,rtol=1e-4)

    def test_fit_and_reload(self):
        events=[]
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            metrics=engine.train(100000,[(f'hi {i}','hello') for i in range(32)],
                out,events.append,lambda:False,steps=60,val_pairs=[('hi 99','hello')])
            self.assertLess(metrics['best_loss'],next(e['val_loss'] for e in events if 'val_loss' in e))
            self.assertEqual(engine.generate(out,'hi 99'),'hello')
            with self.assertRaises(ValueError):
                engine.train(100000,[],out,events.append,lambda:False)

if __name__=='__main__':
    unittest.main()
