"""Property tests for the calibration path."""
import unittest
import numpy as np
from vq9 import metric_choice, encode, decode, curvature, variants
from responses import BOOK, gated, errors


class TestQuantizer(unittest.TestCase):
    def setUp(self):
        self.book=np.fromfile(BOOK,np.int8).reshape(512,4)
        self.rng=np.random.default_rng(234)

    def test_layout(self):
        ids=self.rng.permutation(512).reshape(8,64)
        d=np.full((8,1),.0625,np.float16)
        ls=self.rng.integers(0,127,(8,8),np.int8)
        blob=encode(d,ls,ids)
        self.assertEqual(blob.shape,(8,84))
        self.assertFalse(blob[:,2:4].any())
        expected=(self.book[ids].reshape(8,256)*.0625)*ls.repeat(32,axis=1)
        np.testing.assert_array_equal(expected,decode(blob,self.book))
        for i,n in ((2,1),(3,255),(4,128),(1,124)):
            changed=blob.copy()
            changed[0,i]=n
            self.assertRaises(ValueError,decode,changed,self.book)

    def test_block_choice(self):
        target=self.rng.standard_normal((16,4))
        b=self.book.astype(float)
        scale=self.rng.random(16)*.04
        scale[0]=0
        matrix=self.rng.standard_normal((4,4))
        G=matrix@matrix.T+.1*np.eye(4)
        delta=target[:,None,:]-scale[:,None,None]*b
        cost=np.sum((delta@G)*delta,axis=-1)
        np.testing.assert_array_equal(metric_choice(target,scale,b,G),cost.argmin(axis=1))

    def test_feedback_and_refinement(self):
        x=self.rng.standard_normal((120,256)).astype('f')
        h,u=curvature(x,.08)
        np.testing.assert_allclose(u@h@u.T,np.eye(len(h)),atol=3e-5)
        w=self.rng.standard_normal((16,256)).astype('f')*.01
        costs={}
        for key,blob in variants(w,self.book,h,u):
            err=w-decode(blob,self.book)
            costs[key]=np.sum((err@h)*err)
        self.assertLess(costs['feedback'],costs['direct'])
        self.assertLess(costs['polished'],costs['feedback'])

    def test_errors(self):
        truth=np.ones((3,2))
        output=truth.copy()
        output[0,:]=0
        a=errors({'a':output},truth,np.array([2.,1.,1.]))['a']
        self.assertAlmostEqual(a['routed'],2/3)
        self.assertAlmostEqual(a['relative'],1/3)
        np.testing.assert_array_equal(gated(truth*0,truth),np.zeros_like(truth))


if __name__=='__main__':
    unittest.main()
