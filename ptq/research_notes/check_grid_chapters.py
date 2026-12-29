"""Worked examples and regression tests for Chapters 2 and 3. NumPy, no model."""
from itertools import product
import unittest

import numpy as np


def fixed_grid(w, s, low, high):
    return np.clip(np.rint(w / s), low, high).astype(int)


def optimize_grid(w, importance, low, high):
    """Exact interval enumeration for independent scalar decisions.

    Optimize a positive scale at fixed integer offsets. Runtime O(m^2 K)
    for m weights and K levels. This is a reference for tiny groups.
    """
    w = np.asarray(w, dtype=float)
    h = np.asarray(importance, dtype=float)
    if w.ndim != 1 or w.shape != h.shape or w.size == 0:
        raise ValueError("two one-dimensional vectors of the same nonzero length required")
    if not np.isfinite(w).all() or not np.isfinite(h).all() or np.any(h < 0):
        raise ValueError("finite weights and nonnegative finite importance required")
    if not isinstance(low, int) or not isinstance(high, int) or not low <= 0 <= high or low == high:
        raise ValueError("integer code range must contain zero and at least one other value")
    bounds = {0., np.inf}
    for x in w:
        for k in range(low, high):
            crossing = x / (k + .5)
            if crossing > 0:
                bounds.add(crossing)
    bounds = sorted(bounds)
    candidates = []
    for lo, hi in zip(bounds, bounds[1:]):
        mid = (lo + hi)/2 if np.isfinite(hi) else max(1.,lo*2)
        q = fixed_grid(w, mid, low, high)
        denom = np.dot(h*q, q)
        step = np.clip(np.dot(h*q, w)/denom, lo, hi) if denom else mid
        if step <= 0:
            continue
        q = fixed_grid(w, step, low, high)
        err = np.dot(h, (w-step*q)**2)
        candidates.append((float(err),float(step),q))
    return min(candidates, key=lambda row: row[:2])


def exhaustive(w, h, low, high):
    """Minimize over all code vectors. Allows a dense positive semidefinite metric."""
    if not low <= 0 <= high:
        raise ValueError("the reference expects a zero-containing grid")
    w = np.asarray(w, dtype=float)
    q = np.asarray(list(product(range(low,high+1), repeat=len(w))))
    denom = np.sum((q @ h)*q, axis=1)
    scales = np.divide(q @ h @ w, denom, out=np.zeros(len(q)), where=denom>0)
    scales = np.maximum(scales, 0)
    errors = w - scales[:,None]*q
    losses = np.sum((errors @ h)*errors, axis=1)
    i = np.argmin(losses)
    if scales[i] == 0:
        return losses[i], 1.0, np.zeros_like(q[i])
    return losses[i], scales[i], q[i]


class Metrics(unittest.TestCase):
    def test_gram(self):
        x = np.array([[1,2,3],[2,1,0.]])
        e = np.array([[.25,-.5],[.5,1.]])
        p = np.diag([.5,.25,.25])
        h = x @ p @ x.T
        self.assertAlmostEqual(np.trace(e@h@e.T),np.sum(((e@x)**2)*np.diag(p)))
        mu = x @ np.diag(p)
        centered = (x-mu[:,None])@p@(x-mu[:,None]).T
        np.testing.assert_allclose(h,centered + np.outer(mu,mu))

    def test_bias(self):
        x = np.array([1.,3.])
        e = .5
        self.assertEqual(np.mean((e*x)**2),1.25)
        self.assertEqual(np.mean((e*x-e*x.mean())**2),.25)
        self.assertEqual(np.mean((e*(-x)-e*x.mean())**2),4.25)

    def test_reversal(self):
        u = np.array([.4,.1])
        v = np.array([.1,.4])
        for p in (0,.1,.2,.5,.8,1):
            h = np.diag([p,1-p])
            self.assertAlmostEqual(u@h@u-v@h@v,.15*(2*p-1))

    def test_singular(self):
        x = np.array([[1.,1.],[1.,1.]])
        e = np.array([1.,-1.])
        self.assertEqual(np.linalg.norm(e @ x),0.)
        self.assertEqual((e@np.array([1.,-1.]))**2,4.)

    def test_transfer(self):
        h = np.diag([.8,.2])
        t = np.diag([.4,.6])
        # Sharp transfer factor and equality witness.
        self.assertAlmostEqual(np.linalg.eigvalsh(3*h-t).min(),0.)
        e = np.array([0.,1.])
        self.assertAlmostEqual(e@t@e/(e@h@e),3.)

    def test_document_effective_count(self):
        w = np.r_[np.full(320,.5/320),np.full(1280,.5/1280)]
        self.assertAlmostEqual(1/(w@w),1024.)
        self.assertAlmostEqual(.25*(1/20+1/20),1/40)
        self.assertAlmostEqual(.8*.8/20+.2*.2/20,.034)

    def test_regularization(self):
        h = np.array([[1.,.5],[.5,1.]])
        e = np.array([.3,-.1])
        self.assertAlmostEqual(e@(h+.1*np.eye(2))@e,e@h@e+.1*(e@e))
        self.assertAlmostEqual(e@(10*h+np.eye(2))@e,10*e@(h+.1*np.eye(2))@e)


class Grids(unittest.TestCase):
    def test_small_grids_against_exhaustion(self):
        g = np.random.default_rng(8191)
        for low,high in ((0,3),(-1,2),(-2,1),(-3,0),(-3,3)):
            for i in range(20):
                w = g.normal(size=4)
                h = g.uniform(.1,4.,size=4)
                if i%4==0:
                    h[0] = 0
                error, s, q = optimize_grid(w,h,low,high)
                exact = exhaustive(w,np.diag(h),low,high)
                self.assertAlmostEqual(error,exact[0],places=10)
                np.testing.assert_array_equal(q,fixed_grid(w,s,low,high))

    def test_counterexample(self):
        w = np.array([.44,.42])
        h = np.array([[1.,.8],[.8,1.]])
        self.assertAlmostEqual(w@h@w,.66568)
        e=w-[1,0]
        self.assertAlmostEqual(e@h@e,.11368)
        np.testing.assert_array_equal(fixed_grid(w,1,0,1),[0,0])

    def test_zeros_and_ties(self):
        err,scale,codes = exhaustive([0,0],np.eye(2),-1,1)
        self.assertGreater(scale,0)
        self.assertEqual(err,0)
        np.testing.assert_array_equal(codes,[0,0])
        with self.assertRaises(ValueError):
            exhaustive([0,0],np.eye(2),1,2)
        self.assertEqual(optimize_grid([0,0],[1,2],-1,2)[0],0.)
        self.assertEqual(optimize_grid([-1,-2],[1,2],0,3)[0],9.)
        self.assertEqual(optimize_grid([1,1],[0,0],-1,1)[0],0.)
        np.testing.assert_array_equal(fixed_grid(np.array([.5,1.5,2.5]),1,0,3),[0,2,2])

    def test_one_bit(self):
        w = np.array([.2,.3,.4,1.5])
        err,s,q = optimize_grid(w, np.ones(4), 0,1)
        self.assertAlmostEqual(s,1.5)
        self.assertAlmostEqual(err,.29)
        np.testing.assert_array_equal(q,[0,0,0,1])

    def test_shared_scale(self):
        w = np.array([1.,1.,1.,4.])
        for imp,expect in (([1,1,1,1],1.25),([4,4,4,1],8/7)):
            err,scale,q = optimize_grid(w,imp,0,3)
            self.assertAlmostEqual(scale,expect)
            np.testing.assert_array_equal(q,[1,1,1,3])

    def test_half_precision(self):
        s = 1/3
        x = (s + float(np.float16(s))) * .25
        self.assertEqual(fixed_grid(np.array([x]),s,0,3)[0],0)
        self.assertEqual(fixed_grid(np.array([x]),float(np.float16(s)),0,3)[0],1)

    def test_reject(self):
        for h in ([1,-1],[1,np.nan],[1,np.inf],[1]):
            with self.assertRaises(ValueError):
                optimize_grid([0,1],h,-1,2)


if __name__=="__main__":
    unittest.main()
