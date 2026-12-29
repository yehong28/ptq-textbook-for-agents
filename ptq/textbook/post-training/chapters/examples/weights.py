"""Worked examples and independent checks for Chapter 1. Python 3.10+ and NumPy."""

from itertools import product
import numpy as np
from numpy.testing import assert_allclose as close


def symmetric_rtn(W, bits, group):
    W = np.asarray(W, dtype=np.float64)
    m, d = W.shape
    assert 2 <= bits <= 16 and group > 0 and d % group == 0
    blocks = W.reshape(m, d // group, group)
    limit = (1 << (bits - 1)) - 1
    peak = np.abs(blocks).max(axis=-1, keepdims=True)
    scale = np.where(peak == 0, 1.0, peak / limit)
    codes = np.rint(blocks / scale).clip(-limit, limit)
    return (scale * codes).reshape(m, d)


def gptq_reference(W, K, decode):
    V = np.array(W, dtype=np.float64, copy=True)
    U = np.empty_like(V)
    A = np.linalg.solve(K, np.eye(K.shape[0]))
    T = np.linalg.cholesky((A + A.T) / 2).T
    loss = 0.0
    for j in range(V.shape[1]):
        U[:, j] = decode(j, V[:, j])
        r = (V[:, j] - U[:, j]) / T[j, j]
        V[:, j:] -= r[:, None] * T[j, j:]
        loss += r @ r
    return U, loss


def coordinate_sweep(w, u, H, levels):
    u = np.array(u, dtype=float, copy=True)
    g = (w - u) @ H
    for j, h in enumerate(np.diag(H)):
        if h <= 0:
            continue
        target = u[j] + g[j] / h
        proposed = levels[np.argmin(np.abs(levels - target))]
        step = proposed - u[j]
        if step * (step * h - 2 * g[j]) < 0:
            u[j] = proposed
            g -= step * H[j]
    return u


def conditional_reference(W, K, decode):
    """Re-solve the remaining continuous problem after every commitment."""
    U = W.copy()
    for j in range(W.shape[1]):
        U[:, j] = decode(j, U[:, j])
        p = j + 1
        if p < W.shape[1]:
            rhs = (W[:, :p] - U[:, :p]) @ K[:p, p:]
            U[:, p:] = W[:, p:] + np.linalg.solve(K[p:, p:], rhs.T).T
    return U


def blocked_reference(W, K, decode, block):
    """Same fixed grids, with trailing updates postponed."""
    V = W.copy()
    U = W.copy()
    A = np.linalg.inv(K)
    T = np.linalg.cholesky((A + A.T) / 2).T
    for a in range(0, W.shape[1], block):
        b = min(a + block, W.shape[1])
        errors = np.empty((W.shape[0], b-a))
        for j in range(a, b):
            U[:, j] = decode(j, V[:, j])
            r = (V[:, j] - U[:, j]) / T[j, j]
            errors[:, j-a] = r
            V[:, j:b] -= np.outer(r, T[j, j:b])
        V[:, b:] -= errors @ T[a:b, b:]
    return U


def example():
    X = np.array([[1., 1.], [1.4, .2]])
    w = np.array([.44, .42])
    H = X @ X.T / X.shape[1]
    close(w @ X, [1.028, .524])
    close(H, [[1, .8], [.8, 1]])
    print("Decoded row      weight loss   output loss")
    losses = {}
    for codes in product([0, 1], repeat=2):
        e = w - codes
        direct = np.mean((e @ X)**2)
        close(direct, e @ H @ e)
        print(f"{str(codes):15} {e@e:12.5f}  {direct:12.5f}")
        losses[codes] = direct
    close(list(losses.values()), [.66568, .12168, .11368, 1.16968])
    close(1 - losses[1, 0]/losses[0, 0], 55200 / 66568)
    inv = np.linalg.inv(H)
    close(w**2 / inv.diagonal(), [.069696, .063504])
    for order, expected in [([0,1], [0,1]), ([1,0], [1,0])]:
        u, cost = gptq_reference(w[None, order], H[np.ix_(order,order)], lambda j,x: x.round().clip(0,1))
        close(u[0, np.argsort(order)], expected)
        close(cost, losses[tuple(expected)])
    close(coordinate_sweep(w, [0,1], H, np.array([0,1])), [0,1])
    for rho in [-.8, 0, 1/7, .8]:
        C = np.array([[1, rho], [rho, 1]])
        e = w - [1, 0]
        close(e @ C @ e - w @ C @ w, .12 - .84*rho, atol=1e-14)
    print("Both orders, single-coordinate trap and crossing at 1/7 verified.")


def scaling():
    w = np.array([[.24,1.5]])
    close(symmetric_rtn(np.zeros((3,8)),3,4), np.zeros((3,8)))
    for a, expected in [(1,5.76),(2,.01),(8,.0484)]:
        scale = np.array([a,1])
        u = symmetric_rtn(w*scale, 3, 2) / scale
        loss = ((w-u)**2 @ [100., 1.]).item()
        close(loss, expected)
        print(f"Channel multiplier {a}   reconstructed {u[0]}   output loss {loss:.5f}")
    w = np.array([.6,.7,1.4])
    for q, s, expected in [([1,1,3],.5,.06),([1,1,2],.5,.21),([1,1,2],4.1/6,1/120)]:
        close(np.sum((w-s*np.array(q))**2),expected)
    B = np.array([[1,0],[1,0],[0,2]])
    H = np.array([[1,.2,.4],[.2,1,0],[.4,0,1]])
    s = np.linalg.solve(B.T@H@B,B.T@H@w)
    close(B.T@H@(w-B@s), [0,0], atol=1e-14)
    print("Scale refit and coupled normal equations verified.")


def block_errors():
    x = np.array([12.]+[9.]*15)
    levels = np.array([0,.5,1,1.5,2,3,4,6])
    for s, target in [(2,15.),(3,0.)]:
        errors = np.min((x[:,None]-s*levels)**2,axis=1)
        close(errors.sum(), target)
    K = np.array([[1.,0,.95],[0,1.,0],[.95,0,1.]])
    for e, loss in [(np.array([.3,0]),.008775), (np.array([0,.2]),.04)]:
        tail = -e @ K[:2,2:] @ np.linalg.inv(K[2:,2:])
        full = np.r_[e,tail]
        close(full @ K @ full,loss)
        close((full@K)[-1],0,atol=1e-15)
    print("FP4 candidate and Schur-complement reversals verified.")


def verify_random():
    rng = np.random.default_rng(42)
    for d in (1, 2, 5, 9, 16):
        for n in (2, 32):
            X = rng.normal(size=(d,n))
            W = rng.normal(size=(4,d))
            K = X@X.T/n + 0.03*np.eye(d)
            s = rng.uniform(.2,.8,size=(4,d))
            def decode(j,x):
                return s[:,j]*np.rint(x/s[:,j]).clip(-3,3)
            U, cost = gptq_reference(W,K,decode)
            close(U,conditional_reference(W,K,decode))
            close(cost, np.sum(((W-U)@K)*(W-U)))
            for block in (1,2,4,7,32):
                close(U,blocked_reference(W,K,decode,block))
            E = W-U
            _, _, vt = np.linalg.svd(E,full_matrices=False)
            perturbation = .7*np.outer(vt[0],vt[0])
            close(np.trace(E@perturbation@E.T),.7*np.linalg.norm(E,2)**2)
    print("Dense, blocked and conditional implementations agree on all 10 random problems.")


if __name__ == "__main__":
    example()
    scaling()
    block_errors()
    verify_random()
