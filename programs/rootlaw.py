"""Samples of the coefficients of Section 7 with the corner function A(w), w > -4, in floating-point arithmetic.
Both families belong to Theorem 14. Family 1: A, D on one ray, B, C on the other, V_E >= 0. Family 2: all four parties on both rays, slopes of both signs.
x_3 = 0 exactly if the edge of BCE has no displacement on the right ray (U_0 = 0), and I(B:C|E) = 0 exactly if V_0 = 0; both cases are drawn on purpose in 30 percent of the samples."""
import sys
import numpy as np
from scipy.interpolate import CubicSpline
import corner
FAIL = []
def ok(name, cond, text=''):
    print(('ok      ' if cond else 'FAILED  ')+name+('  '+text if text else ''), flush=True)
    if not cond: FAIL.append(name)
# angle and A(w) by composite Gauss quadrature in s, refined near s = 0; the parameter is spaced evenly in ln(4+w), without holes
X_, W_ = np.polynomial.legendre.leggauss(16); ed = np.r_[0, np.geomspace(1e-6, 1, 24), np.arange(2, 91.)]
s_ = np.concatenate([p+(X_+1)*(q-p)/2 for p, q in zip(ed, ed[1:])]); w_ = np.concatenate([W_*(q-p)/2 for p, q in zip(ed, ed[1:])])
def angle_and_area(g, static):
    X = .5+g*np.cosh(s_); q = np.sqrt(X); a = ((.5+g*np.exp(-s_))/q*w_).sum()-2*np.sqrt(.5+g)
    if static: return np.sqrt(g*g-.25)*(w_/(q*((g-.5)+2*g*np.sinh(s_/2)**2))).sum(), a
    return np.arccosh(.5/g)+np.sqrt(.25-g*g)*(w_/(X+q)).sum(), a
b_ = np.array([angle_and_area(.5/(1+np.exp(-x)), False) for x in np.linspace(-16, 9, 2500)]); w1, a1 = (2*np.cosh(b_[:, 0])-2)[::-1], b_[::-1, 1]
c_ = np.array([angle_and_area(.5+np.exp(x), True) for x in np.linspace(-9, 14, 2500)]); w0, a0 = -2-2*np.cos(c_[:, 0]), c_[:, 1]
w, a = np.r_[w0[::-1], w1], np.r_[a0[::-1], a1]; keep = np.r_[True, np.diff(w) > 0]; w, a = w[keep], a[keep]; F = CubicSpline(np.log(4+w), a*np.sqrt(4+w)); A = lambda x: F(np.log(4+x))/np.sqrt(4+x)
def five(U, V):                          # U[k], V[k] for k = (B in K, C in K, A in K, D in K)
    S = lambda *k: A(U(*k)*V(*k)); I = lambda k: S(*k, 1, 0)+S(*k, 0, 1)-S(*k, 1, 1)-S(*k, 0, 0)
    y = S(1, 0, 0, 0)+S(0, 1, 0, 0)-S(0, 0, 0, 0)-S(1, 1, 0, 0); return I((0, 0)), I((1, 0)), I((0, 1)), I((1, 1)), y
keys = [(b, c, p, d) for b in (0, 1) for c in (0, 1) for p in (0, 1) for d in (0, 1)]
def run(both, n, rng):
    e = lambda: np.exp(rng.normal(0, 1.2, n)); z = np.zeros(n); b, c, al, d = e(), e(), e(), e()       # slopes of the teeth
    o = lambda: e()*(rng.random(n) < .6) if both else z; bv, cv, au, du = o(), o(), o(), o()
    U0 = rng.normal(0, 1, n)*(b+c)*(rng.random(n) < .7); V0 = (rng.normal(0, 1, n) if both else rng.random(n))*(al+d)*(rng.random(n) < .7)
    U = lambda i, j, k, l: U0+b*(1-i)+c*(1-j)+au*(1-k)+du*(1-l); V = lambda i, j, k, l: V0+al*k+d*l+bv*i+cv*j
    lo = np.min([U(*k)*V(*k) for k in keys], 0); hi = np.max([U(*k)*V(*k) for k in keys], 0); ok_ = (lo > -3.9) & (hi < 1e4); r = [x[ok_] for x in five(lambda *k: np.where(ok_, U(*k), 0.), lambda *k: np.where(ok_, V(*k), 0.))]; return r
if __name__ == '__main__':
    x = np.array([-3.5, -2., -.5, -.01, .01, .5, 1.7, 3.4, 6.8, 50., 1000., 9000.]); ex = []
    for t in x:
        ex.append(angle_and_area(corner.solve(lambda g: angle_and_area(g, t < 0)[0], np.arccos(-1-t/2) if t < 0 else np.arccosh(1+t/2), .5+1e-9 if t < 0 else 1e-9, 1e4 if t < 0 else .5-1e-9), t < 0)[1])
    ex = np.array(ex); ok('two quadratures agree at 1.7, 3.4, 6.8', max(abs(ex[list(x).index(t)]-corner.boosted(t)[1]) for t in (1.7, 3.4, 6.8)) < 1e-9)
    hole = (w < 7600) | (w > 3e8); Fh = CubicSpline(np.log(4+w[hole][::8]), (a*np.sqrt(4+w))[hole][::8]); ok('control: a coarse table with a hole between 7600 and 3e8 is rejected', abs(Fh(np.log(9004.))/np.sqrt(9004.)-ex[-1]) > 1e-3)
    ok('interpolation of A', abs(A(x)-ex).max() < 1e-8, 'largest error %.1e' % abs(A(x)-ex).max())
    rng = np.random.default_rng(1)
    for both in (False, True):
        xE, x1, x2, x3, y = run(both, 400000, rng); m = min(v.min() for v in (xE, x1, x2, x3, y)); q = lambda v: np.sqrt(np.maximum(v, 0)); tol = 1e-8*(1+abs(xE))
        st = (xE > x1+x2+y+tol).sum(); root = (xE > (q(x1)+q(x2)+q(x3))**2+y+1e-6*(1+abs(xE))).sum()
        print('%s: %d samples, static inequality fails in %d, root law fails in %d' % ('both rays' if both else 'A, D on one ray, B, C on the other', len(xE), st, root))
        for nm, v in zip(('x_E', 'x_1', 'x_2', 'x_3', 'I(B:C|E)'), (xE, x1, x2, x3, y)): print('   %-8s exactly zero in %6d samples, otherwise >= %.1e' % (nm, (v == 0).sum(), v[v != 0].min()))
        ok('all five quantities >= 0 up to rounding', m > -1e-7, 'smallest %.1e' % m); ok('root law', root == 0); ok('control: the static inequality does fail in this sample', st > 1000)
    print('RESULT ALL CHECKS PASSED' if not FAIL else 'RESULT FAILED'); sys.exit(bool(FAIL))
