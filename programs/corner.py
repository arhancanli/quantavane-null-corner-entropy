"""The corner function A(w) of Section 3: values, first integral, the representation of Theorem 3 and the Laplace transform of Theorem 4.
Floating-point arithmetic (numpy). A = finite part of the area per unit of ln r (4G = AdS radius = 1) for two rays with unit product -(1+w/2)."""
import sys
import numpy as np
x, wt = np.polynomial.legendre.leggauss(240); rho, wt = (x+1)/2, wt/2
FAIL = []
def ok(name, cond, text=''):
    print(('ok      ' if cond else 'FAILED  ')+name+('  '+text if text else ''), flush=True)
    if not cond: FAIL.append(name)
def sq(z): z = np.asarray(z)+0j; return np.where(z.real < 0, -1j*np.sqrt(-z), np.sqrt(z))                    # square root for Im z <= 0; on the cut the value from below, also when Im z is rounded to 0
Y = lambda g: rho**2/2+g*(1+rho**4)/2                                    # = y X, y = rho^2 = exp(-t), X = 1/2 + g cosh t
def theta(g): K = np.sqrt(.25-g*g); y = Y(g); return np.arccosh(.5/g)+K*(2*rho/(y+rho*np.sqrt(y))*wt).sum()   # boost angle, 0<g<1/2
def A(g): r = ((1+2*g*rho**2)/sq(Y(g))*wt).sum()-2*sq(g+.5); return r if isinstance(g, complex) else r.real                                    # any g with Im g <= 0
def J(g): return sq(g-.5)*sq(g+.5)
def Om(g): y = Y(g); return J(g)*(2*rho**2/(sq(y)*(y-rho**2))*wt).sum()                              # opening angle, g>1/2 or Im g<0
def solve(f, target, lo, hi):
    s = f(lo)-target > 0
    for _ in range(200):
        m = (lo+hi)/2
        if (f(m)-target > 0) == s: lo = m
        else: hi = m
    return (lo+hi)/2
def boosted(w): g = solve(theta, np.arccosh(1+w/2), 1e-9, .5-1e-13); return g, A(g)
def static(w): g = solve(lambda g: Om(g).real, np.arccos(-1-w/2), .5005, 1e4); return g, A(g).real
if __name__ == '__main__':
    print('  w      theta         g            A(w)'); v = {}
    for w in (1.7, 3.4, 6.8): g, v[w] = boosted(w); print('%4.1f  %.8f  %.8f  %.10f' % (w, np.arccosh(1+w/2), g, v[w]))
    xE, x1 = 2*v[3.4]-v[6.8], 2*v[1.7]-v[3.4]
    print('x_E = %.8f, x_1 = x_2 = %.8f, x_3 = y = 0, excess x_E-x_1-x_2-y = %.8f, ratio %.4f' % (xE, x1, xE-2*x1, xE/(2*x1)))
    ok('the static inequality fails', xE-2*x1 > .0287); ok('square root law holds', np.sqrt(xE) <= 2*np.sqrt(x1))
    # largest excess for equal products s, 2s, 4s
    B = lambda s: 4*boosted(2*s)[1]-boosted(4*s)[1]-4*boosted(s)[1]; ss = np.arange(1.2, 2.3, .04); b = [B(s) for s in ss]
    print('largest excess on the grid: %.6f at product %.2f' % (max(b), ss[int(np.argmax(b))]))
    # first integral dA/dtheta = K, by central differences
    e = 0
    for w in (.3, 2., 9.):
        g = boosted(w)[0]; h = 1e-4; e = max(e, abs((A(g+h)-A(g-h))/(theta(g+h)-theta(g-h))-np.sqrt(.25-g*g)))
    ok('dA/dtheta = K', e < 1e-6, 'largest difference %.1e' % e)
    # small products: A = w/(2 pi) - a2 w^2 + ..., a2 = (1/(8 pi^4)) int [ (pi-t+sc)^2+s^4 ][ (t-sc)^2+s^4 ] / s^2 dt
    t = np.pi*rho; s, c = np.sin(t), np.cos(t); a2 = (((np.pi-t+s*c)**2+s**4)*((t-s*c)**2+s**4)/s**2*wt).sum()/(8*np.pi**3)
    w = 1e-2; d = (boosted(w)[1]-w/(2*np.pi))/w**2; ok('second Taylor coefficient', abs(d+a2) < 2e-4, 'a2 = %.8f, from A(0.01): %.6f' % (a2, -d))
    # boundary values on the cut: solve Om(g) = i b, g in the third quadrant (Newton along b); Im A decreasing, from infinity to pi/2
    bs = np.geomspace(14., .004, 1500); g = 1e-4*np.exp(-1j*np.pi/np.sqrt(2)); I = []
    for b in bs:
        for _ in range(60):
            h = 1e-7*g; f = Om(g)-1j*b; dg = f/((Om(g+h)-Om(g-h))/(2*h)); g = g-dg*min(1, .3*abs(g)/abs(dg)); 
            if g.imag > 0: g = g.conjugate()
            if abs(dg) < 1e-13*abs(g): break
        I.append((A(g).imag, J(g).real, abs(Om(g)-1j*b), g.real))
    I = np.array(I); ok('boundary curve found, Re g < 0', I[:, 2].max() < 1e-9 and I[:, 3].max() < 0, 'largest residual %.1e' % I[:, 2].max())
    ok('Im A decreases along the cut, Re J < 0', (np.diff(I[:, 0]) > -1e-8).all() and I[:, 1].max() < 1e-9, 'from %.4g to %.9f (pi/2 = %.9f)' % (I[-1, 0], I[0, 0], np.pi/2))
    # A'(w) = (1/pi) int_4^inf I(t) dt/(t+w)^2, t = 2+2cosh b; and rho(p) = 2/(pi sinh pi p) int I sin(pb) db
    from numpy import interp
    lb = np.log(bs[::-1]); f = I[::-1, 0]*bs[::-1]; n = 400000; B_ = np.r_[np.geomspace(1e-7, .01, 20001)[:-1], np.linspace(.01, 14., n)]
    from scipy.interpolate import CubicSpline
    cs = CubicSpline(lb, f); ib = np.where(np.log(B_) < lb[0], f[0], cs(np.maximum(np.log(B_), lb[0])))/B_
    trap = lambda q: ((q[1:]+q[:-1])/2*np.diff(B_)).sum(); e = 0
    for w in (-3., -1., .5, 3.4, 30.):
        cut = trap(ib*2*np.sinh(B_)/(2+2*np.cosh(B_)+w)**2)/np.pi+.5/(2+2*np.cosh(14.)+w)
        if w > 0: g = boosted(w)[0]; dA = np.sqrt(.25-g*g)/(2*np.sinh(np.arccosh(1+w/2)))
        else: g = static(w)[0]; dA = np.sqrt(g*g-.25)/(2*np.sin(np.arccos(-1-w/2)))
        e = max(e, abs(cut/dA-1)); print('  w = %5.1f  A\' from the cut %.8f  directly %.8f' % (w, cut, dA))
    ok("A' is the integral over the cut (Theorem 3)", e < 1e-5, 'largest relative difference %.1e' % e)
    k0 = f[0]
    def R(p): return 2/(np.pi*np.sinh(np.pi*p))*(trap((ib-np.pi/2)*np.sin(p*B_))+k0*p*1e-7+np.pi/2/p)
    X_, W_ = np.polynomial.legendre.leggauss(40); P = [0, .25, .5, 1, 2, 3, 5, 8, 12, 18]; q = np.concatenate([a+(X_+1)*(b-a)/2 for a, b in zip(P, P[1:])]); wq = np.concatenate([W_*(b-a)/2 for a, b in zip(P, P[1:])])
    r = np.array([R(p) for p in q]); ok('density rho > 1/(p sinh(pi p)) (Theorem 4)', (r*q*np.sinh(np.pi*q)).min() > 1-1e-6, 'smallest rho p sinh(pi p) = %.8f' % (r*q*np.sinh(np.pi*q)).min())
    e = 0
    for g in (.51, .7, 1., 3.): O = Om(g).real; a1, a2_ = -A(g).real, (r*(np.cosh(q*(np.pi-O))-1)*wq).sum(); e = max(e, abs(a1-a2_)); print('  angle %.6f  a directly %.8f  from rho %.8f' % (O, a1, a2_))
    ok('a = Laplace transform of rho', e < 1e-5, 'largest difference %.1e' % e)
    # control: a wrong density must not reproduce a
    ok('control: rho replaced by its lower bound is rejected', abs(((np.cosh(q*(np.pi-O))-1)/(q*np.sinh(np.pi*q))*wq).sum()-a1) > 1e-2)
    print('RESULT ALL CHECKS PASSED' if not FAIL else 'RESULT FAILED'); sys.exit(bool(FAIL))
