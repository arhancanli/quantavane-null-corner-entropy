"""Floating-point test of the lemma on slices swept out by exact corners (all products w = alpha*beta > -4).
One formula for all w: the corner surface with the edge u = -alpha y (y>0), v = -beta |y| (y<0) consists of the points
tau*(u,v,y,z) = tau*(-alpha*a(s), -beta*a(-s), a(s)-a(-s), X^(-1/2)), X = 1/2 + g cosh s, where a'' + (3/2)(X'/X) a' - a/(4X) = 0, a(-oo) = 0, a(oo) = 1,
and w = (1/(1/2+g) - 1)/a(0)^2. Moving along a path with alpha' > 0, beta' < 0 the surfaces must sweep out a spacelike hypersurface:
R = -dU/dc > 0, S = dV/dc > 0, |S grad U + R grad V|^2 < 4 R S at fixed (y,z)."""
import sys
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
FAIL = []
def ok(name, c, text=''):
    print(('ok      ' if c else 'FAILED  ')+name+'  '+text, flush=True)
    if not c: FAIL.append(name)
SM = 24.
def curve(g):                                  # a(s) for s >= 0 and a(-s), on a grid
    X = lambda s: .5+g*np.cosh(s)
    f = lambda s, y: [y[1], -1.5*g*np.sinh(s)/X(s)*y[1]+y[0]/(4*X(s)), y[3], -1.5*g*np.sinh(s)/X(s)*y[3]+y[2]/(4*X(s))]
    s = np.linspace(0, SM, 2401); y = solve_ivp(f, (0, SM), [1, 0, 0, 1], t_eval=s, method='DOP853', rtol=1e-12, atol=1e-14).y
    # tails: y(oo) = y(SM) + y'(SM)/1.5 up to terms of relative size e^(-SM)
    E, O = y[0]/(y[0, -1]+y[1, -1]/1.5), y[2]/(y[2, -1]+y[3, -1]/1.5); return s, .5*(E+O), .5*(E-O), X(s)
def w_of_g(g): s, a, b, X = curve(g); return (1/(.5+g)-1)/a[0]**2
def angle(g):                                  # the public formula: w from g < 1/2
    return np.arccosh(1/(2*g))+np.sqrt(.25-g*g)*quad(lambda s: 1/((.5+g*np.cosh(s))+np.sqrt(.5+g*np.cosh(s))), 0, 60, epsabs=1e-13)[0]
for g in (.376551, .306825, .1): w = w_of_g(g); ok('the two formulas for w agree, g = %g' % g, abs(w/(2*np.cosh(angle(g))-2)-1) < 1e-7, 'w = %.7f' % w)
def g_of_w(w): return brentq(lambda lg: w_of_g(np.exp(lg))-w, np.log(1e-5), np.log(1e5), xtol=1e-13)
def shape(w, th):                              # u/(-alpha) and v/(-beta) at r = 1 as functions of theta <= pi/2 and of pi - theta, with derivatives
    if abs(w) < 1e-12: g = .5
    else: g = np.exp(g_of_w(w))
    s, a, b, X = curve(g); rho = np.sqrt((a-b)**2+1/X); t = np.arctan2(1/np.sqrt(X), a-b); i = np.argsort(t)     # s >= 0: theta from pi/2 down to 0
    Fa, Fb = CubicSpline(t[i], (a/rho)[i]), CubicSpline(t[i], (b/rho)[i]); lo = th <= np.pi/2; tt = np.where(lo, th, np.pi-th)
    A = np.where(lo, Fa(tt), Fb(tt)); dA = np.where(lo, Fa(tt, 1), -Fb(tt, 1)); B = np.where(lo, Fb(tt), Fa(tt)); dB = np.where(lo, Fb(tt, 1), -Fa(tt, 1)); return A, dA, B, dB
def spread(al, be, da, db, th, h=1e-3):        # smallest margin 1 - |S gradU + R gradV|/(2 sqrt(RS)), signs of R and S, smallest D
    U = lambda e: [-(al+e*da)*x for x in shape((al+e*da)*(be+e*db), th)[:2]]; V = lambda e: [-(be+e*db)*x for x in shape((al+e*da)*(be+e*db), th)[2:]]
    u0, du0 = U(0); v0, dv0 = V(0); R = -(U(h)[0]-U(-h)[0])/(2*h); S = (V(h)[0]-V(-h)[0])/(2*h)
    D = 1-(u0*v0+du0*dv0)-.25*(u0*dv0-du0*v0)**2; q = np.sqrt((S*u0+R*v0)**2+(S*du0+R*dv0)**2)/(2*np.sqrt(np.maximum(R*S, 1e-300))); return 1-q, R, S, D
th = np.concatenate([np.linspace(.03, np.pi-.03, 120)]); rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 5); n = int(sys.argv[2]) if len(sys.argv) > 2 else 60
rows = []; bad = 0
for i in range(n):
    w = [-4+10**rng.uniform(-2, .6), 10**rng.uniform(-1, 3), rng.uniform(-3.5, 6)][i % 3]; lam = np.exp(rng.normal()*.7); al, be = np.sqrt(abs(w))*lam, np.sign(w)*np.sqrt(abs(w))/lam
    if rng.random() < .5: al, be = -al, -be
    da, db = np.exp(rng.normal(size=2)*1.5); sc = .1*min(1, (4+w)/5)/(abs(al)*db+abs(be)*da+np.sqrt(da*db)); m, R, S, D = spread(al, be, da*sc, -db*sc, th, 1e-1); rows.append((w, m.min(), R.min()/R.max(), S.min()/S.max(), D.min())); bad += not (m.min() > 0 and R.min() > 0 and S.min() > 0 and D.min() > 0)
r = np.array(rows); ok('%d corners with random path directions: R, S > 0, spacelike, D > 0' % n, bad == 0, 'w from %.3f to %.0f, smallest margin %.5f at w = %.4f, smallest D %.4f' % (r[:, 0].min(), r[:, 0].max(), r[:, 1].min(), r[r[:, 1].argmin(), 0], r[:, 4].min()))
i = r[:, 0] < -3; print('        for w < -3: w, margin, 1-sqrt|w|/2 (the margin of translations): '+'; '.join('%.4f %.5f %.5f' % (a, b, 1-np.sqrt(-a)/2) for a, b in sorted(zip(r[i, 0], r[i, 1]))[:8]))
m, R, S, D = spread(1.2, 1.1, .05, .05, th); ok('control: a path with beta increasing is rejected', not (m.min() > 0 and S.min() > 0), 'smallest S %.3g' % S.min())
m, R, S, D = spread(1.2, 1.1, .05, -.05, th); m2 = 1-np.sqrt(4)*(1-m); ok('control: with R and S replaced by R/2 and S/2 on the right side only, the margin fails near the middle or is much smaller', m2.min() < m.min()-.05, '%.3f against %.3f' % (m2.min(), m.min()))
# the coefficient at the ray: dV/dc = (2/3)(beta^2 phi(w) alpha' + h(w) |beta'|) theta^3, phi = -A'', h = (wA')'
def Ap(w):                                     # A'(w) = k/(2 sinh theta) for w > 0
    g = np.exp(g_of_w(w)); return np.sqrt(.25-g*g)/(2*np.sinh(np.arccosh(1+w/2)))
for w in (.7, 3.4, 30.):
    e = 1e-3*w; A1 = Ap(w); A2 = (Ap(w+e)-Ap(w-e))/(2*e); al = be = np.sqrt(w); da, db = .7, -.4; t = np.array([.04, .06, .08])
    m, R, S, D = spread(al, be, da*1e-2, db*1e-2, t); c = np.polyfit(t**2, S/t**3/1e-2, 1)[1]; f = 2/3*(be**2*(-A2)*da+(A1+w*A2)*abs(db)); ok('coefficient at the ray, w = %g' % w, abs(c/f-1) < 2e-2, '%.6f and %.6f' % (c, f)); ok('control: without the second term it does not fit', abs(c/(2/3*be**2*(-A2)*da)-1) > .05)
print('RESULT ALL CHECKS PASSED' if not FAIL else 'RESULT FAILED'); sys.exit(bool(FAIL))
