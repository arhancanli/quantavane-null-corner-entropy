"""Second, separate computation of the numbers of Lemma 9, in floating-point arithmetic: only the area functional is used.
The exact corner is found by Newton's method for the discretized area; H_c is the derivative of the discretized area with respect to a leaf. Nothing is shared with certificate.py."""
import sys
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
N = 1600; s_ = np.linspace(0, 1, N+1); th = np.pi*(s_-np.sin(2*np.pi*s_)/(2*np.pi)*.9); dt = np.diff(th); W = dt/np.sin((th[1:]+th[:-1])/2)**2; FAIL = []
def ok(name, cond, text=''):
    print(('ok      ' if cond else 'FAILED  ')+name+('  '+text if text else ''), flush=True)
    if not cond: FAIL.append(name)
def parts(a0, a1, b0, b1, h, w):
    am, bm, ad, bd = (a0+a1)/2, (b0+b1)/2, (a1-a0)/h, (b1-b0)/h; c = am*bd-ad*bm; D = 1-am*bm-ad*bd-c*c/4; k = w/(2*np.sqrt(D))
    return k*(-bm-c*bd/2), k*(-bd+c*bm/2), k*(-am+c*ad/2), k*(-ad-c*am/2), D
def area(a, b): D = parts(a[:-1], a[1:], b[:-1], b[1:], dt, W)[4]; return ((np.sqrt(D)-1)*W).sum()
def gradient(a, b):
    p = parts(a[:-1], a[1:], b[:-1], b[1:], dt, W); r = []
    for m, d in ((p[0], p[1]), (p[2], p[3])): g = np.zeros(N+1); g[:-1] += m/2-d/dt; g[1:] += m/2+d/dt; r.append(g[1:-1])
    return np.concatenate(r)
def corner(w):
    f = lambda t: ((np.pi-t)*np.cos(t)+np.sin(t))/np.pi; a, b = -w**.5*f(th), -w**.5*f(np.pi-th); n = N-1; x = np.r_[a[1:-1], b[1:-1]]
    F = lambda x: gradient(np.r_[a[0], x[:n], a[-1]], np.r_[b[0], x[n:], b[-1]])
    for _ in range(40):
        J = sp.lil_matrix((2*n, 2*n)); h = 1e-6
        for bl in (0, 1):
            for col in range(3):
                e = np.zeros(2*n); i = np.arange(col, n, 3); e[i+bl*n] = h; dg = (F(x+e)-F(x-e))/(2*h)
                for r in (0, 1):
                    for o in (-1, 0, 1): rr = i+o; k = (rr >= 0) & (rr < n); J[rr[k]+r*n, i[k]+bl*n] = dg[rr[k]+r*n]
        d = sl.spsolve(J.tocsc(), -F(x)); x = x+d*min(1, .5/abs(d).max())
        if abs(d).max() < 1e-9: break
    return np.r_[a[0], x[:n], a[-1]], np.r_[b[0], x[n:], b[-1]]
def scan(w, p):
    a, b = corner(w); C, t = np.cos(th/2), np.sin(th/2); g, h = C**(2*p), t**(2*p); i = np.arange(1, N); i = i[(th[i] > .01) & (th[i] <= np.pi/2)]; out = []
    for ce in (-b/h, a/g):
        lo = 9e9
        for l in np.linspace(0, 1, 61)[1:]:
            c = l*ce[i]; A = lambda j: a[j]-c*g[j]; B = lambda j: b[j]+c*h[j]
            q, z = parts(A(i-1), A(i), B(i-1), B(i), dt[i-1], W[i-1]), parts(A(i), A(i+1), B(i), B(i+1), dt[i], W[i])
            Ga = q[0]/2+q[1]/dt[i-1]+z[0]/2-z[1]/dt[i]; Gb = q[2]/2+q[3]/dt[i-1]+z[2]/2-z[3]/dt[i]; H = (-g[i]*Ga+h[i]*Gb)/((dt[i-1]+dt[i])/2)
            lo = min(lo, np.nanmin(H/c*4*np.sin(th[i])**2*((q[4]+z[4])/2)**1.5/t[i]**(2*p-2)))
        m = (th[1:]+th[:-1])/2; G, Hh = np.cos(m/2)**(2*p), np.sin(m/2)**(2*p); mid = lambda f: (f[1:]+f[:-1])/2; d = lambda f: np.diff(f)/dt
        cm = -mid(b)/Hh if ce[i[0]] > 0 else mid(a)/G; y0 = Hh*mid(a)+G*mid(b); y1 = Hh*d(a)+G*d(b)+cm*p*(np.sin(m)/2)**(2*p-1)
        out.append((lo, (np.hypot(y0, y1)/(2*np.sqrt(G*Hh)))[2:-2].max()))
    return area(a, b), out
if __name__ == '__main__':
    A, out = scan(3.4, 1.25); print('w = 17/5, 2p = 5/2: area %.8f, smallest N_1 %.4f (c>0), %.4f (c<0), slice ratio %.4f' % (A, out[0][0], out[1][0], max(o[1] for o in out)))
    ok('area of the corner', abs(A-.3736646197) < 3e-5); ok('N_1 > 0 on both sides', out[0][0] > .2 and out[1][0] > .2); ok('slice spacelike', max(o[1] for o in out) < 1)
    for w in (.2, 1., 2., 3.): r = scan(w, 1.25)[1]; print('w = %.1f: smallest N_1 %.4f, %.4f, slice ratio %.4f' % (w, r[0][0], r[1][0], max(o[1] for o in r)))
    r = scan(5., 1.25)[1]; ok('control: w = 5 fails', max(o[1] for o in r) > 1 or min(o[0] for o in r) < 0, 'slice ratio %.4f' % max(o[1] for o in r))
    print('RESULT ALL CHECKS PASSED' if not FAIL else 'RESULT FAILED'); sys.exit(bool(FAIL))
