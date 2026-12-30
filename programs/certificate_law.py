"""Certificate (ball arithmetic, FLINT/Arb) for the lemma on h(w) = (w A'(w))' in Section 7 of the paper:
(b) 9 h(w+4) >= h(w) for 0 <= w <= 10 (w >= 10 is done by hand, from w(0.2179) < 10), and (c) (sqrt h(2) + 2 sqrt h(4))^2 + h(4) >= 2 h(0).
theta = arccosh(1/2g) + k J, k = sqrt(1/4-g^2), J = int_0^oo ds/(X+sqrt X), X = 1/2 + g cosh s; k' = dk/dtheta = 1/(1/(2g^2) + J + k^2 K/g), K = -dJ/dg;
h = (k' + k/sinh theta)/(w+4), w = 2 cosh theta - 2. By hand: h falls in w, and w falls in g. So h at a finite set of g bounds h on the intervals between them:
for w in [wa, wb]: h(w) <= h(wa) and h(w+4) >= h(wb+4) >= h at the first grid point above wb+4. Neighbouring intervals share the same end point."""
import sys
from flint import arb, acb, ctx
ctx.prec = 80
def integral(F, tail, S=60):                    # int_0^oo; the rest beyond S lies in [0, tail(S)]
    v = arb(0); a = 0
    for b in [1, 2, 4, 8, 16, 32, S]: v += acb.integral(lambda s, an: F(s, an), acb(a), acb(b)).real; a = b
    return v+arb(0, tail(S))                    # symmetric ball, wider than needed
def data(g):
    g = arb(g) if not isinstance(g, arb) else g; G = acb(g); k = (arb(1)/4-g*g).sqrt()
    X = lambda s: acb(0.5)+G*s.cosh()
    J = integral(lambda s, an: 1/(X(s)+X(s).sqrt(analytic=an)), lambda S: float(2/g)*2.718**(-S)*1.01)
    K = integral(lambda s, an: s.cosh()*(1+1/(2*X(s).sqrt(analytic=an)))/(X(s)+X(s).sqrt(analytic=an))**2, lambda S: float(4/g**2)*2.718**(-S)*1.01)
    th = (1/(2*g)).acosh()+k*J; kp = 1/(1/(2*g*g)+J+k*k*K/g); w = 2*th.cosh()-2; return th, k, kp, w, (kp+k/th.sinh())/(w+4)
BAD = []
def ok(name, c, text=''):
    print(('ok      ' if c else 'FAILED  ')+name+'  '+text)
    if not c: BAD.append(name)
th, k, kp, w, h = data(arb('0.306825')); ok('the value of the table in Section 1: w(g = 0.306825) = 3.4', abs(float(w)-3.4) < 1e-4, 'w %.6f' % float(w))
h0 = 1/(2*arb.pi())                             # h(0) = A'(0)
gs = [arb(x)/1000 for x in range(495, 120, -5)]; D = [data(g) for g in gs]; W = [d[3] for d in D]; H = [d[4] for d in D]
ok('w grows and h falls along the grid', all(W[i] < W[i+1] and H[i] > H[i+1] for i in range(len(W)-1)) and H[0] < h0, '%d values, w from %.4f to %.3f' % (len(W), float(W[0]), float(W[-1])))
def lower(w):                                   # a lower bound of h(w)
    for a, b in zip(W, H):
        if a > w: return b
    raise ValueError
def upper(w):                                   # an upper bound of h(w)
    return [b for a, b in zip(W, H) if a < w][-1]
def part_b(factor):                             # is factor*h(w+4) >= h(w) proved on every interval of the grid up to w > 10?
    worst, good, end = None, True, arb(0)
    for i in range(-1, len(W)-1):
        wa, ha = (arb(0), h0) if i < 0 else (W[i], H[i]); wb = W[i+1]
        if wa > 10: break
        r = factor*lower(wb+4)/ha; good = good and bool(r > 1); worst = r if worst is None or r.mid() < worst.mid() else worst; end = wb
    return good and bool(end > 10), worst, end
def part_c(bound): c2, c4 = lower(arb(2))/h0, lower(arb(4))/h0; v = (c2.sqrt()+2*c4.sqrt())**2+c4; return bool(v > bound), c2, c4, v
g1, worst, end = part_b(9); ok('(b) on [0, 10]', g1, 'covered: [0, %.3f], smallest 9 h(w+4)/h(w) %s' % (float(end), worst.str(8)))
g2, c2, c4, v = part_c(2); ok('(c)', g2, 'lower bounds of h(2)/h(0), h(4)/h(0) and of the value, rounded: %.6f, %.6f, %.6f' % (float(c2), float(c4), float(v)))
a, b = arb('0.384'), arb('0.193'); ok('the numbers of the text: 1.74, 0.384, 0.193, 2.43', worst > arb('1.74') and c2 > a and c4 > b and (a.sqrt()+2*b.sqrt())**2+b > arb('2.43'))
d = data(arb('0.2179')); ok('for w >= 10: w(0.2179) < 10 and k > 0.45', d[3] < 10 and d[1] > arb('0.45'), 'w %.4f, k %.5f' % (float(d[3]), float(d[1])))
# controls: wrong statements that must not pass
# the grid gives 0.1935 < h(4)/h(0) < 0.2038; so the statement with a factor below 1/0.2038 = 4.907 is false at w = 0, and with 5 the grid does not decide it
ok('control: with 4.5 in the place of 9, (b) is rejected', not part_b(arb('4.5'))[0]); u = arb('4.5')*upper(arb(4))/h0; ok('control: this is right, because the statement with 4.5 is false at w = 0', u < 1, '4.5 h(4)/h(0) <= %s' % u.str(6))
ok('control: with 2.5 in the place of 2, (c) is rejected', not part_c(arb('2.5'))[0])
q = lambda w: (4-w)/(4+w)**3                    # h for the Pick function -1/(4+w)
ok('control: for the function -1/(4+w) in the place of A, h is negative at w = 5', q(arb(5)) < 0, q(arb(5)).str(6))
print('RESULT ALL CHECKS PASSED' if not BAD else 'RESULT FAILED'); sys.exit(bool(BAD))
