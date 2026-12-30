"""The quantum state of Section 8, with exact arithmetic. Every entropy is p + q log2(3) with rational p, q; signs are decided by comparing integers.
All instances of strong subadditivity (with subadditivity and Araki-Lieb) and of monogamy for the six purified parties A, B, C, D, E, O are checked."""
import itertools, sys
from collections import Counter
from fractions import Fraction as Fr
A, B, C, D, E, O = 1, 2, 4, 8, 16, 32; FULL = 63; FAIL = []
def ok(name, cond, text=''):
    print(('ok      ' if cond else 'FAILED  ')+name+('  '+text if text else ''))
    if not cond: FAIL.append(name)
def sign(x):
    p, q = x; m = p.denominator*q.denominator; p, q = int(p*m), int(q*m)
    if q == 0: return (p > 0)-(p < 0)
    if p >= 0 and q > 0: return 1
    if p <= 0 and q < 0: return -1
    a, b = (2**p, 3**-q) if p > 0 else (3**q, 2**-p); return (a > b)-(a < b)
def add(*t): return sum((x[0] for x in t), Fr(0)), sum((x[1] for x in t), Fr(0))
def mul(k, x): return k*x[0], k*x[1]
def text(x): return '%s %+d log2(3) = %.6f' % (x[0], x[1], float(x[0])+float(x[1])*1.584962500721156) if x[1].denominator == 1 else '%s + (%s) log2(3) = %.6f' % (x[0], x[1], float(x[0])+float(x[1])*1.584962500721156)
def shannon(cnt, N):                    # N = 2^m, all counts of the form 2^i 3^j
    p = q = Fr(0); m = N.bit_length()-1; assert N == 1 << m
    for n in cnt.values():
        j, k = 0, n
        while k % 3 == 0: k //= 3; j += 1
        i = k.bit_length()-1; assert k == 1 << i; p += Fr(n, N)*(m-i); q -= Fr(n, N)*j
    return p, q
def bits(pads=True):                    # b, c, e1, e2 fair bits; A = bc, B = b, C = c+e1, D = (1-b)(1-c)+e2, E = (e1,e2); O purifies the mixture
    out = [(b*c, b, c ^ (e1 & pads), ((1-b)*(1-c)) ^ (e2 & pads), (e1, e2)) for b, c, e1, e2 in itertools.product((0, 1), repeat=4)]
    S = {X: shannon(Counter(tuple(o[i] for i in range(5) if X >> i & 1) for o in out), 16) for X in range(32)}
    S.update({FULL ^ X: S[X] for X in range(32)}); return S
def ququarts(X): n = bin(X & (A | B | E | O)).count('1'); return Fr(2*min(n, 4-n)), Fr(0)     # perfect state of four ququarts on A, B, E, O
def I(S, a, b, k=0): return add(S[a | k], S[b | k], mul(-1, S[k]), mul(-1, S[a | b | k]))
def five(S): return [I(S, A, D, E), I(S, A, D, B | E), I(S, A, D, C | E), I(S, A, D, B | C | E), I(S, B, C, E)]
def ssa(S):
    v = []
    for lab in itertools.product(range(4), repeat=6):
        g = [sum(1 << i for i in range(6) if lab[i] == j) for j in range(4)]
        if g[0] and g[1] and g[0] < g[1]: v.append(sign(I(S, g[0], g[1], g[2])))
    return len(v), sum(s < 0 for s in v)
def mmi(S):
    seen = set()
    for lab in itertools.product(range(4), repeat=6):
        g = [sum(1 << i for i in range(6) if lab[i] == j) for j in range(4)]
        if all(g): seen.add(tuple(sorted(g)))
    v = [sign(add(S[x | y], S[y | z], S[x | z], mul(-1, S[x]), mul(-1, S[y]), mul(-1, S[z]), mul(-1, S[w]))) for x, y, z, w in seen]
    return len(v), sum(s < 0 for s in v)
if __name__ == '__main__':
    one = bits(); T = {X: add(mul(32, one[X]), ququarts(X)) for X in range(64)}
    for name, S in (('one copy of the bits', one), ('32 copies and the ququarts', T)):
        f = five(S); print(name); [print('   I(A:D|%s) = %s' % (k, text(x))) for k, x in zip(('E', 'BE', 'CE', 'BCE'), f)]; print('   I(B:C|E) = %s' % text(f[4]))
    f = five(T); ok('x_E > 0 and the other four are zero', sign(f[0]) > 0 and all(x == (0, 0) for x in f[1:]))
    n, b = ssa(T); ok('strong subadditivity', b == 0, '%d instances, %d violated' % (n, b)); n, b = mmi(T); ok('monogamy', b == 0, '%d instances, %d violated' % (n, b))
    n, b = mmi(one); ok('control: without the ququarts monogamy fails', b == 1, '%d instances, %d violated' % (n, b))
    T31 = {X: add(mul(33, one[X]), ququarts(X)) for X in range(64)}; n, b = mmi(T31); ok('control: with 33 copies monogamy fails', b > 0, '%d violated' % b)
    bad = dict(T); bad[A | B] = add(bad[A | B], (Fr(9), Fr(0))); ok('control: a changed entropy is rejected', ssa(bad)[1] > 0)
    print('RESULT ALL CHECKS PASSED' if not FAIL else 'RESULT FAILED'); sys.exit(bool(FAIL))
