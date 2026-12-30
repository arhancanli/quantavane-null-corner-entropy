"""Computer-assisted part of Theorem 1 (Section 5, Lemma 9): interval arithmetic with the ball arithmetic of FLINT/Arb (python-flint).

Approximate corner: U = r a(theta), V = r b(theta), a = -(sig/2)(q+cos theta), b = -(sig/2)(q-cos theta), sig^2 = w = 17/5, q = 1-s^2/2+sum_{k=3}^{12} a_k s^k, s = sin theta.
Slice: leaves (U-cR, V+cS), R = r C^{2p}, S = r t^{2p}, t = sin(theta/2), C = cos(theta/2), 2p = 5/2, between u = 0 (c = U/R) and v = 0 (c = -V/S).
Only 0 < theta <= pi/2 is needed: the reflection y -> -y exchanges U and V, R and S, c and -c. All quantities are scaled by powers of t, so that the boxes include t = 0.
With these scalings r^2 H_c = t^(2p-2) N(c)/(4 s^2 D_c^(3/2)), where N(c) = N_0 + c N_1(c) is a polynomial in c with coefficients that are functions of t.
The program encloses, on boxes in t that cover [0, 1/sqrt 2] and on pieces of the c-interval that cover it:
  N_1 >= n > 0;  the ratio of the two sides of (20) < 1 at both ends of the c-interval;  D_c > 0;  a < 0, b < 0;
  the loss per unit of ln r, int k N_0^2/(2 n) dtheta with k = the largest t^(2p-2)/(4 s^2 D_c^(3/2)) over the leaves;  the finite area of the approximate corner per unit of ln r;  the values A(17/10), A(34/5) of the corner function."""
import sys
from flint import arb, acb, arb_poly, arb_series, ctx, fmpq
ctx.prec=100
def box(x,y): return arb(x).union(arb(y))
def pw(lo,hi,e):       # t^e on [lo,hi], monotone, e>0
    f=lambda x: arb(0) if x==0 else arb(x)**arb(e)
    return f(lo).union(f(hi))
def up(x): return x.abs_upper()
def lowb(x): return x.lower()
class Corner:
    def __init__(s,w,coef,two_p=fmpq(5,2)):
        s.w=arb(w); s.sig=s.w.sqrt(); s.a=[arb(c) for c in coef]; s.p=two_p/2
    def base(s,t):       # mean value form: value at the midpoint + derivative on the box times the width
        m=arb(t.mid()); d=t-m; v=s.base0(m); z=s.base0(arb_series([t,1],2)); return [x+arb_series(y)[1]*d for x,y in zip(v,z)]
    def base0(s,t):      # scaled profile at t=sin(theta/2): C,S,cos,a,a',a'',b/t^3,b'/t^2,b''/t
        C=(1-t*t).sqrt(); S=2*C*t; k=1-2*t*t; A=s.a; one=arb(1); K=range(3,3+len(A)); h=s.sig/2
        r=lambda f,sh: sum((f(j)*A[j-3]*S**(j-sh) for j in K),arb(0))
        q=1-S*S/2+r(lambda j:1,0); dq=k*(-S+r(lambda j:j,1)); ddq=k*k*(-1+r(lambda j:j*(j-1),2))-S*(-S+r(lambda j:j,1))
        p1=-h*(q+k); p2=-h*(dq-S); p2d=-h*(ddq-k)
        b0=r(lambda j:1,3)+S/(4*(1-S*S/2+k))
        b1=S/(1+k)+k*r(lambda j:j,3)
        b2=k*S/(1+k)+S+k*k*r(lambda j:j*(j-1),3)-S*S*r(lambda j:j,3)
        return C,S,k,p1,p2,p2d,-h*(2*C)**3*b0,-h*(2*C)**2*b1,-h*(2*C)*b2
    def polys(s,lo,hi):
        P=lambda *c: arb_poly(list(c)); t=box(lo,hi); p=s.p; e=2*p-2; C,S,k,a0,a1,a2,b0,b1,b2=s.base(t); m=pw(lo,hi,1-e); te=pw(lo,hi,e); t1=pw(lo,hi,1+e); t2=pw(lo,hi,2+e)
        pp=arb(p); g=C**arb(2*p); g1=-pp*C**arb(2*p-1)*t; g2=pp/2*((2*pp-1)*C**arb(2*p-2)*t*t-g)
        p1=P(a0,-g); p2=P(a1,-g1); p3=P(a2,-g2); q1=P(m*b0,1); q2=P(m*b1,pp*C); q3=P(m*b2,pp/2*((2*pp-1)*C*C-t*t)); T=lambda x:P(x)
        J=p1*q2-T(t)*p2*q1; Jd=p1*q3-T(t*t)*p3*q1
        D=P(1)-T(t1)*(T(t)*p1*q1+p2*q2)-T(t1*t1/4)*J*J
        Dd=P(0)-(T(t*t)*p2*q1+T(t)*p1*q2+T(t)*p3*q2+p2*q3)-T(t1/2)*J*Jd
        Dp1=P(0)-q1-T(te/2)*J*q2; Dp2=P(0)-q2+T(t2/2)*J*q1; Dp2d=P(0)-q3+T(t2/2)*(Jd*q1+J*q2)
        # D_q: J p2 etc carry t^(1+e); derivative of J carries t^e
        Dq1=P(0)-p1+T(t1/2)*J*p2; Dq2=P(0)-p2-T(t1/2)*J*p1; Dq2d=P(0)-p3-T(te/2)*(Jd*p1+T(t)*J*p2)
        BU=T(2)*D*(Dp2d-T(k/C)*Dp2-T(t*t)*Dp1)-T(t1)*Dp2*Dd
        BV=T(t*t)*(T(2)*D*(Dq2d-Dq1)-T(te)*Dq2*Dd)-T(2*t*k/C)*D*Dq2
        N=T(g)*BU-BV
        cp=-m*b0; cm=a0/g
        # spacelike condition at the two ends, divided by t^p; bound 2 C^p
        tp=pw(lo,hi,p); t3=pw(lo,hi,3-p); tj=pw(lo,hi,p-1); J0=pp*C**arb(2*p-1); rat=[]
        for c in (cp,cm):
            x=tp*a0+g*t3*b0; y=tp*a1+g*pw(lo,hi,2-p)*b1+c*tj*J0
            rat.append(up((up(x)*up(x)+up(y)*up(y)).sqrt()/(2*C**arb(p)))) 
        s.neg = s.neg and bool(a0 < 0) and bool(b0 < 0) and all(bool(z < 1) for z in rat)   # an undefined number counts as a failure
        return N,D,cp,cm,rat
    def check(s,n,M):
        s.bad=[]; s.neg=True
        root=arb(fmpq(1,2)).sqrt().upper(); nmin=[None,None]; dmin=None; rmax=arb(0); loss=arb(0); X=[arb(fmpq(i,n))*arb(root) for i in range(n+1)]; X=[arb(0)]+[arb(x.mid()) for x in X[1:-1]]+[arb(root)]
        for i in range(n):
            N,D,cp,cm,rat=s.polys(X[i],X[i+1]); rmax=max(rmax,*rat,key=lambda z:float(z.upper())); co=N.coeffs(); N0=co[0]; N1=arb_poly(co[1:]); N1d=N1.derivative(); Dd=D.derivative(); loc=None; ld=None
            for sd,ce in ((0,cp),(1,cm)):
                e=arb(up(ce)); sg=1 if sd==0 else -1
                for j in range(M):
                    m=sg*e*arb(fmpq(2*j+1,2*M)); dc=e*arb(0,1)/(2*M); c=m+dc; v=(N1(m)+N1d(c)*dc).lower(); d=(D(m)+Dd(c)*dc).lower()
                    if not (v>0): 
                        s.bad.append((i,sd,j))
                        continue
                    nmin[sd]=v if nmin[sd] is None or v<nmin[sd] else nmin[sd]; loc=v if loc is None or v<loc else loc; ld=d if ld is None or d<ld else ld; dmin=d if dmin is None or d<dmin else dmin
            if loc is None: continue
            C=(1-box(X[i],X[i+1])**2).sqrt(); n0=s.n0hat(X[i],X[i+1]); e1=2-2*s.p+1; loss+=n0*n0/(8*C**3*arb(ld)**arb(fmpq(3,2))*arb(loc))*(pw(X[i+1],X[i+1],e1)-pw(X[i],X[i],e1))/arb(e1)
        s.res=dict(n=nmin,d=dmin,ratio=rmax,loss=loss)
        return s.res
    def n0hat(s,lo,hi):  # N_0 = t^(1-e) n0hat: the case c=0 with the exact powers of t (b ~ t^3)
        t=box(lo,hi); C,S,k,a0,a1,a2,b0,b1,b2=s.base(t); g=C**arb(2*s.p); e=2*s.p-2; J=a0*b1-t*a1*b0; Jd=a0*b2-t*t*a2*b0; t2=t*t
        D=1-t2*(t*a0*b0+a1*b1)-t2*t2*J*J/4; Dd=-(t2*a1*b0+t*a0*b1+t*a2*b1+a1*b2)-t2/2*J*Jd
        Dp1=-b0-t/2*J*b1; Dp2=-b1+t*t2/2*J*b0; Dp2d=-b2+t*t2/2*(Jd*b0+J*b1)
        Dq1=-a0+t2/2*J*a1; Dq2=-a1-t2/2*J*a0; Dq2d=-a2-t/2*(Jd*a0+t*J*a1)
        BU=2*D*(Dp2d-k/C*Dp2-t2*Dp1)-t2*Dp2*Dd
        return g*BU-(pw(lo,hi,e+1)*(2*D*(Dq2d-Dq1)-t*Dq2*Dd)-2*D*pw(lo,hi,e)*k/C*Dq2)
    def area(s):       # per unit of ln r, both halves: 2 int (sqrt D -1)/s^2 dtheta
        def f(z,analytic):
            t=z; C=(1-t*t).sqrt(analytic); S=2*C*t; k=1-2*t*t; K=range(3,3+len(s.a)); r=lambda f,sh: sum((f(j)*acb(s.a[j-3])*S**(j-sh) for j in K),acb(0)); h=s.sig/2
            q=1-S*S/2+r(lambda j:1,0); dq=k*(-S+r(lambda j:j,1)); a0=-h*(q+k); a1=-h*(dq-S)
            b0=-h*(2*C)*(2*C)*S*(r(lambda j:1,3)+S/(4*(1-S*S/2+k)))        # b/t^2
            b1=-h*(2*C)**2*(S/(1+k)+k*r(lambda j:j,3))                      # b'/t^2
            J=a0*b1-a1*b0; X=-(a0*b0+a1*b1)-t*t*J*J/4; D=1+t*t*X
            return X/(4*C*C*(1+D.sqrt(analytic)))*2/C*2
        return acb.integral(f,0,acb(arb(fmpq(1,2)).sqrt()),rel_tol=arb(2)**-60,abs_tol=arb(2)**-60).real
# exact corner function from its two integrals
def TA(g):
    g=acb(g); K=(acb(fmpq(1,4))-g*g).sqrt(); Y=lambda x: x*x/2+g*(1+x**4)/2
    th=acb.integral(lambda x,an: 2*x/(Y(x)+x*Y(x).sqrt(an)),0,1).real; A=acb.integral(lambda x,an: (1+2*g*x*x)/Y(x).sqrt(an),0,1).real
    g=g.real; return (1/(2*g)).acosh()+K.real*th, A-2*(g+fmpq(1,2)).sqrt()
def Aexact(w):
    T=(1+arb(w)/2).acosh(); lo,hi=fmpq(1,1000),fmpq(4999,10000); assert TA(arb(lo))[0]>T and TA(arb(hi))[0]<T
    for _ in range(60):
        m=(lo+hi)/2; v=TA(arb(m))[0]
        if v>T: lo=m
        elif v<T: hi=m
        else: break
    return TA(box(lo,hi))[1]

A34=["0.1049603","-0.1259879","0.0583277","-0.1719675","0.5806815","-1.4956718","2.3916508","-2.3336654","1.2662138","-0.2978195"]
A68=["0.0691317","-0.1254079","0.0410824","-0.2517029","1.7629871","-9.1018608","29.7522642","-61.0148148","70.5052618","-21.5080148","-55.6601017","75.3662509","-22.5487629","-24.0469978","22.2040644","-5.5443587"]
FAIL=[]
def ok(name,cond,text=''):
    print(('ok      ' if cond else 'FAILED  ')+name+('  '+text if text else ''),flush=True)
    if not cond: FAIL.append(name)
def passed(K,r): return not K.bad and K.neg and r['n'][0] is not None and r['n'][1] is not None and bool(r['d']>0) and bool(r['ratio']<1)
if __name__=='__main__':
    n,M=(int(sys.argv[1]),int(sys.argv[2])) if len(sys.argv)>2 else (6000,64); f=lambda x,k=8: arb(x).str(k,radius=False)
    print('covered: t in [0, 1/sqrt 2] by %d boxes with common end points, each c-interval by %d pieces on each side of 0'%(n,M))
    K=Corner(fmpq(17,5),A34); r=K.check(n,M); ok('slice spacelike, leaves with the right sign',passed(K,r),'boxes not decided: %d'%len(K.bad))
    print('   N_1 >= %s (c>0), %s (c<0);  D_c >= %s;  ratio <= %s'%(f(r['n'][0]),f(r['n'][1]),f(r['d']),f(r['ratio'])))
    loss=up(r['loss']); a=K.area(); lo,hi=Aexact(fmpq(17,10)),Aexact(fmpq(34,5)); print('   loss per unit of ln r <= %s;  area of the approximate corner %s'%(f(loss),a.str(14)))
    print('   A(17/10) = %s,  A(34/5) = %s'%(lo.str(14),hi.str(14))); ex=4*(a-loss)-hi-4*lo; ok('excess per unit of ln r is at least 0.0287',bool(ex>arb('0.0287')),ex.str(10))
    m=Aexact(fmpq(17,5)); ok('area of the approximate corner agrees with A(17/5)',bool(abs(a-m)<arb('1e-8')),m.str(14))
    K=Corner(fmpq(34,5),A68); r=K.check(300,16); ok('control: the same slice fails at the product 34/5',not passed(K,r),'ratio up to %s'%f(r['ratio']))
    K=Corner(fmpq(17,5),A34,fmpq(29,10)); r=K.check(1500,48); ok('control: 2p = 29/10 is not accepted',not passed(K,r),'boxes not decided: %d'%len(K.bad))
    K=Corner(fmpq(17,5),['0.2']+A34[1:]); r=K.check(1500,48); ok('control: a wrong profile gives a large loss',bool(4*r['loss']>arb('0.0286')) or not passed(K,r),'loss %s'%f(r['loss']))
    print('RESULT ALL CHECKS PASSED' if not FAIL else 'RESULT FAILED'); sys.exit(bool(FAIL))
