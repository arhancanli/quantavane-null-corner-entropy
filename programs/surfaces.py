"""Direct computation of extremal surfaces with toothed edges, in floating-point arithmetic; an illustration, not used in a proof.
Unknowns U = r a(l, theta), V = r b(l, theta), l = ln r; bilinear finite elements, Newton's method for the area functional alone.
Right edge u = -y f(ln y), left edge v = -|y| h(ln |y|). First part: teeth with the period P in ln r. Second part: one lens for each party and no corner."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl, sys
def solve(gR,hL,P,Nx,Nt,steps=(1.,),ret=False):
    s=np.linspace(0,1,Nt+1); th=np.pi*(s-np.sin(2*np.pi*s)/(2*np.pi)*.75); x=np.arange(Nx)*P/Nx; dx=P/Nx
    bR,bL=-gR(x),-hL(x); n=Nx*(Nt+1); idx=lambda i,j:(i%Nx)*(Nt+1)+j
    I,J=np.meshgrid(np.arange(Nx),np.arange(Nt),indexing='ij'); I=I.ravel(); J=J.ravel()
    nod=np.stack([idx(I,J),idx(I+1,J),idx(I,J+1),idx(I+1,J+1)],1); dt=th[J+1]-th[J]
    G=1/np.sqrt(3); rows=[]; gp=[(.5*(1+a*G),.5*(1+b*G)) for a in (-1,1) for b in (-1,1)]; Bs=[];Ws=[]
    for u,v in gp:
        N=np.array([(1-u)*(1-v),u*(1-v),(1-u)*v,u*v]); Nu=np.array([-(1-v),1-v,-v,v])/dx; Nv=np.array([-(1-u),-u,1-u,u])
        t=th[J]+v*dt; Bs.append(np.stack([np.broadcast_to(N+Nu,(len(I),4)),Nv[None]/dt[:,None]],1)); Ws.append(dx*dt/4/np.sin(t)**2)
    B=np.concatenate(Bs); W=np.concatenate(Ws); C=np.tile(nod,(4,1)); m=len(W)       # B: m x 2 x 4
    free=np.array([idx(i,j) for i in range(Nx) for j in range(1,Nt)]); mask=np.zeros(2*n,bool); mask[free]=1; mask[free+n]=1
    a=np.zeros(n); b=np.zeros(n); jj=np.arange(Nt+1); A2=lambda f0,f1:(f0[:,None]*np.cos(th/2)[None]**4+f1[:,None]*np.sin(th/2)[None]**4)
    dof=np.concatenate([C,C+n],1); R=np.repeat(dof,8,1).ravel(); K=np.tile(dof,(1,8)).ravel()
    X=np.zeros(2*n)
    for lam in steps:
        X0=np.concatenate([A2(bR,0*bR).ravel(),lam*A2(0*bL,bL).ravel()])
        if lam==steps[0]:                         # linear extension (Hessian at zero): exact for V=0
            h0=np.zeros((m,4,4)); h0[:,[0,1],[2,3]]=-1; h0[:,[2,3],[0,1]]=-1; B0=np.zeros((m,4,8)); B0[:,:2,:4]=B; B0[:,2:,4:]=B
            e0=np.einsum('mai,mab,mbj,m->mij',B0,h0,B0,W); M0=sp.csr_matrix((e0.ravel(),(R,K)),(2*n,2*n)); X=np.where(mask,0,X0)
            X[mask]=sl.spsolve(M0[mask][:,mask].tocsc(),-(M0@X)[mask])
        else: X[n:]*=lam/last
        last=lam
        bd=~mask; X[bd]=X0[bd]
        for it in range(40):
            p=np.einsum('mij,mj->mi',B,X[:n][C]); q=np.einsum('mij,mj->mi',B,X[n:][C]); c=p[:,0]*q[:,1]-p[:,1]*q[:,0]
            D=1-(p*q).sum(1)-c*c/4
            if D.min()<=0: return (np.nan,lam,D.min())
            r=np.sqrt(D); dD=np.stack([-q[:,0]-c*q[:,1]/2,-q[:,1]+c*q[:,0]/2,-p[:,0]+c*p[:,1]/2,-p[:,1]-c*p[:,0]/2],1)
            gc=np.stack([q[:,1],-q[:,0],-p[:,1],p[:,0]],1); H=-np.einsum('mi,mj->mij',gc,gc)/2
            for (i,j,v) in ((0,2,-1.),(1,3,-1.)): H[:,i,j]+=v; H[:,j,i]+=v
            for (i,j,sg) in ((0,3,1.),(1,2,-1.)): H[:,i,j]-=sg*c/2; H[:,j,i]-=sg*c/2
            g=dD/(2*r[:,None])*W[:,None]; HH=(H/(2*r[:,None,None])-np.einsum('mi,mj->mij',dD,dD)/(4*r**3)[:,None,None])*W[:,None,None]
            BB=np.zeros((m,4,8)); BB[:,:2,:4]=B; BB[:,2:,4:]=B
            F=np.bincount(dof.ravel(),np.einsum('mij,mi->mj',BB,g).ravel(),2*n); el=np.einsum('mai,mab,mbj->mij',BB,HH,BB)
            M=sp.csr_matrix((el.ravel(),(R,K)),(2*n,2*n))[mask][:,mask]; d=sl.spsolve(M.tocsc(),-F[mask]); st=min(1,2/np.abs(d).max()); X[mask]+=st*d
            if np.abs(d).max()<1e-10: break
    p=np.einsum('mij,mj->mi',B,X[:n][C]); q=np.einsum('mij,mj->mi',B,X[n:][C]); c=p[:,0]*q[:,1]-p[:,1]*q[:,0]; D=1-(p*q).sum(1)-c*c/4
    return ((np.sqrt(D)-1)*W).sum()/P,it,D.min()
FAIL = []
def ok(name, cond, text=''):
    print(('ok      ' if cond else 'FAILED  ')+name+('  '+text if text else ''), flush=True)
    if not cond: FAIL.append(name)
def tooth(P, c):                       # cos^2 bump on half a period around c, mean 1
    return lambda x: 4*np.where(abs((x-c+P/2) % P-P/2) < P/4, np.cos(np.pi*((x-c+P/2) % P-P/2)/(P/2))**2, 0.)
def mean1(f, P, Nx): m = f(np.arange(Nx)*P/Nx).mean(); return lambda x: f(x)/m
def total(*f): return lambda x: sum(k*g(x) for k, g in f)
def table(right, left, P, Nx, Nt, st):  # right = (B, C), left = (A, D): x_E, x_1, x_2 per unit of l; x_3 = y = 0 exactly
    B, C = right; A, D = left; S = lambda u, v: solve(total(*[(1, f) for f in u]), total(*[(1, f) for f in v]), P, Nx, Nt, st)[0]
    s = {'ABDE': S([C], [A, D]), 'ACDE': S([B], [A, D]), 'AE': S([B, C], [A]), 'DE': S([B, C], [D]), 'ADE': S([B, C], [A, D]), 'ABE': S([C], [A]), 'BDE': S([C], [D]), 'ACE': S([B], [A]), 'CDE': S([B], [D])}
    return s['AE']+s['DE']-s['ADE'], s['ABE']+s['BDE']-s['ABDE'], s['ACE']+s['CDE']-s['ACDE']
if __name__ == '__main__':
    one = lambda k: (lambda x: k+0*x); v = [solve(one(1.), one(1.7), 1., 4, n)[0] for n in (50, 100)]; r = (4*v[1]-v[0])/3
    ok('straight rays, product 1.7', abs(r-.2191314606) < 5e-5, 'area %.6f, formula 0.219131' % r); st = (.1, .25, .4, .6, .8, 1.); ex = []
    for P in (2., 1., .5):
        Nx, Nt = 32, 80; f = [mean1(tooth(P, c), P, Nx) for c in (P/4, 3*P/4)]; b = [total((1.7, g)) for g in f]
        xE, x1, x2 = table(b, f, P, Nx, Nt, st); ex.append(xE-x1-x2); print('period %.1f: x_E = %.4f, x_1 = %.4f, x_2 = %.4f, excess %.4f' % (P, xE, x1, x2, ex[-1]))
    print('limit of fine teeth (corner function): x_E = 0.1579, x_1 = x_2 = 0.0646, excess 0.0287')
    ok('excess grows towards the limit', ex[0] < ex[1] < ex[2] < .0288 and ex[1] > 0)
    P = 14.; h = lambda c, k: (lambda x: k*np.where(abs(x-P/2-c) < .25, np.cos(np.pi*np.clip((x-P/2-c)/.5, -1, 1))**2, 0.)); l = [h(-.25, 3.), h(.25, 3.)]
    xE, x1, x2 = [P*z for z in table(l, l, P, 224, 40, (.15, .4, .7, 1.))]; ok('four single lenses, no corner', xE > 1.15*(x1+x2), 'x_E = %.6f, x_1 = %.6f, x_2 = %.6f, ratio %.3f' % (xE, x1, x2, xE/(x1+x2)))
    print('RESULT ALL CHECKS PASSED' if not FAIL else 'RESULT FAILED'); sys.exit(bool(FAIL))
