"""Second implementation of the linear and semidefinite programs, written from the equations of the paper only.
It shares no code with the other scripts and prints Table 1, Table 2 and the PPT bound at seven points.
Usage: python independent_check.py            (about one minute)"""
import warnings, time
import numpy as np, cvxpy as cp, scipy.sparse as sp
from scipy.optimize import linprog
warnings.filterwarnings("ignore")
pi=np.pi
# coordinates (id,P,Za,ZaP,K,ZaK)
def U(p): return np.array([np.cos(p)**2,np.sin(p)**2,0,0,np.sin(2*p)/2,0])
def mP(v): return np.array([v[1],v[0],v[3],v[2],-v[4],-v[5]])
def mZ(v): return np.array([v[2],v[3],v[0],v[1],v[5],v[4]])
def T(w,p): return w[0]*U(p)+w[1]*mZ(U(p))+w[2]*U(-p)+w[3]*mZ(U(-p))
seps=[[.5 if k in (i,j) else 0 for k in range(4)] for i in range(4) for j in range(i+1,4)]
def lp(w,t,phis):
    C=[];c=[]
    for p in phis:
        for s in [w]+seps:
            v=T(s,p); C+=[v,mP(v),mZ(v),mZ(mP(v))]
    C+=list(np.eye(6)); c=np.r_[np.ones(len(C)-2),4,4]
    A=np.array(C).T
    r=linprog(np.r_[c,c],A_eq=np.c_[A,-A],b_eq=U(t),method='highs'); assert r.status==0; return r.fun
wer=lambda F:[F]+[(1-F)/3]*3
G=np.linspace(-pi/2,pi/2,1441)
fam=lambda F,t:lp(wer(F),t,G); mix=lambda F,t:lp(wer(F),t,[t])
print('TABLE 2: theta/pi F fam dil(or in range?) mix cut 2/F-1')
for a,F in [(1/32,.8),(3/64,.75),(1/16,.7),(1/16,.85),(1/8,.7),(1/4,.75)]:
    t=a*pi;q=2*(1-F)/3;l=(4*F-1)/3;ok=np.tan(t)<=l*np.sqrt(q)/(1-q)
    print(a,F,'%.4f'%fam(F,t),'%.4f'%(np.cos(2*t)+2*np.sqrt(q)/l*np.sin(2*t)) if ok else '---','%.4f %.4f %.4f'%(mix(F,t),1+2*np.sin(2*t),2/F-1))
print('TABLE 1')
def dil(F,n):
    t=1/n;q=2*(1-F)/3;l=(4*F-1)/3;k=2*np.sqrt(q)/l
    assert np.tan(t)<=l*np.sqrt(q)/(1-q)
    g=np.cos(2*t)+k*np.sin(2*t);x=np.sin(2*t)/(l*2*np.sqrt(q)/(1+q));return g**(2*n),n*x/g
bf=lambda F,n:(np.cos(2/n)**2+(np.sin(2/n)/(2*F-1))**2)**n
for F in (.8,.9,.95):
    for n in (10,50):
        t=1/n;d=dil(F,n)
        print(F,n,'cut %.1f joint %.1f mix %.4g repair %.3g dil %.4f pairs %.4f bf %.4f'%((1+2*np.sin(2*t))**(2*n),(2*(1+np.sin(2*t))**n-1)**2,mix(F,t)**(2*n),(2/F-1)**(2*n),*d,bf(F,n)))
    q=2*(1-F)/3;l=(4*F-1)/3;k=2*np.sqrt(q)/l
    print(F,'inf cut %.1f joint %.1f dil %.4f pairs %.4f'%(np.exp(8),(2*np.exp(2)-1)**2,np.exp(4*k),(1+q)/(l*np.sqrt(q))))

# ---- PPT semidefinite program ----
# basis index bits (a,b,e1,e2,A,B); random local phases => J conserves (A-a, B-b)
bits=np.array([[(i>>(5-k))&1 for k in range(6)] for i in range(64)])
wt=np.array([32,16,8,4,2,1])
blocks={}
for i,b in enumerate(bits): blocks.setdefault((b[4]-b[0],b[5]-b[1]),[]).append(i)
print('block sizes',sorted(len(v) for v in blocks.values()))
bells=np.array([[1,0,0,1],[1,0,0,-1],[0,1,1,0],[0,1,-1,0]])/2**.5
def solve(t,w):
    R=sum(x*np.outer(v,v) for x,v in zip(w,bells))
    z=np.exp(-1j*t*np.array([1,-1,-1,1])); V=np.diag(z).T.reshape(16); C=np.outer(V,V.conj())  # sum |i>U|i>
    cons=[];g=cp.Variable();trs=0;links=0
    for key,B in blocks.items():
        n=len(B);pos={i:k for k,i in enumerate(B)}
        pt=np.zeros(n*n,int);tr=sp.lil_matrix((256,n*n));L=sp.lil_matrix((256,n*n))
        for r in range(n):
            for c in range(n):
                br,bc=bits[B[r]].copy(),bits[B[c]].copy()
                x,y=br.copy(),bc.copy()
                for k in(1,3,5): x[k],y[k]=bc[k],br[k]
                pt[r*n+c]=pos[int(x@wt)]*n+pos[int(y@wt)]
                if br[4]==bc[4] and br[5]==bc[5]:
                    tr[int(br[:4]@[8,4,2,1])*16+int(bc[:4]@[8,4,2,1]),r*n+c]=1
                e=R[br[2]*2+br[3],bc[2]*2+bc[3]]
                if e: 
                    o=lambda u:int(u[0]*8+u[1]*4+u[4]*2+u[5]); L[o(br)*16+o(bc),r*n+c]=e
        P=sp.csr_matrix((np.ones(n*n),(np.arange(n*n),pt)),shape=(n*n,n*n))
        J=[cp.Variable((n,n),hermitian=True) for _ in(0,1)]
        v=[cp.vec(j,order='C') for j in J]
        for j,u in zip(J,v): cons+=[j>>0]; S=cp.Variable((n,n),hermitian=True); cons+=[S>>0,cp.vec(S,order='C')==P@u]
        trs=trs+tr.tocsr()@(v[0]+v[1]);links=links+L.tocsr()@(v[0]-v[1])
    m=np.abs(C.reshape(-1))>0
    # drop identically zero rows and duplicates by hermiticity
    iu=[i*16+j for i in range(16) for j in range(i,16)]
    ch=lambda i:(bits[0]*0,)
    def q(i): a,b,A,B_=[(i>>s)&1 for s in(3,2,1,0)]; return (A-a,B_-b)
    il=[i*16+j for i in range(16) for j in range(i,16) if q(i)==q(j)]
    offd=[k for k in il if k//16!=k%16];dia=[k for k in il if k//16==k%16]
    c=C.reshape(-1)
    cons+=[cp.real(links)[il]==c.real[il],cp.imag(links)[offd]==c.imag[offd]]
    e16=np.eye(16).reshape(-1)
    # trace constraint: rows can be nonzero for any pair with equal a,b (charge fixed & same output)
    it=[i*16+j for i in range(16) for j in range(i,16) if i>>2==j>>2]; io=[k for k in it if k//16!=k%16]
    cons+=[cp.real(trs)[it]==g*e16[it],cp.imag(trs)[io]==0]
    pb=cp.Problem(cp.Minimize(g),cons);t0=time.time();pb.solve(solver=cp.CLARABEL)
    info=pb.solver_stats.extra_stats
    return pb.status,float(g.value),getattr(info,'obj_val_dual',None),round(time.time()-t0,1)
wer=lambda F:[F]+[(1-F)/3]*3
bf=lambda F,t:np.sqrt(np.cos(2*t)**2+(np.sin(2*t)/(2*F-1))**2)
print('PPT bound')
for nm,a,F in [('werner',1/32,.8),('werner',3/64,.75),('werner',1/16,.7),('werner',1/16,.85),('werner',1/8,.7),('werner',1/4,.75),('bit flip',1/32,.9)]:
    w=wer(F) if nm=='werner' else [F,0,1-F,0]
    st,g,_,_=solve(a*pi,w)
    print(nm,'theta/pi=%.5f F=%.2f gamma_PPT=%.6f'%(a,F,g),st,'closed form %.6f'%np.sqrt(np.cos(2*a*pi)**2+(np.sin(2*a*pi)/(2*F-1))**2) if nm!='werner' else '')
