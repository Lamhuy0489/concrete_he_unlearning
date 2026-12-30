"""Che he phuong trinh ngay tren ban ma. Ben giu khoa chi thay [R(A+lam I) | R b] voi R ngau nhien do MAY CHU chon moi moi lan -> chi giai ra mo hinh w.
Phong gui: ma tran A (q hang, tung hang [A_i | b_i]) + hang cuoi [zbar | tbar]. Xoa phong = tru ban ma, nhu cu."""
import numpy as np,tenseal.sealapi as seal
class HE:
    def __init__(s,q):
        s.q=q;s.bs=1<<int(np.ceil(np.log2(q+1)));s.nb=4096//s.bs;s.nc=-(-(q+1)//s.nb);s.sc=2.**40
        P=seal.EncryptionParameters(seal.SCHEME_TYPE.CKKS);P.set_poly_modulus_degree(8192);P.set_coeff_modulus(seal.CoeffModulus.Create(8192,[60,40,40,60]))
        s.ctx=seal.SEALContext(P,True,seal.SEC_LEVEL_TYPE.TC128);assert s.ctx.parameters_set();kg=seal.KeyGenerator(s.ctx);pk=seal.PublicKey();kg.create_public_key(pk);s.gk=seal.GaloisKeys()
        s.rots=[r for r in range(s.nb) if any(s.need(c,o,r) for c in range(s.nc) for o in range(s.nc))];kg.create_galois_keys([pow(3,s.bs,16384)],s.gk)   # chi 1 khoa quay
        s.enc_=seal.Encryptor(s.ctx,pk);s.dec_=seal.Decryptor(s.ctx,kg.secret_key());s.ev=seal.Evaluator(s.ctx);s.cd=seal.CKKSEncoder(s.ctx)
    def need(s,c,o,r): a=np.arange(s.nb);i=o*s.nb+a;l=c*s.nb+(a+r)%s.nb;return bool(((i<s.q)&(l<s.q)).any())
    def pt(s,v,sc=None,at=None):
        p=seal.Plaintext();v=np.asarray(v,float).tolist()
        s.cd.encode(v,sc or s.sc,p) if at is None else s.cd.encode(v,at,sc or s.sc,p);return p
    def enc(s,A,b,zb,tb):
        M=np.zeros((s.nc*s.nb,s.bs));M[:s.q,:s.q]=A;M[:s.q,s.q]=b;M[s.q,:s.q]=zb;M[s.q,s.q]=tb;o=[]
        for c in range(s.nc): x=seal.Ciphertext();s.enc_.encrypt(s.pt(M[c*s.nb:(c+1)*s.nb].ravel()),x);o.append(x)
        return o
    def dec(s,c): p=seal.Plaintext();s.dec_.decrypt(c,p);return np.array(s.cd.decode_double(p))
    def lin(s,X,Y,sub=False):
        o=[]
        for x,y in zip(X,Y): z=seal.Ciphertext();(s.ev.sub if sub else s.ev.add)(x,y,z);o.append(z)
        return o
    def newR(s,rng):       # MAY CHU: boc lai neu gan suy bien. KHONG dung ma tran truc giao (Y^T Y se lo dung A)
        while True:
            R=rng.normal(size=(s.q,s.q))
            if np.linalg.svd(R,compute_uv=False)[-1]*np.sqrt(s.q)>.3: return R
    def mask(s,T,R,lam,eta=0.):   # MAY CHU; eta = nhieu cong vao b
        out=[None]*s.nc;ar=np.arange(s.nb)
        for c in range(s.nc):
            x=seal.Ciphertext();s.ev.add_plain(T[c],s.pt(np.zeros(4096)),x);k=0
            for r in s.rots:
                while k<r: s.ev.rotate_vector_inplace(x,s.bs,s.gk);k+=1
                for o in range(s.nc):
                    if not s.need(c,o,r): continue
                    i=o*s.nb+ar;l=c*s.nb+(ar+r)%s.nb;g=(i<s.q)&(l<s.q);v=np.zeros(s.nb);v[g]=R[i[g],l[g]]
                    y=seal.Ciphertext();s.ev.multiply_plain(x,s.pt(np.repeat(v,s.bs)),y)
                    if out[o] is None: out[o]=y
                    else: s.ev.add_inplace(out[o],y)
        L=np.zeros((s.nc*s.nb,s.bs));L[:s.q,:s.q]=lam*R;L[:s.q,s.q]=R@(np.zeros(s.q)+eta)
        for o in range(s.nc):
            if out[o] is not None: s.ev.add_plain_inplace(out[o],s.pt(L[o*s.nb:(o+1)*s.nb].ravel(),s.sc**2))
        return [x for x in out if x is not None]
    def open_w(s,Y):       # BEN GIU KHOA
        M=np.concatenate([s.dec(y) for y in Y]).reshape(-1,s.bs)[:s.q];return np.linalg.solve(M[:,:s.q],M[:,s.q]),M[:,:s.q+1]
    def icpt(s,T,w,K,rng,e0=0.): # MAY CHU nhan w (mo hinh cong khai), che tung o bang nhieu tong = 0; ben giu khoa chi doc duoc tong
        c,a=divmod(s.q,s.nb);v=np.zeros((s.nb,s.bs));v[a,:s.q]=-w/K;v[a,s.q]=1/K;m=rng.normal(0,1e3,(s.nb,s.bs));m-=m.mean();m[0,0]+=e0/K
        y=seal.Ciphertext();s.ev.multiply_plain(T[c],s.pt(v.ravel()),y);s.ev.add_plain_inplace(y,s.pt(m.ravel(),s.sc**2));return s.dec(y).sum()
def labstat(Zk,tk): zb=Zk[:,1:].mean(0);C=Zk[:,1:]-zb;return C.T@C,C.T@(tk-tk.mean()),zb,tk.mean()
def solve_plain(Q,lam): A,b,zb,tb=(sum(x) for x in zip(*Q));w=np.linalg.solve(A+lam*np.eye(len(b)),b);return np.r_[(tb-zb@w)/len(Q),w]
if __name__=='__main__':
    import sys,time,secrets
    from core import *
    T=time.perf_counter
    for n in sys.argv[1:]:
        d,e=load(n);Z,_=basis(e.values,list(e.columns));t=np.log(d.fc_MPa.values);src=d.src.astype('category').cat.codes.values.astype(int);K=src.max()+1;Q=[labstat(Z[src==k],t[src==k]) for k in range(K)];h=HE(Z.shape[1]-1);rng=np.random.default_rng(secrets.randbits(128))
        a=T();E=[h.enc(*q) for q in Q];b=T();tot=E[0]
        for x in E[1:]: tot=h.lin(tot,x)
        bad=list(range(0,K,4));tot2=tot
        for k in bad: tot2=h.lin(tot2,E[k],True)
        for lab,Tt,QQ in(('gop',tot,Q),('sau xoa',tot2,[Q[k] for k in range(K) if k not in bad])):
            c=T();Y=h.mask(Tt,h.newR(rng),1.);f=T();w,_=h.open_w(Y);w0=h.icpt(Tt,w,len(QQ),rng);g=T();W=np.r_[w0,w];Wp=solve_plain(QQ,1.);print(n,lab,'ct/phong',h.nc,'ma hoa %.0f ms/phong | che %.2f s | giai %.0f ms | chenh max %.1e MPa'%((b-a)/K*1e3,f-c,(g-f)*1e3,np.abs(np.exp(np.clip(Z@W,0,5.2))-np.exp(np.clip(Z@Wp,0,5.2))).max()),flush=True)
