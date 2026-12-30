"""The fitting entry point only receives training rows and segmentation geometry."""
import numpy as np
from hashlib import sha256
from estimator.fit import edges, choose, multipliers, kernel, features, solve, aggregate, pack, logit
import importlib
F=importlib.import_module("estimator.fit")
def digest(x):return sha256(x).hexdigest()
def eq(a,b,tol=1e-9):np.testing.assert_allclose(a,b,atol=tol,rtol=0,equal_nan=True)
CONTROL=['standard','pooled','no_change']
ONE=['LogPool','Enhanced','FreePool']
DUAL=['G','Separate','L0','Uniform','Shuffled','L4']
ARMS=ONE+DUAL
METHODS=CONTROL+ARMS
OLD=CONTROL+['G','L0','L4']
LOG=ONE+DUAL[1:]
DRAWS=100


def shuffled(key,seed,w,i):
    a=int(digest(f'weights-v1|{key}|{seed}|{i}'.encode())[:16],16)
    return np.random.default_rng(a).permutation(w)

def blend(small,wide,w,scale):
    t,g,m=small
    v=t.copy();v[1:]=(1-w)*t[1:]+w*scale*wide[0][1:]
    return v,g,m

def train(key,seed,labels,zs,ps,zw,pw,zstd,pstd):
    ans,logs=F.train(key,seed,labels,zs,ps,zw,pw)
    out=dict(ans)
    out['G']=probability_guide(key,seed,labels,zs,ps,zw,pw)
    small,wide=ans['L0']
    def single(m,model):out[m]=(model,model)
    h=1.-zs[1:];u=1.-zw
    H=np.vstack((u,h));p=np.r_[pw,ps[1:]]
    q=h.shape[1];a=F.logit(p);T=a[0]-a
    assert len(H)==256 and H[0].sum()==0
    single('standard',F.control(1.-zstd,pstd))
    single('pooled',F.control(H,p))
    single('no_change',(np.r_[ps[0],np.zeros(q)],np.zeros((q,q)),np.zeros(q)))
    single('LogPool',F.control(H,a))

    wn,wb=F.multipliers(key,seed)
    amp=wn@abs(ps[0]-ps[1:])/63
    rel=(100*amp)**2/(1+(100*amp)**2)
    lam=.5+3.5*(1-rel)
    adj=F.edges(labels)
    def surface(rows,y,multipliers,free=False):
        mean=rows[1:].mean(0)
        edges=F.choose(rows[1:],adj)
        x=F.features(rows,mean,edges)
        wt=multipliers*F.kernel(rows)
        reg=np.c_[np.repeat(lam[:,None],q,axis=1),np.full((len(lam),len(edges)),4.)]
        if free:
            reg=np.column_stack((np.zeros(len(lam)),reg))
            beta=F.solve(np.c_[np.ones(len(x)),x],y,wt,reg,0.)[1:,1:]
        else:
            beta=F.solve(x[1:],y[1:],wt[:,1:],reg,0.)[1:]
        b,_=F.aggregate(beta)
        base=a[0]+np.average(x@b-y,weights=wt[0]) if free else a[0]
        return F.pack(base,b,mean,edges),len(edges)

    indep,nedge=surface(1.-zs,a[0]-F.logit(ps),np.column_stack((np.ones(len(wn)),wn)))
    out['Separate']=indep,wide
    both=np.hstack((wb,wn))
    pooled,npooled=surface(H,T,both)
    single('Enhanced',pooled)
    single('FreePool',surface(H,T,both,True)[0])
    scale=logs['L4']['scale']
    n=h.sum(0);w=4/(4+n)
    eq(blend(small,wide,w,scale)[0],ans['L4'][0][0],1e-14)
    W=np.array([shuffled(key,seed,w,i) for i in range(DRAWS)])
    assert np.all(np.sort(W)==np.sort(w))
    for m,v in [('Uniform',np.full_like(w,w.mean())),('Shuffled',W[0])]:
        out[m]=blend(small,wide,v,scale),wide
    assert set(out)==set(METHODS)
    details=dict(scale=scale,mean_weight=w.mean(),sd_weight=w.std(),near_edges=nedge,pooled_edges=npooled,
                 broad_edges=logs['L4']['ordinary_edges'],mean_penalty=lam[1:].mean())
    return out,details,n.astype(int),W

def many_shuffles(ans,hidden,scale,W):
    # All draws change main slopes only. Leave interaction scores and all evaluation data out.
    model,broad=ans['L0']
    b,g,mu=model
    coef=(1-W)*b[1:]+W*scale*broad[0][1:]
    def scores(x):
        return b[0]-coef@x.T-.5*((x@g)*(x-2*mu)).sum(1)
    # Compute all region effects on training backgrounds for each shuffle.
    val=scores(hidden)[:,:,None]
    slopes=coef[:,None,:]+(hidden-mu)@g
    imp=(F.inverse(val+hidden*slopes,1)-F.inverse(val-(1-hidden)*slopes,1)).mean(1)
    return scores,imp


def probability_guide(key,seed,labels,zs,ps,zw,pw):
    assert zs.shape[0]==64 and zw.shape[0]==193 and ps[0]==pw[0] and zs[0].all() and zw[0].all()
    assert len(set(map(bytes,np.vstack((zs,zw)))))==256
    h=1.-zs[1:];u=1.-zw
    mu=h.mean(0);nu=u[1:].mean(0)
    assert (nu==.5).all()
    q=len(mu)
    contacts=edges(labels)
    ne=choose(h,contacts);we=choose(u[1:],contacts)
    wn,wb=multipliers(key,seed)
    sw=wn*kernel(h);bw=wb*kernel(u)
    # Retain G's adaptive amplitude in probability points under either link.
    amp=wn@abs(ps[0]-ps[1:])/63
    reliability=(100*amp)**2/(1+(100*amp)**2)
    penalty=.5+3.5*(1-reliability)
    xn=features(h,mu,ne);xw=features(u,nu,we)
    out={};logs={}
    for link in (0,):
        a=logit(ps) if link else ps
        b=logit(pw) if link else pw
        drop=a[0]-a[1:]
        broad=solve(np.c_[np.ones(len(u)),xw],b[0]-b,bw,np.r_[0.,np.ones(q),np.full(len(we),16.)],0.)
        main,_=aggregate(broad[1:,1:])
        wide=pack(np.average(b+xw@main,weights=bw[0]),main,nu,we)
        expected=h@broad[:,1:q+1].T
        scale=np.minimum(1,(wn@abs(drop)/63)/np.maximum(1e-14,(abs(expected)*wn.T).sum(0)/63))
        center=scale[:,None]*broad[:,1:q+1]*reliability[:,None]
        penalties=np.c_[np.repeat(penalty[:,None],q,axis=1),np.full((len(penalty),len(ne)),4.)]
        fit=solve(xn,drop,sw,penalties,np.c_[center,np.zeros((len(center),len(ne)))])
        beta,_=aggregate(fit[1:])
        bsmall=beta[:q];bwide=main[:q]
        n=h.sum(0)
        strength=min(1.,np.mean(abs(h@bsmall))/max(1e-14,np.mean(abs(h@bwide))))
        return pack(a[0],beta,mu,ne),wide
