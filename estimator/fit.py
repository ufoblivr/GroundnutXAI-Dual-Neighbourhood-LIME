"""One repeat at a time. No validation IDs, chosen region or scores reach train()."""
from .shared import *

def logit(p):
    assert np.all((p>0)&(p<1))
    return np.log(p)-np.log1p(-p)

def inverse(x,link):
    return np.exp(-np.logaddexp(0.,-x)) if link else x

def probability(model,h,link):
    return inverse(predict(model,h),link)

def importance(model,H,link):
    # Compare showing versus hiding every region on the same perturbation
    # backgrounds used for fitting. This does not evaluate the classifier.
    b,g,mu=model
    slope=b[1:]+(H-mu)@g
    score=predict(model,H)[:,None]
    show=inverse(score+H*slope,link)
    hide=inverse(score-(1-H)*slope,link)
    delta=(show-hide).mean(0)
    if not link:
        np.testing.assert_allclose(b[1:],delta,atol=1e-13,rtol=0)
        return b[1:]
    return delta

def train(key,seed,labels,zs,ps,zw,pw):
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
    for link in (0,1):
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
        for name,(islog,k) in TARGET.items():
            if islog!=link:continue
            weight=k/(n+k) if k else np.zeros(q)
            vec=beta.copy()
            vec[:q]=(1-weight)*bsmall+weight*strength*bwide
            small=pack(a[0],vec,mu,ne)
            out[name]=(small,wide)
            logs[name]=dict(link=link,borrowing=k,mean_weight=weight.mean(),scale=strength,
                         exposure_median=np.median(n),never_hidden=int((n==0).sum()),near_edges=len(ne),
                         ordinary_edges=len(we),intact_pct=ps[0]*100,near_above_97=(ps[1:]>.97).mean())
    return out,logs
