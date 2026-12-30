"""Unchanged numerical utilities from the previous Light ablation, copied for offline use."""
from .common import *

def edges(labels):
    n=int(labels.max())+1
    a=np.r_[labels[1:].ravel(),labels[:,1:].ravel()].astype(int)
    b=np.r_[labels[:-1].ravel(),labels[:,:-1].ravel()].astype(int)
    m=np.bincount(a*n+b,minlength=n*n).reshape(n,n)
    m=m+m.T
    np.fill_diagonal(m,0)
    return m

def choose(h,contacts):
    # Each region nominates its longest eligible boundary. Count each edge just once.
    both=h.T@h
    n=h.sum(0)
    ok=(both>0)&(both<n[:,None])&(both<n[None,:])&((len(h)-n[:,None]-n[None,:]+both)>0)
    weight=contacts*ok
    pairs={tuple(sorted((i,int(row.argmax())))) for i,row in enumerate(weight) if row.max()>0}
    return np.asarray(sorted(pairs),dtype=int).reshape(-1,2)

def features(h,mu,links):
    if not len(links):return h
    a,b=links.T
    terms=h[:,a]*h[:,b]-h[:,a]*mu[b]-h[:,b]*mu[a]
    return np.column_stack((h,terms))

def multipliers(key,seed):
    code=int(digest(f'261227|light|{key}|{seed}'.encode())[:16],16)
    rng=np.random.default_rng(code)
    def sample(n):
        x=rng.exponential(1.,(REPS,n))
        return np.vstack((np.ones((1,n)),x/x.mean(1,keepdims=True)))
    small=sample(63)
    wide=np.repeat(sample(96),2,1)
    return small,np.column_stack((np.ones(REPS+1),wide))

def kernel(h):
    return np.exp(-8*(1-np.sqrt(1-h.mean(axis=1)))**2)

def solve(x,y,w,penalty,center):
    # Batch 0 is the ordinary fit. Batches 1..30 are independent bootstrap reweightings.
    xtw=x.T[None,:,:]*w[:,None,:]
    a=xtw@x
    ids=np.arange(x.shape[1])
    a[:,ids,ids]+=penalty
    b=xtw@y+penalty*center
    return np.linalg.solve(a,b[:,:,None])[:,:,0]

def aggregate(v):
    m=v.mean(0);sd=v.std(0,ddof=1)
    shrink=1-.5*sd**2/(sd**2+m**2+1e-24)
    return m*shrink,shrink

def pack(intercept,coeff,mu,links):
    # f(h)=intercept - b.h - sum_ij g_ij (h_i h_j - mu_i h_j - mu_j h_i).
    # Hence b_j is the mean effect of showing j on that fit's perturbation backgrounds.
    q=len(mu);mat=np.zeros((q,q))
    if len(links):
        a,b=links.T;mat[a,b]=mat[b,a]=coeff[q:]
    return np.r_[intercept,coeff[:q]],mat,mu

def predict(model,h):
    row,g,mu=model
    return row[0]-h@row[1:]-.5*((h@g)*(h-2*mu)).sum(1)

def control(h,p):
    w=kernel(h)
    q=h.shape[1]
    x=np.column_stack((np.ones(len(h)),h))
    b=np.linalg.solve((x.T*w)@x+np.diag(np.r_[0.,np.ones(q)]),(x.T*w)@p)
    return np.r_[b[0],-b[1:]],np.zeros((q,q)),np.zeros(q)

def top(b,signed=True):
    order=np.argsort(-abs(b),kind='stable')
    return {(int(j),int(np.sign(b[j])) if signed else 1) for j in order[:5] if abs(b[j])>1e-12}

def stability(b,signed=True):
    sets=[top(x,signed) for x in b]
    values=[len(u&v)/len(u|v) for u,v in combinations(sets,2) if u|v]
    return np.mean(values) if len(values)==10 else np.nan

@lru_cache(None)
def critical(n):
    t=np.linspace(0,np.pi/2,200001)
    d=np.cos(t)**(n-2)
    a=np.r_[0.,np.cumsum(d[1:]+d[:-1])]
    return np.sqrt(n-1)*np.tan(np.interp(1-.05/120,a/a[-1],t))

def sign_check(meta,b,effects,exposed):
    means=b.mean(0)
    votes=int(((np.sign(b)==np.sign(means)).all(1)&exposed).sum())
    apparent=bool(means.min()<-1 and means.max()>1 and votes>=4)
    z=dict(**meta,opposite_means=bool(means.min()<0<means.max()),apparent=apparent,
           exposed=int(exposed.sum()),votes=votes)
    signs=[]
    for i,c in enumerate(COND):
        x=effects[i];n=len(x);v=np.mean(x) if n else np.nan
        half=critical(n)*np.std(x,ddof=1)/np.sqrt(n) if n>=8 else np.nan
        z.update({c+'_beta_pp':means[i],c+'_pairs':n,c+'_mean_effect_pp':v,c+'_low':v-half,c+'_high':v+half})
        signs.append(1 if v-half>1 else -1 if v+half< -1 else 0)
    ok=min(map(len,effects))>=8
    measured=bool(np.prod(signs)==-1)
    z.update(evaluable=ok,measured=measured,supported=bool(measured and apparent and np.array_equal(np.sign(means),signs)),
             decision='insufficient' if not ok else 'inconclusive' if 0 in signs else 'measured reversal' if measured else 'same sign')
    return z

@lru_cache(None)
def weights(labels):
    n=len(labels)
    rng=np.random.default_rng([261227,20000] if n==60 else [261227,n,20000])
    out=np.zeros((20000,n))
    for c in sorted(set(labels)):
        pos=np.flatnonzero(np.array(labels)==c)
        ix=rng.choice(pos,size=(20000,len(pos)))
        for j in pos:out[:,j]=(ix==j).sum(1)
    assert np.all(out.sum(1)==n)
    return out/n

def dist(vec,labels):
    ok=np.isfinite(vec)
    a=vec[ok]
    if not len(a):return 0,np.nan,np.nan,np.nan
    lo,hi=np.quantile(weights(tuple(labels[ok]))@a,[.025,.975])
    return len(a),a.mean(),lo,hi

def contrast(v,labels):
    n,x,lo,hi=dist(v,labels)
    return dict(n=n,gain=x,low=lo,high=hi,wins=sum(v>1e-10),ties=sum(abs(v)<=1e-10),losses=sum(v< -1e-10))

