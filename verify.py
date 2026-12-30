"""Offline statistical reproduction. Python 3.12 with NumPy 2.3.5. No network or file writes."""
from pathlib import Path
import csv,hashlib,os
from functools import lru_cache
for k in ['MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import numpy as np
from estimator import fit, importance, probability

BASE=Path(__file__).resolve().parent/'results'
J='near_signed_top5_jaccard'
Q='broad_signed_top5_jaccard'
E='matched_effect_mae_half_near_half_ordinary'
def rows(filename):
    with (BASE/filename).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def close(obs,want):
    np.testing.assert_allclose(obs,np.asarray(want,dtype=float),rtol=0,atol=1e-10)
@lru_cache(None)
def weights(labels):
    n=len(labels);assert n in [59,60]
    rng=np.random.default_rng([261227,20000] if n==60 else [261227,n,20000])
    mat=np.zeros((20000,n))
    for g in sorted(set(labels)):
        pos=np.flatnonzero(np.array(labels)==g)
        sam=rng.choice(pos,(20000,len(pos)))
        for j in pos:mat[:,j]=(sam==j).sum(1)
    return mat/n
def dist(y,lab):
    ok=np.isfinite(y);x=y[ok]
    lo,hi=np.quantile(weights(tuple(lab[ok]))@x,[.025,.975])
    return [len(x),x.mean(),lo,hi]
def demo():
    # A synthetic 4 by 4 region grid. No training photograph or classifier is used.
    seg=np.arange(16).reshape(4,4).repeat(8,axis=0).repeat(8,axis=1)
    rng=np.random.default_rng(88)
    z=np.array([[(i>>j)&1 for j in range(16)] for i in range(1,65536)],dtype=np.int8)
    near=z[z.sum(1)>=14]; near=near[rng.choice(len(near),63,replace=False)]
    pool=z[(z.sum(1)==8)&(z[:,0]==0)]
    w=pool[rng.choice(len(pool),96,replace=False)]
    wide=np.stack((w,1-w),1).reshape(192,16)
    n,b=[np.vstack((np.ones((1,16),dtype=np.int8),x)) for x in (near,wide)]
    assert len(np.unique(np.vstack((n,b)),axis=0))==256
    def response(x):
        p=-1.5 + x @ np.linspace(-.3,.6,16) + .7*x[:,0]*x[:,1]
        return 1/(1+np.exp(-p))
    fits=[]
    for method in ('L0','L4'):
        pair,diag=fit('synthetic',42,seg,n,response(n),b,response(b),method=method)
        close(probability(pair[0],np.zeros((1,16)),1)[0],response(n)[0])
        assert np.isfinite(importance(pair[0],1.-n[1:],1)).all()
        fits.append(pair)
    for u,v in zip(fits[0][1],fits[1][1]):close(u,v)
    assert not np.array_equal(fits[0][0][0],fits[1][0][0])
    print('PASS  Synthetic inputs, both frozen fits, near anchor and shared broad parameters')
def main():
    assert __debug__
    if not __debug__:raise RuntimeError('Enable assertions.')
    for item in rows("decisions.csv"):
        assert (float(item["low"])>float(item["bound"]))==(item["result"]=="pass")
    data=rows("table1.csv")
    for c in ("Holdout A","Holdout B","Development"):
        folder=c.lower().replace(' ','_')
        stats={(v['method'],v['metric']):float(v['mean']) for v in rows(folder+'/means.csv')}
        for record in [r for r in data if r['cohort']==c]:
            for k in (J,Q,E,"near_change_mae","near_effect_mae","near_score_mae","ordinary_score_mae","ordinary_change_mae","ordinary_effect_mae"):
                close(stats[record["method"],k],float(record[k]))
    print("PASS  81 cross-table values and 144 threshold comparisons")
    cm=np.array([[int(v) for v in list(row.values())[1:]] for row in rows('confusion.csv')])
    assert cm.sum()==2451 and cm.trace()==2341
    print("PASS  Classifier totals")
    for k in ('near_change_mae','near_score_mae','ordinary_change_mae',E,J):
        a,b,c=[np.mean([float(row[k]) for row in data if row['cohort']!='Development' and row['method']==m]) for m in ('standard','L0','L4')]
        print(f"{k:46} {a:.5f}  {b:.5f}  {c:.5f}")
    demo()
    if not (BASE/'outcomes.csv').is_file():
        print('Aggregate checks complete. Photo-level bootstrap requires the local companion data.')
        return
    src=rows('outcomes.csv')
    ids={};data={}
    for r in src:
        name=r['cohort'];i=int(r['unit'])-1
        g=int(r['stratum'])
        lab=ids.setdefault(name,np.zeros(60,int))
        assert lab[i] in (0,g)
        lab[i]=g
        for k,val in r.items():
            if k in ('cohort','unit','stratum','method'):continue
            rec=data.setdefault((name,r['method'],k),np.full(60,np.nan))
            rec[i]=float(val or 'nan')
    assert len(ids)==3
    for lab in ids.values():assert sorted(np.bincount(lab)[1:])==[10]*6
    t=rows('table1.csv')
    for r in t:
        c,m=r['cohort'],r['method']
        for key in src[0].keys():
            if (c,m,key) in data:close(np.nanmean(data[c,m,key]),r[key])
        if m!='standard':
            close(data[c,m,'near_score_mae'],data[c,m,'near_change_mae'])
            for f in ['ordinary_score_mae','ordinary_change_mae','ordinary_effect_mae',Q,Q+'_nonadjacent']:
                close(data[c,m,f],data[c,'L0',f])
    it=rows('intervals.csv')
    for r in it:
        c,m,f=r['cohort'],r['method'],r['outcome']
        a,b=data[c,m,f],data[c,'standard',f]
        close(dist(a-b,ids[c]),[r[k] for k in ('n','delta','lower','upper')])
        close([np.nanmean(a),np.nanmean(b)],[r['mean'],r['standard_mean']])
        tr=next(x for x in t if (x['cohort'],x['method'])==(c,m))
        close([float(r[k]) for k in ('delta','lower','upper')],[tr[f+'_'+k] for k in ('delta','lower','upper')])
    assert len(t)==9 and len(it)==66
    print('PASS  Nine rows, 54 main intervals and 12 nonadjacent stability intervals')
    dec=rows('decisions.csv')
    passed={}
    for r in dec:
        c,m,f=r['cohort'],r['method'],r['metric']
        a,b=data[c,m,f],data[c,r['reference'],f]
        v=dist(a-b if f in (J,Q) else b-a,ids[c])
        close(v,[r[k] for k in ('n','gain','low','high')])
        ok=v[2]>float(r['bound'])
        assert r['result']==('pass' if ok else 'fail')
        passed[c,m]=passed.get((c,m),0)+int(ok)
    assert len(dec)==144 and len(passed)==12
    for c in ('Holdout A','Holdout B'):
        for m in ('L0','L4'):assert passed[c,m]==9
    print('PASS  All 36 and 108 threshold decisions. Each candidate passes 9/12 in each holdout.')
    for r in rows('controls.csv'):
        m,f=r['method'],r['metric']
        c='Holdout B'
        close(dist(data[c,m,f]-data[c,r['reference'],f],ids[c]),[r[k] for k in ('n','delta','lower','upper')])
    for r in rows('tradeoff.csv'):
        c,f=r['cohort'],r['metric']
        close(dist(data[c,'L4',f]-data[c,'L0',f],ids[c]),[r[k] for k in ('n','change','low','high')])
    print('PASS  Trade-off and alternative control comparisons')
    c='Development';arr=[];ab=rows('interactions.csv')
    for r in ab:
        m='L0' if r['method']=='shared' else r['method'];f=r['metric']
        a=data[c,m,f];b=data[c,m+'_add',f]
        g=a-b if f in (J,Q) else b-a
        close(dist(g,ids[c]),[r[k] for k in ('n','gain','low','high')])
        arr.append(g)
    assert len(arr)==12
    for n in (59,60):
        pick=[j for j,r in enumerate(ab) if int(r['n'])==n]
        mat=np.column_stack([arr[j] for j in pick]);ok=np.isfinite(mat).all(1)
        assert ok.sum()==n
        x=mat[ok];lab=ids[c][ok];ix=[np.flatnonzero(lab==s) for s in sorted(set(lab))]
        rng=np.random.default_rng([261228,n,200000,12]);blocks=[]
        for _ in range(100):
            sim=np.column_stack([rng.choice(i,(2000,len(i))) for i in ix])
            blocks.append(x[sim].mean(1))
        alpha=.05/(2*len(ab));q=np.quantile(np.vstack(blocks),[alpha,1-alpha],axis=0)
        for j,k in enumerate(pick):close(q[:,j],[ab[k]['sensitivity_low'],ab[k]['sensitivity_high']])
    print('PASS  Twelve exploratory ablation contrasts and adjusted intervals. No classifier calls.')
if __name__=='__main__':main()
