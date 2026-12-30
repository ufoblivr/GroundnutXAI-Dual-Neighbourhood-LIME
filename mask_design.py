"""Response-blind five-repeat mask design from the final holdout protocol."""
from functools import lru_cache
from itertools import combinations
import hashlib
import numpy as np

SEED=261227
SEEDS=tuple(range(42,47))


def near_pool(areas, blocked):
    """Enumerate all whole-region masks hiding 1â€“10% of pixels, with integer bounds."""
    total = int(areas.sum())
    indices = sorted(range(len(areas)), key=lambda j: (areas[j], j))
    row = np.ones(len(areas), np.uint8)
    bands = [[] for _ in range(4)]

    def visit(start, hidden):
        for pos in range(start, len(indices)):
            j = indices[pos]
            pixels = hidden + int(areas[j])
            if 10 * pixels > total:
                break
            row[j] = 0
            if 100 * pixels >= total:
                key = row.tobytes()
                if key not in blocked:
                    band = min(3, (400*pixels - 4*total) // (9*total))
                    bands[band].append(key)
            visit(pos + 1, pixels)
            row[j] = 1

    visit(0, 0)
    return bands

def draw_near(pool, rng, count):
    # Sample without replacement in four equal-width hidden-area bands.
    # Exhausted bands yield their remaining slots to the other bands.
    bands = [[band[j] for j in rng.permutation(len(band))[:count]] for band in pool]
    picked = [b[i] for i in range(count) for b in bands if i < len(b)][:count]
    return np.stack([np.frombuffer(key, np.uint8) for key in picked]) if picked else None

def priority(stage,identifier,candidate):
    return hashlib.sha256(f'{SEED}|{stage}|{identifier}|{candidate}'.encode('utf8')).hexdigest()

def order(values,stage,parent):
    return sorted(values,key=lambda x:(priority(stage,parent,x),x))

def stream(key,purpose,repeat=0):
    return np.random.default_rng(int(priority('mask-'+purpose,key,repeat),16))

def check_design(v):
    z=v['z']
    assert z.dtype==np.uint8 and np.all(z<=1) and z[0].all()
    assert len({x.tobytes() for x in z})==len(z)<=1975
    area=np.bincount(v['labels'].ravel())
    assert len(area)==z.shape[1] and area.min()>0
    j=int(v['j'])
    train=set()
    for o,n in zip(v['standard'],v['near']):
        assert o[0]==n[0]==0 and len(n)==len(set(n))==64 and len(set(o))==len(o)==256
        assert len(set(o)|set(n))==319 and len(set(o[:193])|set(n))==256
        train|=set(o)|set(n)
    held=set(v['test_near'])|set(v['test_broad'])
    assert len(held)==128 and not train&held
    check=np.r_[v['near'][:,1:].reshape(-1),v['test_near'],v['pair_near'].reshape(-1)]
    pix=(1-z[check])@area
    assert (100*pix>=area.sum()).all() and (10*pix<=area.sum()).all()
    bg=np.delete(z,j,axis=1)
    used={bg[i].tobytes() for i in train|held}
    pairs=np.concatenate((v['pair_near'],v['pair_broad']))
    assert len(set(pairs.ravel()))==2*len(pairs)
    assert not (train|held)&set(pairs.ravel())
    assert train|held|set(pairs.ravel())==set(range(len(z)))
    for on,off in pairs:
        assert z[on,j]==1 and z[off,j]==0 and np.array_equal(bg[on],bg[off])
        key=bg[on].tobytes()
        assert key not in used
        used.add(key)

def original(labels,key,j):
    area=np.bincount(labels.ravel())
    d=len(area)
    cols={}
    def add(a):
        if a not in cols:cols[a]=len(cols)
        return cols[a]
    def change(a,bit):
        return a[:j]+bytes([bit])+a[j+1:]
    def mat(vals):
        return np.asarray(vals,dtype=np.int32)
    add(bytes([1])*d)
    pool=near_pool(area,set())
    flat=set(v for part in pool for v in part)
    if len(flat)<127:raise ValueError(f'{key} has {len(flat)} eligible near masks. Need 127.')
    possible=sorted(a for a in flat if a[j] and change(a,0) in flat)
    npairs=min(64,len(possible),(len(flat)-127)//2)
    chosen=[possible[i] for i in stream(key,'paired-small').permutation(len(possible))[:npairs]]
    reserve={a for x in chosen for a in (x,change(x,0))}
    def take(banned,random,count):
        if count==0:return []
        bands=[[a for a in band if a not in banned] for band in pool]
        samp=draw_near(bands,random,count)
        assert samp is not None and len(samp)==count
        return [x.tobytes() for x in samp]
    testn=take(reserve,stream(key,'test-small'),64)
    banned=reserve|set(testn)
    seen=set()
    near=[]
    for seed in SEEDS:
        rng=stream(key,'train-small',seed)
        fresh=take(banned|seen,rng,min(63,len(flat)-len(banned)-len(seen)))
        if len(fresh)<63:
            fresh+=take(banned|set(fresh),rng,63-len(fresh))
        assert len(set(fresh))==63
        seen.update(fresh)
        near.append([0]+[add(x) for x in fresh])
    held_near=mat([add(x) for x in testn])
    n_idx=mat([[add(x),add(change(x,0))] for x in chosen]).reshape(-1,2)
    if 2**d-len(cols)<64+5*255:
        raise ValueError(f'{key} has too few distinct ordinary masks')
    def ordinary(rng,count):
        ids=[]
        for _ in range(100000):
            a=rng.integers(0,2,d,dtype=np.uint8).tobytes()
            if a in cols:continue
            ids.append(add(a))
            if len(ids)==count:return mat(ids)
        raise RuntimeError('Ordinary mask limit')
    held_broad=ordinary(stream(key,'test-ordinary'),64)
    standard=[np.r_[np.int32(0),ordinary(stream(key,'train-ordinary',s),255)] for s in SEEDS]
    rng=stream(key,'paired-ordinary')
    ob=[]
    for _ in range(100000):
        a=change(rng.integers(0,2,d,dtype=np.uint8).tobytes(),1)
        b=change(a,0)
        if a in cols or b in cols:continue
        ob.append([add(a),add(b)])
        if len(ob)==64:break
    z=np.frombuffer(b''.join(cols.keys()),np.uint8).reshape(-1,d)
    arr=dict(labels=labels,z=z,j=np.int32(j),test_near=held_near,test_broad=held_broad,
             near=mat(near),standard=mat(standard),pair_near=n_idx,pair_broad=mat(ob).reshape(-1,2))
    check_design(arr)
    info=dict(near_mask_pool=len(flat),possible_near_pairs=len(possible),near_pairs=len(n_idx),
              ordinary_pairs=len(ob),distinct_near_training=len(seen),distinct_fit=1+len(seen)+1275,
              calls=len(z),target_area_pct=100*int(area[j])/int(area.sum()),regions=d)
    return arr,info

def digest(b):return hashlib.sha256(b).hexdigest()

def stable_rng(key,purpose):
    return np.random.default_rng(int(digest(('261227|ablation|'+key+'|'+purpose).encode())[:16],16))

def bins(hidden,area):
    pixels=hidden@area
    assert (100*pixels>=area.sum()).all() and (10*pixels<=area.sum()).all()
    return np.minimum(3,(400*pixels-4*area.sum())//(9*area.sum()))

def balance(mats,area,original,key):
    order0=bins(original,area)
    rng=np.random.default_rng(int(key[:16],16)^261227)
    schedule=np.stack([rng.permutation(x) for x in order0])
    available=[np.ones(len(x),bool) for x in mats]
    taken=[np.zeros((5,len(x)),bool) for x in mats]
    new=np.zeros_like(original)
    count=np.zeros((5,len(area)),int)
    for p in range(63):
        for s in rng.permutation(5):
            b=schedule[s,p]
            ok=available[b] & ~taken[b][s]
            if not ok.any():ok=~taken[b][s]
            idx=np.flatnonzero(ok)
            mat=mats[b][idx]
            gain=(mat*(1./(1+count[s])**2)).sum(1)/np.sqrt(mat.sum(1))
            pick=rng.choice(idx[gain>=gain.max()*.90])
            taken[b][s,pick]=True
            available[b][pick]=False
            new[s,p]=mats[b][pick]
            count[s]+=new[s,p]
    return new

def joint(start,pools,area,key):
    # Swaps across the four bands preserve the row's original area band.
    rng=stable_rng(key,'swap')
    h=start.copy()
    exposure=h.sum(1).astype(int)
    slot_bins=bins(h,area)
    used={bytes(x) for x in np.vstack(h)}
    # A repeated mask remains in the exclusion set even if replaced in one seed.
    # Prefer removing a region which has more than the desired three exposures.
    for level in (1,2,3):
        for s,k in rng.permutation(np.argwhere(exposure<level)):
            if exposure[s,k]>=level:continue
            options=[]
            for band,mat in enumerate(pools):
                rows=np.where(slot_bins[s]==band)[0]
                if not len(rows): continue
                candidates=np.flatnonzero(mat[:,k])
                if not len(candidates):continue
                candidates=rng.permutation(candidates)
                for p in rng.permutation(rows):
                    if h[s,p,k]:continue
                    old=h[s,p]
                    must=np.flatnonzero(old&(exposure[s]<=3))
                    ix=candidates
                    if len(must):ix=ix[mat[ix][:,must].all(1)]
                    if not len(ix):continue
                    idx=next((t for t in ix if bytes(mat[t]) not in used),None)
                    if idx is None:continue
                    change=mat[idx].astype(int)-old
                    priority=float(np.sum(change/(1+exposure[s])**2))
                    options.append((priority,p,mat[idx],change))
            if options:
                _,p,x,change=max(options,key=lambda u:u[0])
                h[s,p]=x
                used.add(bytes(x))
                exposure[s]+=change
    assert (np.minimum(start.sum(1),3)<=np.minimum(exposure,3)).all()
    return h

@lru_cache(None)
def groups(size):
    return np.array(list(combinations(range(63),size)),np.int32)

def shapes(d):
    ids=d['joint'][:,1:]
    pool=np.unique(ids)
    h=(1-d['z'][pool]).astype(int)
    area=np.bincount(d['labels'].ravel())
    band=bins(h,area)
    # The additive key is for lookup only. Check exact constraints for each exchange.
    props=np.column_stack([h,np.eye(4,dtype=int)[band],np.eye(len(area)+1,dtype=int)[h.sum(1)]])
    a,b=np.triu_indices(len(area),1)
    pairs=(h[:,a]*h[:,b]).astype(np.int16)
    return pool,np.searchsorted(pool,ids),props,pairs

def audit(d,other):
    pool,tr,props,pairs=shapes(d)
    alt=np.searchsorted(pool,other[:,1:])
    assert np.array_equal(np.sort(other.ravel()),np.sort(d['joint'].ravel()))
    assert np.array_equal(pool[alt],other[:,1:]) and (other[:,0]==0).all()
    assert np.array_equal(props[tr].sum(1),props[alt].sum(1))
    seen=set(other.ravel())|set(d['complement'].ravel())
    test=set(d['test_near'])|set(d['test_broad'])
    assert len(test)==128 and seen.isdisjoint(test)
    bg=np.delete(d['z'],int(d['j']),1)
    used={bytes(bg[i]) for i in test|seen}
    for a,b in np.vstack([d['pair_near'],d['pair_broad']]):
        assert np.array_equal(bg[a],bg[b]) and bytes(bg[a]) not in used
        used.add(bytes(bg[a]))
    rows=[]
    for s in range(5):
        assert len(set(other[s]))==64 and len(set(other[s])|set(d['complement'][s]))==256
        counts=[pairs[i].sum(0) for i in [tr[s],alt[s]]]
        a,b=counts
        assert a.sum()==b.sum() and (a>0).sum()<=(b>0).sum()
        metrics={'seed':42+s,'exchanged':len(set(other[s])-set(d['joint'][s])),'occurrences':a.sum()}
        for name,x in zip(['joint','combo'],counts):
            metrics[name+'_distinct']=(x>0).sum()
            metrics[name+'_repeat']=np.maximum(x-1,0).sum()
            metrics[name+'_max']=x.max()
        rows.append(metrics)
    return rows

def exchange(d,key):
    pool,curr,props,pairs=shapes(d)
    rng=np.random.default_rng(int(digest(('261227|combinations|'+key).encode())[:16],16))
    sig=props @ rng.integers(1,2**51,size=props.shape[1],dtype=np.int64)
    totals=pairs[curr].sum(1)
    present=np.zeros((5,len(pool)),bool)
    present[np.arange(5)[:,None],curr]=True
    accepted=[]
    for n in (2,3):
        g=groups(n)
        for sweep in range(3):
            tag=sig[curr[:,g]].sum(2).ravel()
            order=np.argsort(tag,kind='stable')
            pos=np.flatnonzero(np.diff(tag[order])==0)
            # An exchange consumes these positions for this sweep. Rebuild in the next one.
            taken=np.zeros((5,63),bool)
            moved=0
            for ptr in rng.permutation(pos):
                a,i=divmod(order[ptr],len(g))
                b,j=divmod(order[ptr+1],len(g))
                if a==b:continue
                l,r=g[i],g[j]
                if taken[a,l].any() or taken[b,r].any():continue
                u=curr[a,l];v=curr[b,r]
                if present[a,v].any() or present[b,u].any():continue
                delta=pairs[v].sum(0)-pairs[u].sum(0)
                if not np.any(delta):continue
                t1=totals[a]+delta;t2=totals[b]-delta
                g1=np.count_nonzero(t1)-np.count_nonzero(totals[a])
                g2=np.count_nonzero(t2)-np.count_nonzero(totals[b])
                if min(g1,g2)<0 or g1+g2==0:continue
                assert np.array_equal(props[u].sum(0),props[v].sum(0))
                totals[a]=t1;totals[b]=t2
                present[a,u]=False;present[b,v]=False
                present[a,v]=True;present[b,u]=True
                curr[a,l]=v;curr[b,r]=u
                taken[a,l]=True;taken[b,r]=True
                accepted.append([n,sweep,a+42,b+42,g1,g2])
                moved+=1
            if not moved:break
    alt=np.column_stack([np.zeros(5,dtype=int),pool[curr]]).astype(np.int32)
    return alt,audit(d,alt),accepted

def verify(d):
    z=d['z'];n=len(z);j=int(d['j']);area=np.bincount(d['labels'].ravel())
    assert z.dtype==np.uint8 and z[0].all() and z.max()<=1 and len(set(map(bytes,z)))==n
    assert len(area)==z.shape[1]
    assert np.all(z[d['complement'][:,1::2]]+z[d['complement'][:,2::2]]==1)
    assert d['standard'].shape==(5,256) and d['complement'].shape==(5,193)
    assert d['new'].shape==d['joint'].shape==(5,64)
    assert set(d['complement'].ravel())<=set(d['standard'].ravel())
    assert len(set(d['standard'].ravel()))==1276
    ordinary=[]
    for row in d['standard']:
        masks=set(map(bytes,z[row[1:]]))
        assert row[0]==0 and len(masks)==255
        inverse=set(map(bytes,1-z[row[1:]]))
        assert not inverse&masks
        ordinary.append((masks,inverse))
    for a,b in combinations(range(5),2):
        assert len(ordinary[a][0]&ordinary[b][1])==(96 if (a-b)%5 in (1,4) else 0)
    audit(d,d['new'])
    tr=set(d['standard'].ravel())|set(d['joint'].ravel())
    panel=set(d['test_near'])|set(d['test_broad'])
    assert not tr&panel and len(panel)==128
    pts=np.vstack([d['pair_near'],d['pair_broad']])
    assert np.all(z[pts[:,0],j]==1) and np.all(z[pts[:,1],j]==0)
    assert len(tr)+len(panel)+2*len(pts)==n and tr|panel|set(pts.ravel())==set(range(n))
    bg=np.delete(z,j,axis=1)
    seen={bytes(bg[t]) for t in tr|panel}
    for on,off in pts:
        assert bytes(bg[on])==bytes(bg[off]) and bytes(bg[on]) not in seen
        seen.add(bytes(bg[on]))
    bins(1-z[np.r_[d['test_near'],d['new'][:,1:].ravel(),d['pair_near'].ravel()]],area)
    assert len(d['pair_broad'])==64
    assert set(d['joint'].ravel())&set(d['standard'].ravel())=={0}

def make_masks(labels,k):
    j=order(range(int(labels.max())+1),"region",k)[0]
    im=dict(labels=labels,j=j)
    d,info=original(labels,k,j)
    z=d['z'];areas=np.bincount(labels.ravel())
    blocked=np.concatenate([d[name].ravel() for name in ['standard','test_near','test_broad','pair_near','pair_broad']])
    bands=near_pool(areas,{bytes(z[i]) for i in blocked})
    mats=[1-np.frombuffer(b''.join(band),dtype=np.uint8).reshape(-1,len(areas)) for band in bands]
    bal=balance(mats,areas,1-z[d['near'][:,1:]],k)
    free=int(sum(int(x[:,j].sum()) for x in mats))
    pairs=d['pair_near']
    release=min(max(15-free,0),max(0,len(pairs)-8))
    drop=np.sort(stable_rng(k,'release').permutation(len(pairs))[:release])
    d['pair_near']=np.delete(pairs,drop,axis=0)
    ext=1-z[pairs[drop].ravel()]
    band=bins(ext,areas)
    more=[np.vstack([m,ext[band==b]]) for b,m in enumerate(mats)]
    result=joint(bal,more,areas,k)
    index={bytes(x):i for i,x in enumerate(z)}
    def idx(x):return index.setdefault(bytes(x),len(index))
    # Keep the original index ordering up to and including the score-blind exchange.
    for h in np.vstack(bal):idx(1-h)
    d['joint']=np.asarray([[0]+[idx(1-h) for h in seq] for seq in result],dtype=np.int32)
    comp=[];extra=[]
    for ord_ids in d['standard']:
        train=[0];rest=[]
        for x in ord_ids[1:]:
            inv=1-z[x]
            if bytes(inv) in index or 10*int((1-inv)@areas)<=areas.sum():continue
            if len(train)<193:train.extend([int(x),idx(inv)])
            elif len(rest)<63:rest.append(int(x))
            if len(train)==193 and len(rest)==63:break
        assert len(train)==193 and len(rest)==63
        comp.append(train);extra.append(rest)
    d['complement']=np.asarray(comp,dtype=np.int32)
    d['standard']=np.array([[0]+comp[s][1::2]+comp[(s-1)%5][2::2]+extra[s] for s in range(5)],dtype=np.int32)
    d['z']=np.frombuffer(b''.join(index),dtype=np.uint8).reshape(-1,len(areas))
    d['new'],geometry,swaps=exchange(d,k)
    # Discard unused candidate rows before scoring.
    fields=['joint','new','standard','complement','pair_near','pair_broad','test_near','test_broad']
    needed=np.unique(np.concatenate([d[name].ravel() for name in fields]))
    arr={**im,'z':d['z'][needed]}
    for name in fields:arr[name]=np.searchsorted(needed,d[name]).astype(np.int32)
    verify(arr)
    return arr
