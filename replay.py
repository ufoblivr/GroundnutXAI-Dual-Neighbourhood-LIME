"""Evaluate the study's three main methods from stored single-class response panels."""
from pathlib import Path
import argparse
import csv
import os
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[key]='1'
import numpy as np
from estimator import SEEDS, train, importance, probability
from estimator.shared import control, stability

ROOT=Path(__file__).resolve().parent
PAIR='matched_effect_mae_half_near_half_ordinary'


def evaluate(key, d):
    """Average repeats within each photograph. Each mask row uses 1 for visible."""
    h,p=1.-d['z'],d['p']
    output={}
    for s,seed in enumerate(SEEDS):
        n,w,v=[d[x][s] for x in ('small','broad','standard')]
        fitted,_=train(key,seed,d['labels'],d['z'][n],p[n],d['z'][w],p[w])
        original=control(h[v],p[v])
        fitted['standard']=(original,original)
        for method,pair in fitted.items():
            log=method!='standard'
            values=output.setdefault(method,{})
            for cond,model,ids in zip(('near','ordinary'),pair,(n,w)):
                test=d['test_'+cond]
                residual=probability(model,h[test],log)-p[test]
                offset=probability(model,h[:1],log)[0]-p[0]
                on,off=d['pair_'+cond].T
                diff=probability(model,h[on],log)-probability(model,h[off],log)
                result={'score_mae':100*np.mean(abs(residual)),
                        'change_mae':100*np.mean(abs(residual-offset)),
                        'effect_mae':100*np.mean(abs(diff-(p[on]-p[off]))) if len(on) else np.nan,
                        'rank':importance(model,h[ids[1:]],1) if log else model[0][1:]}
                for field,value in result.items():
                    values.setdefault(cond+'_'+field,[]).append(value)
    for values in output.values():
        for name in ('near','ordinary'):
            ranks=values.pop(name+'_rank')
            label='broad' if name=='ordinary' else name
            values[label+'_signed_top5_jaccard']=stability(ranks)
        values[PAIR]=np.mean([values['near_effect_mae'],values['ordinary_effect_mae']])
        for field in values:
            values[field]=float(np.mean(values[field]))
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panels',type=Path,default=ROOT/'panels')
    parser.add_argument('--example',action='store_true',help='Replay only the worked example')
    args=parser.parse_args()
    if not __debug__:
        raise RuntimeError('Run with Python assertions enabled.')
    with (ROOT/'results/table1.csv').open(encoding='utf8',newline='') as f:
        refs={(r['cohort'],r['method']):r for r in csv.DictReader(f)}
    for name in (['Holdout B'] if args.example else ['Development','Holdout A','Holdout B']):
        files=sorted((args.panels/name.replace(' ','_')).glob('406f83*.npz' if args.example else '*.npz'))
        if len(files)!=(1 if args.example else 60):
            raise SystemExit('Missing panels for '+name+'. See docs/reproduction.md for the local archive format.')
        rows=[]
        for f in files:
            with np.load(f,allow_pickle=False) as d:
                rows.append(evaluate(f.stem,dict(d)))
        for method in ('standard','L0','L4'):
            means={field:np.nanmean([row[method][field] for row in rows]) for field in rows[0][method]}
            print(name,method,'near change MAE %.5f pp, near overlap %.5f' %
                  (means['near_change_mae'],means['near_signed_top5_jaccard']))
            if not args.example:
                for field,number in means.items():
                    np.testing.assert_allclose(number,float(refs[name,method][field]),atol=1e-9,rtol=0,err_msg=field)
    if not args.example:
        print('PASS  81 aggregate outcomes from 180 saved response panels')


if __name__=='__main__':
    main()
