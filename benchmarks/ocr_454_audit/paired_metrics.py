"""Check cross-run differences and compute OCR metrics on CPU. Requires NumPy and SciPy.
Run on a writable copy of the audit package. No benchmark text or GPU is required.
"""
import csv, json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

root=Path(__file__).resolve().parent
def read(path):
    with (root/path).open() as f:
        return list(csv.DictReader(f))
def save(path,rows):
    with (root/path).open('w',newline='') as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
def load(path):
    return json.loads((root/path).read_text())
study=load('study.json')
p=load('l4/progress.json')
t=study['threshold']
assert p['environment']['revisions']==study['revisions']
assert p['environment']['input_sha256']==study['input_sha256']
l4={(r['variant'],r['id']):r for r in p['predictions']}
assert len(l4)==len(p['predictions'])==1816
arch=read('archived_scores.csv')
a100={(r['arm'],r['id']):json.loads(r['scores']) for r in arch}
assert len(arch)==len(a100)==908 and all(r['same_input']=='True' for r in arch)
strata={r['pair_id']:int(r['stratum']) for r in arch}
pairs=sorted(strata)
assert len(pairs)==227
rng=np.random.default_rng(study['bootstrap_seed'])
blocks=[[i for i,key in enumerate(pairs) if strata[key]==s] for s in sorted(set(strata.values()))]
idx=np.column_stack([rng.choice(b,size=(study['bootstrap_replicates'],len(b))) for b in blocks])
q={(r['variant'],r['id']):r for r in read('documents.csv')}
byid={(r['pair_id'],int(r['label'])):r['id'] for r in arch}
assert len(byid)==454
dec={(r['arm'],r['id']):r for r in read('decisions.csv')}
changes=[]
for (arm,name),s in a100.items():
    b=l4[arm,name]['scores']
    assert len(s)==len(b)
    u,v=[sum(x<t for x in a) for a in (s,b)]
    assert int(2*u>len(s))==int(dec[arm,name]['archived'])
    if (2*u>len(s))!=(2*v>len(b)):
        assert l4[arm,name]['label']==0
        changed=[(i+1,x,y) for i,(x,y) in enumerate(zip(s,b)) if (x<t)!=(y<t)]
        changes.append(dict(arm=arm,id=name,chunks=len(s),a100_votes=u,l4_votes=v,
                            a100_fp=int(2*u>len(s)),l4_fp=int(2*v>len(s)),crossings=json.dumps(changed)))
save('decision_changes.csv',changes)
assert len(changes)==8
def summary(x,bs):
    lo,hi=np.quantile(bs,[.025,.975])
    return [float(x),float(lo),float(hi)]
def rho(x,y):
    u,v=[rankdata(a,axis=-1) for a in (x,y)]
    u-=u.mean(axis=-1,keepdims=True)
    v-=v.mean(axis=-1,keepdims=True)
    return (u*v).sum(axis=-1)/np.sqrt((u*u).sum(axis=-1)*(v*v).sum(axis=-1))
def auc(h,a):
    n=h.shape[-1]
    ranks=rankdata(np.concatenate([h,a],axis=-1),axis=-1)
    return (ranks[...,n:].sum(axis=-1)-n*(n+1)/2)/n**2
def f1(h,a):
    fp=(h>.5).sum(axis=-1)
    fn=(a<=.5).sum(axis=-1)
    tn=h.shape[-1]-fp
    tp=a.shape[-1]-fn
    return tn/(2*tn+fp+fn)+tp/(2*tp+fn+fp)
def calc(func,h,a):
    return summary(func(h,a),func(h[idx],a[idx]))
transcription=[]
for arm in ['tesseract_clean','tesseract_degraded','vintern']:
    kind='degraded_scan' if arm=='tesseract_degraded' else 'clean_scan'
    for label in (0,1,'all'):
        row=dict(arm=arm,label=label)
        for metric,col,den in [('cer','edits','chars'),('wer','word_edits','words')]:
            def values(k):
                return np.array([sum(int(q[kind,byid[pair,y]][k]) for y in (0,1) if label in (y,'all')) for pair in pairs])
            x,y=values(('vintern_' if arm=='vintern' else '')+col),values(den)
            row[metric]=summary(x.sum()/y.sum(),x[idx].sum(axis=1)/y[idx].sum(axis=1))
        transcription.append(row)
(root/'transcription_metrics.json').write_text(json.dumps(transcription,indent=2,allow_nan=False)+'\n')
results=[]
for device,scores in [('A100',a100),('L4',{k:r['scores'] for k,r in l4.items()})]:
    for arm in ['original','vintern','tesseract_clean','tesseract_degraded']:
        if device=='A100' and arm.startswith('tesseract'):continue
        def arrays(k):
            g=[np.array(scores[arm,byid[key,k]]) for key in pairs]
            assert all(len(z)>0 and np.isfinite(z).all() for z in g)
            return np.array([z.mean() for z in g]),np.array([(z<t).mean() for z in g])
        mh,vh=arrays(0)
        ma,va=arrays(1)
        r=dict(device=device,arm=arm,fp=int(sum(vh>.5)),fn=int(sum(va<=.5)),
               partial_human=int(sum((vh>0)&(vh<=.5))),auc_vote=calc(auc,vh,va),
               auc_mean=calc(auc,-mh,-ma),macro_f1=calc(f1,vh,va))
        if arm=='original':
            m0,v0=mh,vh
        else:
            kind='degraded_scan' if arm=='tesseract_degraded' else 'clean_scan'
            rows=[q[kind,byid[key,0]] for key in pairs]
            cer=np.array([int(a['vintern_edits' if arm=='vintern' else 'edits'])/int(a['chars']) for a in rows])
            dv=np.round(vh-v0,12)
            dm=mh-m0
            r.update(delta_vote_pp=summary(100*dv.mean(),100*dv[idx].mean(axis=1)),
                     delta_score=summary(dm.mean(),dm[idx].mean(axis=1)),
                     rho_vote=calc(rho,cer,dv),rho_score=calc(rho,cer,dm))
        print(device,arm,r['fp'],r['fn'],r['partial_human'])
        for k,v in r.items():
            if isinstance(v,list):print(k, ' '.join(f'{x:.6f}' for x in v))
        results.append(r)
(root/'paired_metrics.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
