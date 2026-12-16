"""Recompute paired differences and diagnostic counts from the OCR audit tables on CPU."""
from pathlib import Path
import csv, json, random
import numpy as np
from scipy.stats import binomtest

base=Path(__file__).resolve().parent
def read(file):
    with (base/file).open(encoding='utf8') as f: return list(csv.DictReader(f))
def load(file):return json.loads((base/file).read_text())
protocol=load('study.json')
arms=['original','tesseract_clean','tesseract_degraded','vintern']
strata={x['pair_id']:int(x['stratum']) for x in read('archived_scores.csv')}
pairs=sorted(strata)
assert len(pairs)==227
dec={(r['arm'],r['pair_id'],int(r['label'])):r for r in read('decisions.csv')}
assert len(dec)==1816
def array(arm,col):return np.array([int(dec[arm,p,0][col]) for p in pairs])
def summary(arr):
    lo,hi=np.quantile(arr,[.025,.975])
    return [float(lo),float(hi)]
rng=np.random.default_rng(protocol['bootstrap_seed'])
blocks=[[i for i,k in enumerate(pairs) if strata[k]==s] for s in sorted(set(strata.values()))]
idx=np.column_stack([rng.choice(b,size=(protocol['bootstrap_replicates'],len(b))) for b in blocks])
stats={}
human={arm:array(arm,'positive') for arm in arms}
for arm in arms:
    x=human[arm]
    ci=binomtest(int(x.sum()),len(x)).proportion_ci()
    stats[arm]=dict(fp=int(x.sum()),fpr=float(x.mean()),fpr_exact_ci=[ci.low,ci.high])
    assert all(dec[arm,p,1]['positive']=='1' for p in pairs)
    if arm in ('original','vintern'):
        old=array(arm,'archived')
        stats[arm]['both']=int(sum(old*x))
        stats[arm]['only_a100']=int(sum(old>x))
        stats[arm]['only_l4']=int(sum(old<x))
for first,second in [('vintern','tesseract_clean'),('tesseract_clean','tesseract_degraded')]:
    x=human[first]-human[second]
    a,b=int(sum(x==1)),int(sum(x==-1))
    stats[first+'_minus_'+second]=dict(reduction_pp=100*float(x.mean()),ci_pp=summary(100*x[idx].mean(axis=1)),
                                       first_only=a,second_only=b,mcnemar_p=binomtest(a,a+b).pvalue)
    assert len(x)==227
v=read('vintern_pages.csv')
caps=[r for r in v if r['label']=='0' and r['limit']=='1']
repeats={r['id'] for r in caps if r['repeat']=='1'}
fp={dec['vintern',p,0]['id'] for p in pairs if dec['vintern',p,0]['positive']=='1'}
assert len(v)==2589 and len(fp)==58 and fp.issubset(repeats)
stats['vintern_pages']=dict(human_capped=len(caps),human_repeated=sum(int(r['repeat']) for r in caps),
       source_repeated=sum(int(r['ref_repeat']) for r in caps),fp_with_capped_repetition=len(fp&repeats),
       insertion_share=sum(int(r['insertions']) for r in caps)/sum(int(r['edits']) for r in caps),
       failed_pages=sum(int(r['failed']) for r in v))
raw=read('edit_diagnostics.csv')
diag={(r['arm'],r['pair_id'],int(r['label'])):r for r in raw}
assert len(diag)==len(raw)==988
control=sorted(random.Random(20261216).sample(pairs,40))
assert control==sorted({p for arm,p,y in diag if arm=='control150'})
full=read('documents.csv')
for r in full:
    row=diag[r['variant'],r['pair_id'],int(r['label'])]
    assert row['id']==r['id'] and row['errors']==r['edits'] and row['word_errors']==r['word_edits']
for group,ids,variants in [('all',pairs,['clean_scan','degraded_scan']),('subset',control,['clean_scan','control150','degraded_scan'])]:
    stats[group]={}
    for variant in variants:
        g=[diag[variant,p,k] for p in ids for k in [0,1]]
        def tot(key):return sum(int(r[key]) for r in g)
        metrics={k:tot(k) for k in ('pages','chars','words','errors','word_errors','i_hook','i_dot','spaces_deleted')}
        metrics.update(cer_pct=100*tot('errors')/tot('chars'),wer_pct=100*tot('word_errors')/tot('words'))
        if group=='all':
            metrics['after_preprocessing']=sum(int(r['reflow_edits']) for r in full if r['variant']==variant)
        stats[group][variant]=metrics
for p in pairs:
    if dec[arms[1],p,0]['positive']!=dec[arms[2],p,0]['positive']:
        stats['changed_human']={arm:{k:dec[arm,p,0][k] for k in ('id','vote','chunks','positive')} for arm in arms}
out=json.dumps(stats,indent=2,allow_nan=False)
print(out)
(base/'effects.json').write_text(out+'\n')
