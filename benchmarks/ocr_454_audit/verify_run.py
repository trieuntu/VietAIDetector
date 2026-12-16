"""Verify the four-condition L4 results from released numerical data, without model weights."""
import csv, hashlib, json, math
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parent
def read(name):
    with (ROOT/name).open(encoding='utf-8') as f:return list(csv.DictReader(f))
def load(name):return json.loads((ROOT/name).read_text())
protocol=load('study.json')
p=load('l4/progress.json')
assert p['environment']['input_sha256']==protocol['input_sha256']
assert p['environment']['revisions']==protocol['revisions']
rows=read('decisions.csv')
assert len(rows)==len(p['predictions'])==1816
lookup={(x['id'],x['arm']):x for x in rows}
assert len(lookup)==1816
ids={r['id'] for r in rows}
assert len(ids)==454
quality=read('documents.csv')
assert len(quality)==908
for variant in ['clean_scan','degraded_scan']:
    subset=[r for r in quality if r['variant']==variant]
    assert len(subset)==454 and {r['id'] for r in subset}==ids
    assert sum(int(r['pages']) for r in subset)==2589
    for k in ['0','1','all']:
        g=[r for r in subset if k=='all' or r['label']==k]
        q=next(r for r in load('quality.json') if r['variant']==variant and str(r['label'])==k)
        for metric,num,den in [('cer','edits','chars'),('wer','word_edits','words')]:
            assert math.isclose(q[metric],sum(int(r[num]) for r in g)/sum(int(r[den]) for r in g))
        if k=='all':print(variant,'CER',q['cer'],'WER',q['wer'])
assert len({(x['id'],x['variant']) for x in p['predictions']})==1816
for r in p['predictions']:
    s=r['scores']
    row=lookup[r['id'],r['variant']]
    assert r['label']==int(row['label']) and all(math.isfinite(x) for x in s)
    v=sum(x<protocol['threshold'] for x in s)/len(s)
    assert math.isclose(v,float(row['vote'])) and r['prediction']==int(row['positive'])==int(v>.5)
    assert r['partial']==int(row['partial'])==int(0<v<=.5)
for r in load('detection_summary.json'):
    g=[x for x in rows if x['arm']==r['arm']]
    assert len(g)==454 and {x['id'] for x in g}==ids and Counter(x['label'] for x in g)=={'0':227,'1':227}
    for prefix,items in [('',g),('retained_',[x for x in g if x['hold']=='False'])]:
        fp=sum(int(x['positive']) for x in items if x['label']=='0')
        fn=sum(1-int(x['positive']) for x in items if x['label']=='1')
        assert fp==r[prefix+'fp'] and fn==r[prefix+'fn']
        print(r['arm'],prefix,len(items),'FP',fp,'FN',fn)
print('Verified 1816 predictions and',sum(len(r['scores']) for r in p['predictions']),'chunk scores')
