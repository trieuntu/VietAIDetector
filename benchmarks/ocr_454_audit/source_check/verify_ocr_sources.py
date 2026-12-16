"""Check the frozen OCR subset against the reconstructed news test split. Python 3.11+."""
import csv
import hashlib
import json
from pathlib import Path
import sys

def require(ok, message):
    if not ok:
        raise ValueError(message)

def main():
    if len(sys.argv) not in (2,3):
        raise SystemExit("Usage: python3 verify_ocr_sources.py data/test.json [pdf_folder]")
    data=Path(sys.argv[1]).read_bytes()
    require(hashlib.sha256(data).hexdigest()=='3918a9c9815a1dc6280e14748d2a61100431bd52ca0a50170b6e6e18b2b7853b', 'Unexpected full test split SHA-256')
    docs={d['id']:d for d in json.loads(data)}
    require(len(docs)==2358, 'Expected 2,358 test documents')
    with Path(__file__).with_name('OCR-454-verified-manifest.csv').open(encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    require(len(rows)==len(set(r['id'] for r in rows))==454, 'Expected 454 unique inputs')
    pairs={}
    checked=0
    for i,r in enumerate(rows,1):
        name=r['id']
        doc=docs[name]
        require(i==int(r['order']), 'Unexpected row order')
        require(all(str(doc[k])==r[k] for k in ['pair_id','label','text_sha256']), name)
        require(hashlib.sha256(doc['text'].encode('utf-8')).hexdigest()==r['text_sha256'], name)
        pairs.setdefault(r['pair_id'],[]).append((r['label'],r['stratum'],r['pilot'],r['control150']))
        if len(sys.argv)==3:
            for arm in ('native','clean_scan','degraded_scan'):
                path=Path(sys.argv[2])/arm/(name+'.pdf')
                require(hashlib.sha256(path.read_bytes()).hexdigest()==r[arm+'_pdf_sha256'], str(path))
                checked+=1
    require(len(pairs)==227 and all(len(g)==2 and g[0][0]=='0' and g[1][0]=='1' and g[0][1:]==g[1][1:] for g in pairs.values()),'Pair mismatch')
    require(sum(int(r['pages']) for r in rows)==2589,'Unexpected page count')
    require(sum(int(r['pilot']) for r in rows)==24,'Pilot mismatch')
    require(sum(int(r['control150']) for r in rows)==80 and sum(int(r['pages']) for r in rows if r['control150']=='1')==446,'Control mismatch')
    print('Verified 454 texts in 227 pairs, 12 pilot pairs, 40 control pairs.')
    print(f'PDF checksums verified: {checked}' if checked else 'PDFs not supplied. Only text and manifest checks performed.')

if __name__=='__main__':
    main()
