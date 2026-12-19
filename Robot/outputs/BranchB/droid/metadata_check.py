"""Second source eligibility check: exact GCS 1.0.1 metadata ids, no text display."""
import json,os,urllib.request,urllib.parse,hashlib,concurrent.futures
from collections import Counter
from pathlib import Path
def h(v):return hashlib.sha256(v.encode()).hexdigest()
paths=json.load(open('aux/episode_id_to_path.json'));l=json.load(open('aux/droid_language_annotations.json'))
idx=[json.loads(u)for u in open('extra_audit.jsonl')if json.loads(u)['status']=='missing_annotation']
ref={h(k):k for k in paths}
def check(record):
    eid=ref[record['episode_id_sha256']];path=paths[eid];base='robotics/droid_raw/1.0.1/'+path+'/metadata_'
    url='https://storage.googleapis.com/storage/v1/b/gresearch/o?'+urllib.parse.urlencode(dict(prefix=base,maxResults=3,fields='items(name)'))
    try:
        r=json.loads(urllib.request.urlopen(url,timeout=10).read())
        names=[v['name'][len(base):-5]for v in r.get('items',[]) if v['name'].endswith('.json') and v['name'].startswith(base)]
    except Exception as ex:return 'http_error'
    if len(names)!=1:return 'n='+str(len(names))
    if names[0]==eid:return 'same_id_still_missing'
    return 'different_id_with_annotation' if names[0]in l else 'different_id_still_missing'
with concurrent.futures.ThreadPoolExecutor(max_workers=5)as ex: print(dict(Counter(ex.map(check,idx))))
