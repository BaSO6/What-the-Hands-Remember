from extract import *
import urllib.request,urllib.parse
from collections import Counter
idx={u['id']:u for u in map(json.loads,open('extra_audit.jsonl')) if u['status']=='not_in_map'}
l=json.load(open('aux/droid_language_annotations.json'))
def todo():
    i=0
    for p in sorted(Path('raw').glob('*-of-00031')):
        for b in records(p):
            if i in idx:
                d=parse(b)
                f=Path(bytes(d['episode_metadata/file_path'][0]).decode())
                path='/'.join(f.parent.parts[-4:])
                assert digest(path.encode())==idx[i]['relative_path_sha256']
                yield path
            i+=1
def check(path):
    base='robotics/droid_raw/1.0.1/'+path+'/metadata_'
    url='https://storage.googleapis.com/storage/v1/b/gresearch/o?'+urllib.parse.urlencode(dict(prefix=base,maxResults=3,fields='items(name)'))
    try:
        r=json.loads(urllib.request.urlopen(url,timeout=10).read())
        names=[v['name'][len(base):-5]for v in r.get('items',[]) if v['name'].endswith('.json') and v['name'].startswith(base)]
    except Exception as ex:return 'http_error'
    if len(names)!=1:return 'n='+str(len(names))
    return 'same_path_with_annotation' if names[0]in l else 'same_path_missing'
with concurrent.futures.ThreadPoolExecutor(max_workers=5)as ex:print(dict(Counter(ex.map(check,todo()))))
