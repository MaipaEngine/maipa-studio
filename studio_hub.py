"""Search the public Hub, measure sample suitability, cache selected training rows."""
import hashlib, json, math, random, re, shutil, time, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from studio_data import _records, _key, _NOISE, _FOLLOWUP, _CONTEXT, _BOILERPLATE

HUB='https://huggingface.co/api/datasets'
VIEW='https://datasets-server.huggingface.co/'
MIB=1024**2
SKIP=re.compile(r'bench|eval|test[-_ ]set|toxicity|toxic|uncensor|nsfw|jailbreak|attack|injection|exploit|medical|clinical|finance|audio|speech|video|vision|image|multimodal|translation|hinglish|chinese|preference|reward|dpo|embedding|synthetic-persona|agentic|function.call|tool.use|codefeedback',re.I)
LICENSES={'apache-2.0','mit','cc0-1.0','cc-by-4.0','cc-by-3.0','cc-by-sa-3.0',
          'cc-by-sa-4.0','bsd-3-clause','bsd-2-clause','odc-by','isc','unlicense'}
ERRORS=(httpx.HTTPError,ValueError,KeyError,TypeError,IndexError,AttributeError,RecursionError)

def plan(params):
    terms=['conversation','dialogue','question answering','chat']
    if params>=1_000_000: terms+=['instruction','general qa','instruction tuning']
    if params>=5_000_000: terms+=['reasoning','instruct','explanation']
    return dict(terms=terms,chars=350 if params<3e6 else 560 if params<10e6 else 780,
                ideal=min(450,95+int(90*(math.log10(params)-5))),
                count=2+int(params>=1e6)+int(params>=5e6)+int(params>=20e6),
                budget=min(24000,1800+params//400))

def get(client,url,**params):
    with client.stream('GET',url,params=params) as r:
        r.raise_for_status()
        buf=bytearray()
        for part in r.iter_bytes(65536):
            buf.extend(part)
            if len(buf)>6*MIB: raise ValueError('Response exceeds sample limit')
        return json.loads(buf)

def search(client,term):
    try:
        matches=get(client,HUB,search=term,filter='language:en',sort='downloads',direction=-1,limit=40)
        found=[]
        for m in matches:
            repo=m['id']
            tags=set(m.get('tags',[]))
            if (not re.fullmatch(r'[\w.-]+/[\w.-]+',repo) or SKIP.search(repo) or
                any(m.get(k) for k in ('gated','disabled','private')) or
                'modality:text' not in tags or tags & {'modality:image','modality:audio','modality:video'}):
                continue
            licenses=sorted(t[8:] for t in tags if t.startswith('license:'))
            if not licenses or not set(licenses)<=LICENSES: continue
            popularity=min(1,math.log10(1+m.get('downloads',0))/6)
            likes=min(1,math.log10(1+m.get('likes',0))/3)
            found.append(dict(repo=repo,revision=m.get('sha'),license=licenses,term=term,
                              prior=round(.6*popularity+.4*likes,4)))
        return sorted(found,key=lambda a:-a['prior'])[:4]
    except ERRORS: return []

def pair(row,profile):
    if not isinstance(row,dict): return
    if 'messages' in row: row={'messages':row['messages']}
    elif 'conversations' in row: row={'conversations':row['conversations']}
    elif 'instruction' in row:
        row=dict(row,input=row.get('input') or row.get('context') or '',
                 output=row.get('output') or row.get('response') or row.get('answer'))
    elif 'question' in row and 'correct_answer' in row:
        row=dict(row,answer=row['correct_answer'])
    for q,a,_ in _records(row):
        if not isinstance(q,str) or not isinstance(a,str): return
        q,a=q.strip(),a.strip()
        if len(q)<8: continue
        if len(a)<3 or len(q)+len(a)>profile['chars'] or q==a: return
        text=q+' '+a
        if (_NOISE.search(text) or _FOLLOWUP.fullmatch(q) or _CONTEXT.search(q)
            or _BOILERPLATE.search(a) or re.search(r'<\||<think>|https?://|\S+@\S+\.\w+',text)
            or sum(c.isascii() for c in text)<.86*len(text) or len(set(text.lower().split()))<4):
            return
        return q,a

def page(client,meta,offset,profile):
    args=dict(dataset=meta['repo'],config=meta['config'],split=meta['split'])
    if profile['limited'].is_set() and offset: raise ValueError('Hub row rate limit')
    try:
        if profile['limited'].is_set(): raise ValueError('Use preview')
        body=get(client,VIEW+'rows',**args,offset=offset,length=100)
    except (httpx.HTTPError,ValueError) as e:
        if isinstance(e,httpx.HTTPStatusError) and e.response.status_code==429:
            profile['limited'].set()
        if offset: raise
        body=get(client,VIEW+'first-rows',**args)
    result={}
    for item in body['rows']:
        p=pair(item['row'],profile)
        if p: result[_key(p[0])]=p
    return result,body.get('num_rows_total'),len(body['rows'])

def inspect_sample(client,meta,profile,stop):
    if stop(): return
    try:
        splits=get(client,VIEW+'splits',dataset=meta['repo'])['splits']
        options=[s for s in splits if s['split'].lower() in ('train','train_sft','training')
                 and not SKIP.search(s['config'])]
        if not options: return
        s=min(options,key=lambda x:(x['config'] not in ('default','en','english','all'),x['split']!='train_sft'))
        meta.update(config=s['config'],split=s['split'])
        cached=profile['saved'].get((meta['repo'],meta['revision']))
        if cached and cached[0]['config']==meta['config'] and cached[0]['split']==meta['split']:
            saved,path=cached
            with path.open() as stream:
                examples=[json.loads(line) for _,line in zip(range(100),stream)]
            rows={_key(v[0]):v for r in examples if (v:=pair(r,profile))}
            total,n=saved['available'],max(len(examples),saved['sampled'])
            n=max(n,round(len(examples)*saved['sampled']/max(1,saved['usable'])))
            meta['cached']=True
        else:
            rows,total,n=page(client,meta,0,profile)
            if total is None:
                total=0
                meta['preview']=True
        if len(rows)<6 or (total and total<150): return
        diversity=len({_key(a) for q,a in rows.values()})/len(rows)
        if diversity<.65:return
        fit=sum(math.exp(-abs(math.log((len(q)+len(a))/profile['ideal']))) for q,a in rows.values())/len(rows)
        score=.40*len(rows)/n+.28*fit+.15*diversity+.10*meta['prior']+.07*min(1,total/profile['budget'])
        meta.update(score=round(score,4),usable=len(rows),sampled=n,available=total)
        return meta,rows
    except ERRORS: return

def download(client,cache,candidate,profile,limit,stop):
    meta,rows=candidate
    if meta.get('cached'):
        saved,path=profile['saved'][meta['repo'],meta['revision']]
        if saved['limit']>=limit or profile['limited'].is_set():
            return path
    fingerprint=json.dumps([meta[k] for k in ('repo','revision','config','split')]+[profile['chars']])
    path=cache/(hashlib.sha256(fingerprint.encode()).hexdigest()+'.jsonl')
    info=path.with_suffix('.meta')
    if info.exists() and path.exists() and time.time()-path.stat().st_mtime<604800:
        if not json.loads(info.read_text()).get('preview') and json.loads(info.read_text()).get('limit',0)>=limit:
            return path
    offsets=list(range(100,min(meta['available'],100_000_000),100))
    random.Random(42).shuffle(offsets)
    for offset in offsets[:min(16,math.ceil(limit/30))]:
        if stop(): raise InterruptedError
        if len(rows)>=limit: break
        try: rows.update(page(client,meta,offset,profile)[0])
        except ERRORS: break
    tmp=path.with_suffix('.part')
    with tmp.open('w') as f:
        for q,a in list(rows.values())[:limit]:
            f.write(json.dumps(dict(request=q,answer=a),ensure_ascii=False)+'\n')
    tmp.replace(path)
    info.write_text(json.dumps(dict(meta,pairs=min(limit,len(rows)),limit=limit),indent=2))
    return path

def discover(root,params,report,stop):
    profile=plan(params)
    cache=Path(root)/'.hf-ranked'
    cache.mkdir(exist_ok=True)
    if shutil.disk_usage(root).free<params*10+400*MIB: report('Disk space is tight. Attempting training anyway.')
    report('Searching Hugging Face · '+', '.join(profile['terms']))
    profile['limited']=threading.Event()
    profile['saved']={}
    for file in cache.glob('*.meta'):
        path=file.with_suffix('.jsonl')
        if not path.exists() or time.time()-path.stat().st_mtime>604800: continue
        saved=json.loads(file.read_text())
        if saved.get('preview') or saved['pairs']<100: continue
        key=saved['repo'],saved['revision']
        if key not in profile['saved'] or profile['saved'][key][0]['pairs']<saved['pairs']:
            profile['saved'][key]=saved,path
    results=[]
    with httpx.Client(timeout=8,follow_redirects=False) as client, ThreadPoolExecutor(5) as pool:
        groups=list(pool.map(lambda term:search(client,term),profile['terms']))
        unique={m['repo']:m for group in groups for m in group}
        report(f'Checking train splits and sampling {len(unique)} Hugging Face datasets')
        samples=pool.map(lambda m:inspect_sample(client,m,profile,stop),unique.values())
        ranked=sorted(filter(None,samples),key=lambda c:-c[0]['score'])
        if stop(): raise InterruptedError
        if not ranked: raise ValueError('No usable public Hub samples. Check network or retry after rate limits.')
        selected=[]
        for distinct in (True,False):
            for candidate in ranked:
                if len(selected)>=profile['count']: break
                if candidate in selected: continue
                if distinct and any(x[0]['term']==candidate[0]['term'] for x in selected): continue
                selected.append(candidate)
        limit=math.ceil(profile['budget']/len(selected))
        report('Fetching top samples · '+', '.join(c[0]['repo'] for c in selected))
        paths=pool.map(lambda c:download(client,cache,c,profile,limit,stop),selected)
        for c,path in zip(selected,paths):
            results.append((path,'HF · '+c[0]['repo'],limit))
    (cache/'ranking.json').write_text(json.dumps(dict(params=params,queries=profile['terms'],
        shortlisted=len(unique),ranked=[c[0] for c in ranked],rate_limited=profile['limited'].is_set(),selected=[c[0]['repo'] for c in selected]),indent=2))
    protected={p for p,_,_ in results}
    files=sorted(cache.glob('*.jsonl'),key=lambda p:p.stat().st_mtime)
    size=sum(p.stat().st_size for p in files)
    for p in files:
        if size<=64*MIB:break
        if p not in protected and re.fullmatch('[a-f0-9]{64}',p.stem):
            size-=p.stat().st_size
            p.unlink()
            p.with_suffix('.meta').unlink(missing_ok=True)
    return results
