"""GPU jobs run in their own process so Metal memory is released on exit."""
import json
import sys
from pathlib import Path

def emit(**values):
    print('EVENT '+json.dumps(values,allow_nan=False),flush=True)

def main():
    action, folder = sys.argv[1:3]
    out = Path(folder)
    import fast_engine as engine
    if action=='chat':
        emit(answer=engine.generate(out,sys.stdin.read()))
        return
    from studio_data import prepare
    target=int(sys.argv[3])
    stop=lambda: (out/'stop').exists()
    def detail(s):
        if stop():
            raise InterruptedError()
        emit(detail=str(s))
    validating=False
    def report(event):
        nonlocal validating
        event=dict(event)
        event['validated']=validating and event.get('status')=='Training'
        validating=event.get('status')=='Validating'
        info=dict(event)
        if 'status' in info:
            info['detail']=str(info.pop('status'))
        emit(**info)
    report(engine.plan(target))
    from studio_hub import discover
    root=Path(__file__).resolve().parent
    remote=discover(root,target,detail,stop)
    (out/'ranking.json').write_bytes((root/'.hf-ranked'/'ranking.json').read_bytes())
    train,val,sources=prepare(root,target,detail,remote)
    if not any(s.startswith('HF · ') for s in sources):
        raise ValueError('No Hugging Face pairs passed filtering.')
    (out/'datasets.json').write_text(json.dumps([json.loads(path.with_suffix('.meta').read_text())
        for path,source,_ in remote if source in sources and path.with_suffix('.meta').exists()],indent=2))
    if stop():
        return
    emit(sources=sources,train_count=len(train),val_count=len(val),state='training',
         detail=f'{len(train):,} training pairs · {len(val):,} validation pairs')
    result=engine.train(target,train,out,report,stop,val_pairs=val)
    if result:
        report(result)

if __name__=='__main__':
    try:
        main()
    except InterruptedError:
        sys.exit(0)
