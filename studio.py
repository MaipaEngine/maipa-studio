"""AIAI loopback-only studio. Serves a single local training queue."""
import hmac, json, os, shutil, subprocess, sys, threading, time, uuid, traceback
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

ROOT=Path(__file__).resolve().parent
RUNS=ROOT/'studio_runs'
# Remote access behind an HTTPS proxy. Both are required; every request then needs the token.
TOKEN=os.environ.get('STUDIO_TOKEN','')
PUBLIC_HOST=os.environ.get('STUDIO_PUBLIC_HOST','')
ACTIVE=('preparing','training','stopping')
lock=threading.RLock()
gpu=threading.Lock()
status=dict(state='idle',history=[],sources=[],ready=False,elapsed=0,detail='Ready')
current=None
started=0
worker=None

def resources():
    """Installed RAM, free disk and, with an NVIDIA driver, dedicated GPU memory."""
    result=dict(ram=os.sysconf('SC_PAGE_SIZE')*os.sysconf('SC_PHYS_PAGES'),free=shutil.disk_usage(ROOT).free)
    if sys.platform=='linux':
        try:
            text=subprocess.check_output(['nvidia-smi','--query-gpu=memory.total','--format=csv,noheader,nounits'],
                                         text=True,timeout=10,stderr=subprocess.DEVNULL)
            # MiB per GPU. Training uses one GPU, so warn against the smallest.
            result['vram']=min(int(line) for line in text.splitlines() if line.strip())*1024**2
        except (OSError,ValueError,subprocess.SubprocessError):
            pass  # No driver, or unified memory reported as [N/A]: use system RAM.
    return result

def load_latest():
    global current
    for file in sorted(RUNS.glob('*/summary.json'),key=lambda x:x.stat().st_mtime,reverse=True):
        try:
            saved=json.loads(file.read_text())
            if saved.get('ready') and (file.parent/'model.safetensors').exists():
                status.update(saved)
                current=file.parent
                break
        except (OSError,ValueError):
            continue

def snapshot():
    with lock:
        result=status.copy()
        result['history']=list(status['history'])
        if result.get('target',0)>2**53-1:
            result['target']=str(result['target'])
        if result['state'] in ACTIVE:
            result['elapsed']=round(time.monotonic()-started,1)
        return result

def update(event):
    with lock:
        if event.get('state')=='training' and status['state']=='preparing':
            status['state']='training'
        for k in ('params','layers','width','heads','vocab','context','batch','steps','lr','device',
                  'step','loss','val_loss','best_loss','tokens_s','steps_s','epoch','detail','sources',
                  'train_count','val_count','best_step'):
            if k in event and event[k] is not None:
                status[k]=event[k]
        if 'step' in event and ('loss' in event or 'val_loss' in event):
            history=status['history']
            item={'step':event['step'],'loss':status.get('loss'),'val_loss':event.get('val_loss') if event.get('validated') else None}
            if history and history[-1]['step']==item['step']:
                history[-1].update({k:v for k,v in item.items() if v is not None})
            else:
                history.append(item)
            if len(history)>1200:
                history[:]=history[::2]

def run(folder,target):
    global current
    try:
        command=[sys.executable,'-u',str(ROOT/'studio_worker.py'),'train',str(folder),str(target)]
        with (folder/'run.log').open('w') as log, subprocess.Popen(command,stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,text=True,cwd=ROOT) as process:
            last=''
            for line in process.stdout:
                log.write(line)
                log.flush()
                if line.startswith('EVENT '):
                    update(json.loads(line[6:]))
                elif line.strip():
                    last=line.strip()
            if process.wait():
                raise RuntimeError(last[:300] or f'Worker exited with code {process.returncode}')
        with lock:
            stopped=(folder/'stop').exists()
            ready=all((folder/f).is_file() for f in ('model.safetensors','tokenizer.json','config.json'))
            if not ready and not stopped:
                raise RuntimeError('Training ended without a checkpoint')
            if ready:
                current=folder
            status.update(state='stopped' if stopped else 'complete',ready=ready,
                          detail=('Stopped' if stopped else 'Complete')+(' · Best checkpoint saved' if ready else ''),
                          elapsed=round(time.monotonic()-started,1))
            (folder/'summary.json').write_text(json.dumps(status))
    except Exception as exc:
        traceback.print_exc()
        with lock:
            ready=all((folder/f).is_file() for f in ('model.safetensors','tokenizer.json','config.json'))
            if ready:
                current=folder
            status.update(state='error',detail=str(exc),ready=ready,elapsed=round(time.monotonic()-started,1))
            if ready:
                (folder/'summary.json').write_text(json.dumps(status))
    finally:
        gpu.release()

def start(target):
    global started,worker
    if isinstance(target,str) and target.isascii() and target.isdecimal():
        target=int(target)
    if type(target) is not int or target<1:
        raise ValueError('Enter a positive whole number.')
    with lock:
        if not gpu.acquire(False):
            raise RuntimeError('GPU busy. Finish the current job first.')
        try:
            folder=RUNS/(time.strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:6])
            folder.mkdir(parents=True)
            started=time.monotonic()
            status.clear()
            status.update(state='preparing',target=target,history=[],sources=[],ready=False,
                          detail='Finding datasets',run=folder.name,elapsed=0)
            worker=threading.Thread(target=run,args=(folder,target))
            worker.start()
        except Exception:
            gpu.release()
            raise

def stop():
    with lock:
        if status['state'] in ACTIVE:
            (RUNS/status['run']/'stop').touch()
            status.update(state='stopping',detail='Stopping training')

def chat(msg):
    if not isinstance(msg,str) or not msg.strip() or len(msg)>4096:
        raise ValueError('Enter a message of 1–4096 characters.')
    if not gpu.acquire(False):
        raise RuntimeError('GPU busy')
    try:
        if not current:
            raise RuntimeError('Train a model first.')
        result=subprocess.run([sys.executable,str(ROOT/'studio_worker.py'),'chat',str(current)],
                              text=True,input=msg,capture_output=True,timeout=120,cwd=ROOT)
        for line in reversed(result.stdout.splitlines()):
            if line.startswith('EVENT '):
                return json.loads(line[6:])['answer'] or 'The model generated no reply.'
        raise RuntimeError('Generation failed. '+result.stderr[-200:])
    finally:
        gpu.release()

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass
    def respond(self,obj,code=200):
        html=isinstance(obj,bytes)
        data=obj if html else json.dumps(obj,allow_nan=False).encode()
        self.send_response(code)
        self.send_header('Content-Type',('text/html' if html else 'application/json')+'; charset=utf-8')
        self.send_header('Content-Length',str(len(data)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Frame-Options','DENY')
        self.send_header('Content-Security-Policy',"default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(data)
    def valid(self):
        if TOKEN:
            # The proxy may rewrite Host, so never treat a local Host as trusted here.
            try:
                cookie=SimpleCookie(self.headers.get('Cookie','')).get('studio')
            except CookieError:
                return False
            return (cookie is not None and hmac.compare_digest(cookie.value.encode(),TOKEN.encode())
                    and self.headers.get('Origin') in (None,'https://'+PUBLIC_HOST))
        port=self.server.server_port
        hosts=(f'127.0.0.1:{port}',f'localhost:{port}')
        return self.headers.get('Host') in hosts and self.headers.get('Origin') in (None,*('http://'+h for h in hosts))
    def login(self):
        """Swap the token in a private link for a cookie, then drop it from the address."""
        url=urlsplit(self.path)
        key=parse_qs(url.query).get('key',[''])[0]
        if not TOKEN or url.path!='/' or not hmac.compare_digest(key.encode(),TOKEN.encode()):
            return False
        self.send_response(303)
        self.send_header('Location','/')
        self.send_header('Set-Cookie',f'studio={TOKEN}; Path=/; HttpOnly; Secure; SameSite=Lax')
        self.send_header('Cache-Control','no-store')
        self.send_header('Referrer-Policy','no-referrer')
        self.send_header('Content-Length','0')
        self.end_headers()
        return True
    def do_GET(self):
        if self.login():
            return
        if not self.valid():
            return self.respond({'error':'Open Studio with its private link' if TOKEN else 'Local requests only'},403)
        if self.path=='/':
            return self.respond((ROOT/'studio.html').read_bytes())
        if self.path=='/api/resources':
            return self.respond(resources())
        if self.path=='/api/runs':
            runs=[]
            for f in sorted(RUNS.glob('*/summary.json'),reverse=True):
                try:
                    record=json.loads(f.read_text())
                    if record.get('ready') and (f.parent/'model.safetensors').is_file():
                        runs.append(dict(run=f.parent.name,params=record['params'],best_loss=record.get('best_loss')))
                except (OSError,ValueError,KeyError):
                    continue
            return self.respond({'runs':runs})
        if self.path=='/api/status':
            return self.respond(snapshot())
        self.respond({'error':'Unknown route'},404)
    def do_POST(self):
        if not self.valid() or self.headers.get_content_type()!='application/json':
            return self.respond({'error':'Local JSON requests only'},403)
        try:
            length=int(self.headers.get('Content-Length','0'))
            if not 0<=length<=32768:
                raise ValueError('Request too large')
            body=json.loads(self.rfile.read(length) or b'{}')
            if not isinstance(body,dict):
                raise ValueError('Expected JSON object')
            if self.path=='/api/train':
                start(body.get('params'))
            elif self.path=='/api/select':
                global current
                with lock:
                    if gpu.locked():
                        raise RuntimeError('GPU busy')
                    folder=next((d for d in RUNS.glob('*/summary.json') if d.parent.name==body.get('run')),None)
                    if folder is None:
                        raise ValueError('Unknown run')
                    data=json.loads(folder.read_text())
                    if not data.get('ready') or not (folder.parent/'model.safetensors').is_file():
                        raise ValueError('No model checkpoint')
                    current=folder.parent
                    status.clear()
                    status.update(data)
            elif self.path=='/api/stop':
                stop()
            elif self.path=='/api/chat':
                return self.respond({'answer':chat(body.get('message'))})
            else:
                return self.respond({'error':'Unknown route'},404)
            self.respond({'ok':True})
        except ValueError as exc:
            self.respond({'error':str(exc)},400)
        except RuntimeError as exc:
            self.respond({'error':str(exc)},409)
        except Exception as exc:
            self.respond({'error':str(exc)},500)

def main():
    if bool(TOKEN)!=bool(PUBLIC_HOST) or TOKEN and (len(TOKEN)<32 or not TOKEN.isalnum()):
        sys.exit('Set STUDIO_PUBLIC_HOST and a STUDIO_TOKEN of at least 32 letters and digits together.')
    load_latest()
    with ThreadingHTTPServer(('0.0.0.0' if TOKEN else '127.0.0.1',8080),Handler) as server:
        print('Maipa Studio · http://127.0.0.1:8080',flush=True)
        if '--open' in sys.argv:
            import webbrowser
            webbrowser.open('http://127.0.0.1:8080')
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            stop()

if __name__=='__main__':
    main()
