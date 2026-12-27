"""A small, local, decoder-only language model for Apple silicon and NVIDIA GPUs."""
from functools import partial
from itertools import islice
import json
import math
from pathlib import Path
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

SPECIAL = ['<|pad|>', '<|user|>', '<|answer|>', '<|end|>']
PAD, USER, ANSWER, END = range(4)


def _device():
    if mx.default_device()!=mx.gpu:
        return 'CPU · MLX'
    return 'NVIDIA GPU · MLX CUDA' if mx.cuda.is_available() else 'Apple GPU · MLX'


def plan(target):
    """Fit a positive target without allocating weights during planning."""
    if type(target) is not int or target < 1:
        raise ValueError('Enter a positive whole number.')
    # Byte vocabulary plus the smallest even-width rotary attention block.
    if target < 32768:
        budget=max(target,546)
        candidates=[]
        for d in range(2,66,2):
            for depth in (1,2,3):
                core=261*d+depth*(4*d*d+2*d)
                units=(budget-core)//(2*d)
                if units<depth: continue
                n=core+units*2*d
                candidates.append((abs(math.log(units/(3.5*d*depth)))+8*(budget-n)/budget,n,d,depth,units))
        _,n,d,depth,units=min(candidates)
        return dict(params=n,target=target,layers=depth,width=d,heads=1,vocab=260,
                    ff=[units//depth+int(i<units%depth) for i in range(depth)],
                    context=128,batch=16,steps=1000,lr=.002,
                    device=_device())
    context = 128 if target < 3e6 else 192 if target < 10e6 else 256
    batch = 16 if target < 3e6 else 8 if target < 25e6 else 4
    desired_vocab = min(16384, max(384, round(math.sqrt(min(target,10**10))*1.5/64)*64))
    desired_depth = 2.5 + 2*(math.log10(target)-5)
    choices = []
    for depth in range(2, max(17, min(129, round(desired_depth*2)+1))):
        # The ideal block costs about 11*d² plus shared vocabulary weights.
        center=(math.isqrt(desired_vocab**2+44*depth*target)-desired_vocab)//(22*depth)
        sizes=range(32,1025,32) if target<=100_000_000 else range(max(32,center//32*32-128),center+161,32)
        for d in sizes:
            # Tied embeddings, one final RMSNorm, QKV/out and two norms per block.
            core = d + depth*(4*d*d+2*d)
            if core >= target:
                break
            base = core + d*desired_vocab
            total_units = (target-base)//(2*d*8)
            ff = total_units*8/depth
            if not 1.5*d <= ff <= 6*d:
                continue
            n = base + total_units*2*d*8
            score = abs(math.log(depth/desired_depth)) + abs(math.log(ff/(3.5*d))) + 8*(target-n)/target
            choices.append((score,n,depth,d,total_units))
    _,n,depth,d,units = min(choices)
    widths = [8*(units//depth+(i < units%depth)) for i in range(depth)]
    steps = min(12000,max(1000,round(2600*math.sqrt(min(target,10**9)/1e6)/100)*100))
    return dict(params=n,target=target,layers=depth,width=d,ff=widths,
                heads=d//(64 if d>=256 and d%64==0 else 32),
                vocab=desired_vocab,context=context,batch=batch,steps=steps,
                lr=round(.0016*math.sqrt(128/d),6),
                device=_device())


class Block(nn.Module):
    def __init__(self,d,heads,ff):
        super().__init__()
        self.heads = heads
        self.rope = nn.RoPE(d//heads)
        self.norm1, self.norm2 = nn.RMSNorm(d),nn.RMSNorm(d)
        self.qkv = nn.Linear(d,3*d,bias=False)
        self.proj = nn.Linear(d,d,bias=False)
        self.up = nn.Linear(d,ff,bias=False)
        self.down = nn.Linear(ff,d,bias=False)

    def __call__(self,x,cache=None):
        b,t,d = x.shape
        q,k,v = [z.reshape(b,t,self.heads,-1).transpose(0,2,1,3)
                 for z in mx.split(self.qkv(self.norm1(x)),3,axis=-1)]
        offset = cache[0].shape[2] if cache else 0
        q,k = self.rope(q,offset=offset),self.rope(k,offset=offset)
        if cache is not None:
            if cache:
                k = mx.concatenate([cache[0],k],axis=2)
                v = mx.concatenate([cache[1],v],axis=2)
            cache[:] = [k,v]
        y = mx.fast.scaled_dot_product_attention(q,k,v,scale=q.shape[-1]**-.5,
                                                mask='causal' if t>1 else None)
        x = x+self.proj(y.transpose(0,2,1,3).reshape(b,t,d))
        return x+self.down(nn.gelu_approx(self.up(self.norm2(x))))


class Decoder(nn.Module):
    def __init__(self,c):
        super().__init__()
        d = c['width']
        self.embed = nn.Embedding(c['vocab'],d)
        self.blocks = [Block(d,c['heads'],ff) for ff in c['ff']]
        self.norm = nn.RMSNorm(d)

    def __call__(self,ids,last=False,cache=None):
        h = self.embed(ids)
        for i,block in enumerate(self.blocks):
            h = block(h,None if cache is None else cache[i])
        return self.embed.as_linear(self.norm(h[:,-1:] if last else h))


def _bpe(pairs, size):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=size,min_frequency=2,special_tokens=SPECIAL,
                                  show_progress=False,initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator((s for pair in pairs[:16000] for s in pair),trainer=trainer)
    return tok


def _encode(tok,pairs,context,stop):
    # Inputs, next labels and response mask. Never teach a false EOS on truncation.
    rows = np.zeros((len(pairs),3,context),dtype=np.int32)
    for i in range(0,len(pairs),1024):
        if stop():
            return None
        chunk = pairs[i:i+1024]
        ids = tok.encode_batch([s for pair in chunk for s in pair])
        for j in range(len(chunk)):
            q = ids[2*j].ids[-context//2:]
            a = ids[2*j+1].ids
            seq = [USER,*q,ANSWER,*a,END][:context+1]
            n = len(seq)-1
            rows[i+j,0,:n] = seq[:-1]
            rows[i+j,1,:n] = seq[1:]
            rows[i+j,2,len(q)+1:n] = 1
    return rows


def _batches(rows,batch,rng):
    # Shuffle inside length buckets, then shuffle the batches. Every example
    # is still visited once per epoch. The final batch may repeat a few rows.
    lengths = rows.shape[2] - np.argmax(rows[:,2,::-1],axis=1)
    buckets = (lengths+31)//32
    indices = rng.permutation(len(rows))
    indices = indices[np.argsort(buckets[indices],kind='stable')]
    batches = np.resize(indices,math.ceil(len(indices)/batch)*batch).reshape(-1,batch)
    rng.shuffle(batches)
    for ids in batches:
        yield rows[ids,:,:int(buckets[ids].max())*32]


def _loss(model,batch):
    logits = model(batch[:,0])
    per_token = nn.losses.cross_entropy(logits,batch[:,1])
    mask = batch[:,2].astype(mx.float32)
    return (per_token*mask).sum()/mx.maximum(mask.sum(),1)


def _save(model,out,config):
    weights = out/'next.safetensors'
    if mx.cuda.is_available():
        # Saving moves the saved arrays into pageable host/GPU memory, and MLX's cache
        # would hand those buffers to later steps. On a full GPU they then page over
        # PCIe forever. Save short-lived copies and drop their buffers.
        mx.clear_cache()
        copies = {k:v+0 for k,v in tree_flatten(model.parameters())}
        mx.eval(copies)
        mx.save_safetensors(str(weights),copies)
        del copies
        mx.clear_cache()
    else:
        model.save_weights(str(weights))
    weights.replace(out/'model.safetensors')
    tmp = out/'config.tmp'
    tmp.write_text(json.dumps(config,indent=2))
    tmp.replace(out/'config.json')


def _key(q):
    return ' '.join(q.lower().split()).rstrip('.?!')


def train(target,pairs,out,report,stop,steps=None,val_pairs=None):
    c = plan(target)
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    if (out/'model.safetensors').exists():
        raise ValueError('A model already exists here. Use a new run directory.')
    rng = np.random.default_rng(42)
    mx.random.seed(42)
    pairs = list(islice(pairs,100000))
    rng.shuffle(pairs)
    if val_pairs is None:
        n = max(1,min(1024,len(pairs)//20))
        val_pairs,pairs = pairs[:n],pairs[n:]
    val_pairs = list(islice(val_pairs,1024))
    heldout = {_key(q) for q,_ in val_pairs}
    pairs = [(q,a) for q,a in pairs if _key(q) not in heldout]
    if not pairs or not val_pairs:
        raise ValueError('Need distinct training and validation prompts.')
    if steps is None:
        steps = max(math.ceil(len(pairs)/c['batch']), min(c['steps'],max(250,math.ceil(5*len(pairs)/c['batch']))))
    if steps < 1:
        raise ValueError('Need at least one training step.')
    c.update(steps=steps,train_count=len(pairs),val_count=len(val_pairs))
    metrics = dict(step=0,steps=steps,params=c['params'],lr=c['lr'])
    def emit(status,**kw):
        metrics.update(status=status,**kw)
        report(dict(metrics))
    emit('Learning a byte-level vocabulary')
    if stop():
        return metrics
    tok = _bpe(pairs,c['vocab'])
    tok.save(str(out/'tokenizer.json'))
    emit('Encoding training and validation examples')
    rows = _encode(tok,pairs,c['context'],stop)
    valid = _encode(tok,val_pairs,c['context'],stop)
    if rows is None or valid is None or stop():
        return metrics
    # Similar-length validation rows avoid padding every batch to the longest reply.
    valid = valid[np.argsort(valid.shape[2] - np.argmax(valid[:,2,::-1],axis=1))]
    del pairs,val_pairs
    model = Decoder(c)
    assert sum(v.size for _,v in tree_flatten(model.parameters())) == c['params']
    opt = optim.AdamW(c['lr'],betas=[.9,.95],weight_decay=.05,bias_correction=True)
    opt.init(model.trainable_parameters())
    state = [model.state,opt.state]
    mx.eval(state)
    grad = nn.value_and_grad(model,_loss)
    cuda = mx.cuda.is_available()
    if cuda:
        # Leave room outside MLX's pool for kernels, cuDNN and allocator fragmentation.
        mx.set_memory_limit(int(mx.device_info()['total_memory']*.8))

    @partial(mx.compile,inputs=state,outputs=state)
    def update(batch,rate):
        opt.learning_rate = rate
        loss,grads = grad(model,batch)
        clipped,_ = optim.clip_grad_norm(grads,1.)
        opt.update(model,clipped)
        return loss

    batch = c['batch']
    best = float('inf')
    stale = 0
    epoch_batches = iter(())
    warmup = max(1,min(200,steps//20))
    interval = max(1,min(500,steps//10))
    log_every = max(1,min(25,steps//100))
    emit('Compiling GPU kernels' if mx.default_device()==mx.gpu else 'Compiling training step')
    tick = time.monotonic()
    count = seen = tokens = 0
    pending = []
    for step in range(1,steps+1):
        if stop():
            break
        sample = next(epoch_batches,None)
        if sample is None:
            epoch_batches = _batches(rows,batch,rng)
            sample = next(epoch_batches)
        lr = c['lr']*min(1,step/warmup)*(.1+.9*math.cos(.5*math.pi*max(0,step-warmup)/max(1,steps-warmup))**2)
        lr *= .5**min(2,stale//2)
        loss = update(mx.array(sample),mx.array(lr,dtype=mx.float32))
        # Schedule updates asynchronously. Only read back the small loss scalars
        # at a reporting boundary; the GPU can work while Python prepares the next batch.
        # On CUDA every queued step holds its own buffers, which can fill the GPU, so
        # finish each step before queuing the next.
        (mx.eval if cuda else mx.async_eval)(loss,state)
        pending.append(loss)
        count += 1
        seen += batch
        tokens += int(np.count_nonzero(sample[:,0]))
        validate = step in (1,steps) or step%interval==0 or stop()
        if validate or step%log_every==0:
            total = sum(v.item() for v in pending)
            pending.clear()
            if not math.isfinite(total):
                raise ArithmeticError('Training became unstable. The best checkpoint was retained.')
            elapsed = max(1e-6,time.monotonic()-tick)
            emit('Validating' if validate else 'Training',step=step,lr=lr,loss=total/count,
                 epoch=seen/len(rows),tokens_s=tokens/elapsed,steps_s=count/elapsed)
            tokens = count = 0
            tick = time.monotonic()
        if validate:
            score = weight = 0.
            for i in range(0,len(valid),batch):
                if stop() and math.isfinite(best):
                    return dict(metrics)
                sub = valid[i:i+batch]
                end = np.flatnonzero(sub[:,2].any(axis=0))[-1]+1
                sub = sub[:,:,:((end+31)//32)*32]
                n = int(sub[:,2].sum())
                score += _loss(model,mx.array(sub)).item()*n
                weight += n
            val = score/weight
            if not math.isfinite(val):
                raise ArithmeticError('Validation failed. The last best checkpoint was retained.')
            if val < best:
                best = val
                stale = 0
                c.update(best_step=step,best_loss=best)
                _save(model,out,c)
            else:
                stale += 1
            emit('Training',val_loss=val,best_loss=best,best_step=c['best_step'])
            tick = time.monotonic()
            if stale>=4 and seen>=len(rows):
                emit('Early stop after four validation checks without improvement')
                break
    return dict(metrics)


def generate(out,prompt):
    out = Path(out)
    c = json.loads((out/'config.json').read_text())
    tok = Tokenizer.from_file(str(out/'tokenizer.json'))
    model = Decoder(c)
    model.load_weights(str(out/'model.safetensors'))
    model.eval()
    ids = [USER,*tok.encode(prompt).ids[-c['context']//2:],ANSWER]
    cache = [[] for _ in model.blocks]
    answer = []
    for _ in range(min(c['context']-len(ids)+1,128)):
        logits = model(mx.array([ids]),last=True,cache=cache)[0,0,:tok.get_vocab_size()]
        # Avoid repeating a four-token phrase verbatim in a loop.
        if len(answer)>=4:
            for j in range(len(answer)-3):
                if answer[j:j+3]==answer[-3:]:
                    logits[answer[j+3]] = -float('inf')
        start = END if answer else END+1
        token = int(mx.argmax(logits[start:]).item())+start
        if token==END:
            break
        answer.append(token)
        ids = [token]
        if len(answer)>=12 and answer[-4:]==answer[-8:-4]==answer[-12:-8]:
            del answer[-8:]
            break
    return tok.decode(answer).strip()
