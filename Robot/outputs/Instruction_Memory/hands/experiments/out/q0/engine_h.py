"""Offline local inference worker. Each request has only raw pixels and its own text.
One visible GPU. Reruns write to separate result folders. Job files are JSON, never executable.
"""
import gc,json,time,traceback,os,sys,importlib,hashlib,shutil
from pathlib import Path
import torch,transformers
from PIL import Image
from transformers import AutoProcessor
class Engine:
    def __init__(self,model):
        st=time.time()
        self.name=model
        m='models/qwen4' if model=='qwen' else 'gemma/model'
        self.q=model=='qwen'
        print('start',m,time.ctime(),torch.__version__,transformers.__version__,torch.cuda.get_device_name(0),flush=True)
        self.p=AutoProcessor.from_pretrained(m,trust_remote_code=self.q,local_files_only=True)
        self.t=self.p.tokenizer;self.t.padding_side='left'
        if self.t.pad_token_id is None:self.t.pad_token_id=248044 if self.q else 0
        kw=dict(use_kernels=False,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa')
        if self.q:
            cls=transformers.Qwen4MoeForConditionalGeneration
            kw.update(device_map=None,experts_implementation='grouped_mm')
        else:
            cls=transformers.Gemma4UnifiedForConditionalGeneration
            kw.update(device_map={'':0})
        self.m=cls.from_pretrained(m,**kw).eval()
        if self.q:
            print('placing ngram on host. remaining modules on gpu',flush=True)
            embed=self.m.model.language_model.layers[1].ple.ple_embedding
            host=embed.ngram_embedding
            embed.ngram_embedding=None
            self.m.to('cuda')
            embed.ngram_embedding=host
            self.m.hf_device_map={'ngram_embedding':'cpu','others':'cuda'}
            gc.collect();torch.cuda.empty_cache()
        self.ids=[self.t.encode(s,add_special_tokens=False)[-1] for s in ['L','R',' L',' R']]
        eos=self.m.generation_config.eos_token_id
        self.eos={eos} if isinstance(eos,int) else set(eos)
        self.eos.add(self.t.pad_token_id)
        self.info=dict(model=model,torch=torch.__version__,transformers=transformers.__version__,dtype='bf16',
           hw=torch.cuda.get_device_name(0),init=time.time()-st,memGB=torch.cuda.memory_allocated()/1e9,
           map=str(getattr(self.m,'hf_device_map',{})),eos=list(self.eos),options=self.ids,
           reader='unconstrained greedy first token; whitespace trimmed L/R, all other tokens invalid',
           writer='greedy free generation through EOS, no truncation to budget')
        print('loaded',str(self.info)[:1300],flush=True)
    @torch.inference_mode()
    def infer(self,requests,kind,max_tokens):
        start=time.time()
        msgs=[[dict(role='user',content=[dict(type='image',image=im) for im in imgs]+[dict(type='text',text=txt)])] for imgs,txt in requests]
        kw=dict(tokenize=True,return_dict=True,return_tensors='pt',add_generation_prompt=True)
        if self.q:kw.update(reasoning_effort='off',padding=True)
        else:
            kw.update(enable_thinking=False,processor_kwargs={'padding':True,'images_kwargs':{'max_soft_tokens': 560 if kind in ('write','full') else 70}})
        ins=self.p.apply_chat_template(msgs,**kw)
        ins={k:v.to(device='cuda',dtype=torch.bfloat16 if torch.is_floating_point(v) else v.dtype)for k,v in ins.items()}
        lens=ins['attention_mask'].sum(dim=1).tolist()
        if kind=='write':
            y=self.m.generate(**ins,do_sample=False,max_new_tokens=max_tokens,use_cache=True,pad_token_id=self.t.pad_token_id)
            ids=y[:,ins['input_ids'].shape[1]:].tolist()
            aux=[{} for x in ids]
        else:
            a=self.m(**ins,logits_to_keep=1,use_cache=False).logits[:,-1,:].float()
            if not torch.isfinite(a).all():raise ValueError('nonfinite logits')
            ids=a.argmax(-1,keepdim=True).tolist()
            aux=[dict(lr_logits=x) for x in a[:,self.ids].tolist()]
        elapsed=time.time()-start
        data=[]
        for i,x in enumerate(ids):
            end=next((j for j,c in enumerate(x)if c in self.eos),len(x))
            ans=self.t.decode(x[:end],skip_special_tokens=False)
            data.append(dict(output=ans,raw_ids=x[:end+1],ntok=lens[i],cutoff=kind=='write' and end==len(x),
               sec_per_item=round(elapsed/len(ids),5),batch=len(ids),**aux[i]))
        return data
    def run(self,requests,kind,batch,limit=1):
        out=[];start=time.time()
        while len(out)<len(requests):
            block=requests[len(out):len(out)+batch]
            try:
                v=self.infer(block,kind,limit)
            except torch.cuda.OutOfMemoryError:
                if batch==1:raise
                batch=max(1,batch//2);print('reduce batch to',batch,flush=True)
                gc.collect();torch.cuda.empty_cache();continue
            out.extend(v)
            if len(out)==len(v) or len(out)%100==0 or len(out)==len(requests):
                print(kind,len(out),len(requests),round(time.time()-start,2),'tokens',v[0]['ntok'],'sample',repr(v[0]['output'])[:165],flush=True)
        return out
def main():
    model=sys.argv[1];qdir=Path('jobs')/model;qdir.mkdir(exist_ok=True,parents=True)
    engine=Engine(model)
    (qdir/'info.json').write_text(json.dumps(engine.info,indent=1))
    last=time.time()
    while time.time()-last<1800:
        if (qdir/'STOP').exists():break
        jobs=sorted(qdir.glob('*.job'))
        if not jobs:time.sleep(2);continue
        j=jobs[0];run=j.with_suffix('.running');j.rename(run)
        try:
            cfg=json.loads(run.read_text());print('job',cfg,flush=True)
            import stimuli,execute_h
            importlib.reload(stimuli);importlib.reload(execute_h)
            execute_h.execute(cfg,engine)
            print('DONE',j,flush=True)
            run.rename(j.with_suffix('.done'))
        except Exception:
            traceback.print_exc();run.rename(j.with_suffix('.error'));gc.collect();torch.cuda.empty_cache()
        last=time.time()
if __name__=='__main__':main()
