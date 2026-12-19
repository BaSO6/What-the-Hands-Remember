"""Small CPU shape and invariance test only."""
import torch
from transformers import LlamaConfig,LlamaForCausalLM
import intervene as k
def fixture():
 k.dev='cpu'
 cfg=LlamaConfig(vocab_size=32024,hidden_size=128,intermediate_size=144,num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=2,max_position_embeddings=512)
 cfg._attn_implementation='eager'
 k.lm=LlamaForCausalLM(cfg).requires_grad_(False).eval()
 def pref(x,text):
    tok=[1]+[int(v) for v in text.encode()]+[1]*7
    g=torch.Generator().manual_seed(int(x.sum()))
    px=torch.randn(1,256,128,generator=g)*.02
    emb=k.lm.model.embed_tokens(torch.tensor([tok]))
    out=k.lm(inputs_embeds=torch.cat((emb[:,:1],px,emb[:,1:]),1),use_cache=True)
    return out.past_key_values,out.logits[0,-1],tok
 k.prefill=pref
 row=k.read('scenes/manifest.json')['rows'][0];row['instructions']=['A','B']
 return row
if __name__=='__main__':
 r=fixture();z=k.paired(r,0)
 print(z['native_check'],z['transplant'][0]['all']['kl'])
