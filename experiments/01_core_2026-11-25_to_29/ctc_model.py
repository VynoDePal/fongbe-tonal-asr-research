import math, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

CONVS=[(10,5)]+[(3,2)]*4+[(2,2)]*2

def frame_lengths(n):
    for k,s in CONVS: n=torch.div(n-k,s,rounding_mode='floor')+1
    return n

class Layer(nn.Module):
    def __init__(s,drop=0.1,lin=nn.Linear,dim=1024,ffn=4096,heads=16):
        super().__init__()
        s.ln1=nn.LayerNorm(dim); s.ln2=nn.LayerNorm(dim)
        s.q,s.k,s.v,s.o=[lin(dim,dim) for _ in range(4)]
        s.fc1=lin(dim,ffn); s.fc2=lin(ffn,dim); s.drop=drop; s.dim=dim; s.nh=heads
    def forward(s,x,mask):
        B,T,_=x.shape; h=s.ln1(x)
        sp=lambda t: t.view(B,T,s.nh,s.dim//s.nh).transpose(1,2)
        a=F.scaled_dot_product_attention(sp(s.q(h)),sp(s.k(h)),sp(s.v(h)),attn_mask=mask,dropout_p=s.drop if s.training else 0.0)
        x=x+F.dropout(s.o(a.transpose(1,2).reshape(B,T,s.dim)),s.drop,s.training)
        h=F.dropout(F.gelu(s.fc1(s.ln2(x))),s.drop,s.training)
        return x+F.dropout(s.fc2(h),s.drop,s.training)

class CTCModel(nn.Module):
    def __init__(s,vocab,drop=0.1,mask_prob=0.05,mask_len=10,ckpt_layers=False,lin=nn.Linear,dim=1024,layers=24,ffn=4096,heads=16):
        super().__init__()
        s.convs=nn.ModuleList(); s.lns=nn.ModuleList(); ci=1
        for k,st in CONVS:
            s.convs.append(nn.Conv1d(ci,512,k,stride=st)); s.lns.append(nn.LayerNorm(512)); ci=512
        s.pln=nn.LayerNorm(512); s.mp=lin(512,dim)
        s.pc=nn.Conv1d(dim,dim,128,padding=64,groups=16)
        s.layers=nn.ModuleList([Layer(drop,lin,dim,ffn,heads) for _ in range(layers)]); s.fln=nn.LayerNorm(dim)
        s.head=lin(dim,vocab); s.drop=drop; s.mask_prob=mask_prob; s.mask_len=mask_len; s.ckpt_layers=ckpt_layers
    def load_meta(s,sd,keep_head=False):
        P='encoder_frontend.'
        for i in range(7):
            s.convs[i].weight.data.copy_(sd[f'{P}feature_extractor.layers.{i}.conv.weight']); s.convs[i].bias.data.copy_(sd[f'{P}feature_extractor.layers.{i}.conv.bias'])
            s.lns[i].weight.data.copy_(sd[f'{P}feature_extractor.layers.{i}.layer_norm.weight']); s.lns[i].bias.data.copy_(sd[f'{P}feature_extractor.layers.{i}.layer_norm.bias'])
        s.pln.weight.data.copy_(sd[P+'post_extract_layer_norm.weight']); s.pln.bias.data.copy_(sd[P+'post_extract_layer_norm.bias'])
        s.mp.weight.data.copy_(sd[P+'model_dim_proj.weight']); s.mp.bias.data.copy_(sd[P+'model_dim_proj.bias'])
        v=sd[P+'pos_encoder.conv.weight_v'].float(); g=sd[P+'pos_encoder.conv.weight_g'].float()
        s.pc.weight.data.copy_(g*v/v.norm(dim=(0,1),keepdim=True)); s.pc.bias.data.copy_(sd[P+'pos_encoder.conv.bias'])
        for i,l in enumerate(s.layers):
            p=f'encoder.layers.{i}.'
            for m,n in [(l.ln1,'self_attn_layer_norm'),(l.ln2,'ffn_layer_norm'),(l.q,'self_attn.q_proj'),(l.k,'self_attn.k_proj'),(l.v,'self_attn.v_proj'),(l.o,'self_attn.output_proj'),(l.fc1,'ffn.inner_proj'),(l.fc2,'ffn.output_proj')]:
                m.weight.data.copy_(sd[p+n+'.weight']); m.bias.data.copy_(sd[p+n+'.bias'])
        s.fln.weight.data.copy_(sd['encoder.layer_norm.weight']); s.fln.bias.data.copy_(sd['encoder.layer_norm.bias'])
        if keep_head:
            s.head.weight.data.copy_(sd['final_proj.weight']); s.head.bias.data.copy_(sd['final_proj.bias'])
    def frontend_params(s):
        return list(s.convs.parameters())+list(s.lns.parameters())
    def forward(s,wav,wav_lens):
        x=wav[:,None]
        for c,ln in zip(s.convs,s.lns): x=F.gelu(ln(c(x).transpose(1,2)).transpose(1,2))
        x=s.mp(s.pln(x.transpose(1,2)))
        B,T,_=x.shape; fl=frame_lengths(wav_lens).clamp(max=T)
        valid=torch.arange(T,device=x.device)[None]<fl[:,None]
        if s.training and s.mask_prob>0:
            starts=torch.rand(B,T,device=x.device)<s.mask_prob/s.mask_len
            m=torch.zeros_like(starts)
            for j in range(s.mask_len): m[:,j:]|=starts[:,:T-j]
            x=x.masked_fill(m[...,None],0.0)
        x=F.dropout(x,s.drop,s.training)
        x=x*valid[...,None]
        x=x+F.gelu(s.pc(x.transpose(1,2))[...,:-1]).transpose(1,2)
        mask=valid[:,None,None,:]
        for l in s.layers:
            x=checkpoint(l,x,mask,use_reentrant=False) if (s.ckpt_layers and s.training) else l(x,mask)
        return s.head(s.fln(x)),fl

