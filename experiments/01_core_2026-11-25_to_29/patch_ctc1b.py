import sys
NL=chr(10)
src,dst=sys.argv[1],sys.argv[2]; s=open(src,encoding='utf-8').read()
def rep(old,new):
    global s
    n=s.count(old); assert n==1,(old,n); s=s.replace(old,new)
rep('from ctc_model import CTCModel','from ctc_model import CTCModel'+NL+'import bitsandbytes as bnb')
rep("ap.add_argument('--init',default='')","ap.add_argument('--init',default='')"+NL+"ap.add_argument('--base',default=S+'/model/omniASR-CTC-1B-v2.pt')")
rep('model=CTCModel(len(voc),ckpt_layers=a.ckpt_layers)','ARCH=dict(dim=1280,layers=48,ffn=5120,heads=16)'+NL+'model=CTCModel(len(voc),ckpt_layers=a.ckpt_layers,**ARCH)')
rep("sd=torch.load(S+'/model/omniASR-CTC-300M-v2.pt'",'sd=torch.load(a.base')
rep('ddp=DDP(model,device_ids=[rank])','ddp=DDP(model,device_ids=[rank],gradient_as_bucket_view=True)')
rep('opt=torch.optim.AdamW(','opt=bnb.optim.AdamW8bit(')
s=s.replace("'vocab':voc,","'vocab':voc,'arch':ARCH,")
open(dst,'w',encoding='utf-8').write(s); print('patch ok',s.count("'arch':ARCH"))
