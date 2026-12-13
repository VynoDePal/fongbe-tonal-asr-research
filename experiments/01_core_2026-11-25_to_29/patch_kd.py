import sys
NL=chr(10)
src,dst=sys.argv[1],sys.argv[2]; s=open(src,encoding='utf-8').read()
def rep(old,new):
    global s
    n=s.count(old); assert n==1,(old,n); s=s.replace(old,new)
rep('from ctc_model import CTCModel','from ctc_model import CTCModel'+NL+'import numpy as np')
rep("ap.add_argument('--init',default='')","ap.add_argument('--init',default='')"+NL+"ap.add_argument('--teacher',required=True)"+NL+"ap.add_argument('--kd-weight',type=float,default=1.0)")
rep("'ref':r['transcription'] or ''}","'ref':r['transcription'] or '','id':r['id']}")
KD=NL.join(['class DSKD(DS):','    def __init__(s,items,prefixes):','        super().__init__(items); s.pref=prefixes; s.mm=None; s.idx={}','        for k,p in enumerate(prefixes):','            J=json.load(open(p+".json")); s.C=J["nclass"]','            for i,(o,n) in J["index"].items(): s.idx[i]=(k,o,n)','    def __getitem__(s,i):','        w,ids,ii=DS.__getitem__(s,i)','        if s.mm is None: s.mm=[np.memmap(p+".bin",dtype=np.float16,mode="r") for p in s.pref]','        t=s.idx.get(s.items[i]["id"])','        if t is None: tp=torch.zeros(0,s.C)','        else:','            k,o,n=t; tp=torch.from_numpy(np.array(s.mm[k][o*s.C:(o+n)*s.C],dtype=np.float32).reshape(n,s.C))','        return w,ids,ii,tp','def collate_kd(b):','    W,L,T,TL,ix=collate([x[:3] for x in b])','    N=torch.tensor([x[3].shape[0] for x in b]); TP=torch.zeros(len(b),max(1,int(N.max())),b[0][3].shape[1])','    for j,x in enumerate(b): TP[j,:x[3].shape[0]]=x[3]','    return W,L,T,TL,ix,TP,N',''])
rep('torch.manual_seed(a.seed)',KD+'torch.manual_seed(a.seed)')
rep('hist=[];','hist=[]; CTCH=[]; KLH=[];')
rep('ds=DS(train); model.train()',"ds=DSKD(train,a.teacher.split(',')); model.train()"+NL+"log('professeur : clips couverts',sum(1 for x in train if x['id'] in ds.idx),'/',len(train))")
rep('collate_fn=collate,num_workers=a.workers,pin_memory=True','collate_fn=collate_kd,num_workers=a.workers,pin_memory=True')
rep('    for W,L,T,TL,ix in loader:','    for W,L,T,TL,ix,TP,TN in loader:')
rep("        lp=F.log_softmax(lg.float(),-1).transpose(0,1)"+NL+"        loss=F.ctc_loss(lp,T.to(dev),fl,TL.to(dev),blank=0,reduction='mean',zero_infinity=True)",NL.join(["        lps=F.log_softmax(lg.float(),-1); lp=lps.transpose(0,1)","        ctc=F.ctc_loss(lp,T.to(dev),fl,TL.to(dev),blank=0,reduction='mean',zero_infinity=True)","        Tm=min(lps.shape[1],TP.shape[1]); tp=TP[:,:Tm].to(dev,non_blocking=True)","        fr=torch.arange(Tm,device=dev)[None]<torch.minimum(fl.to(dev),TN.to(dev))[:,None]","        kl=((tp.exp()*(tp-lps[:,:Tm])).sum(-1)*fr).sum()/fr.sum().clamp(min=1)","        loss=ctc+a.kd_weight*kl; CTCH.append(ctc.item()); KLH.append(kl.item())"]))
rep("'gn %.2f'%float(gn),","'ctc %.3f kl %.3f'%(sum(CTCH[-a.log_every:])/len(CTCH[-a.log_every:]),sum(KLH[-a.log_every:])/len(KLH[-a.log_every:])),'gn %.2f'%float(gn),")
open(dst,'w',encoding='utf-8').write(s); print('patch ok')
