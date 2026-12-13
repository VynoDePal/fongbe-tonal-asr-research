# Tests de omni_sc.py (GPU 0) pour les deux points de depart et les deux types de tete : identite au depart avec CTCModel,
# nombre de brouillons, effet de la reinjection, gradients presents et finis.
import sys,json,torch,torch.nn.functional as F
S='/workspace/zindi'; sys.path.insert(0,S+'/scripts')
from ctc_model import CTCModel
from omni_sc import OmniSC
NS=len(json.load(open(sys.argv[1],encoding='utf-8'))['symbols']); dev='cuda'
torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
for init in ('omniASR-W2V-300M.pt','omniASR-CTC-300M-v2.pt'):
    sd=torch.load(S+'/model/'+init,map_location='cpu',weights_only=False)['model']
    for mode in ('shared','dedicated'):
        torch.manual_seed(0)
        om=OmniSC(36,NS,char_head=mode,drop=0.0,mask_prob=0.0); om.load_meta(sd)
        base=CTCModel(36,drop=0.0,mask_prob=0.0); bsd=base.state_dict()
        base.load_state_dict({k:v for k,v in om.state_dict().items() if k in bsd})
        om=om.to(dev).eval(); base=base.to(dev).eval()
        torch.manual_seed(1); W=torch.randn(2,48000,device=dev); L=torch.tensor([48000,30000],device=dev)
        with torch.no_grad(): a,_=om(W,L); b,_=base(W,L)
        d=float((a-b).abs().max()); n=(len(om.sc_logits),len(om.syl_logits))
        print('T1',init,mode,'identite %.2e'%d,'brouillons',n,'params %.1fM'%(sum(p.numel() for p in om.parameters())/1e6),flush=True); assert d<1e-4 and n==(2,3)
        with torch.no_grad():
            om.sc_cond.weight.normal_(0,0.05); om.syl_cond.weight.normal_(0,0.05); c,_=om(W,L)
        d2=float((c-a).abs().max()); print('T2 reinjection active %.2e'%d2,flush=True); assert d2>1e-3
        with torch.no_grad(): om.sc_cond.weight.zero_(); om.syl_cond.weight.zero_()
        om.train()
        with torch.autocast('cuda',dtype=torch.bfloat16): lg,fl=om(W,L)
        T=torch.randint(1,36,(2,10),device=dev); TS=torch.randint(2,NS,(2,5),device=dev)
        def ctc(z,t,k): return F.ctc_loss(F.log_softmax(z.float(),-1).transpose(0,1),t,fl,torch.full((2,),k,device=dev),blank=0,zero_infinity=True)
        loss=0.7*ctc(lg,T,10)+0.3*sum(ctc(z,T,10) for z in om.sc_logits)/2+0.15*sum(ctc(z,TS,5) for z in om.syl_logits)/3
        loss.backward()
        P={'sc_cond':om.sc_cond.weight,'syl_head':om.syl_head.weight,'syl_cond':om.syl_cond.weight,'head':om.head.weight,'couche0_q':om.layers[0].q.weight}
        if om.char_head is not None: P['char_head']=om.char_head.weight
        G={k:(None if v.grad is None else float(v.grad.norm())) for k,v in P.items()}
        print('T3',mode,json.dumps(G),flush=True); assert all(g is not None and g==g and g>0 for g in G.values())
        del om,base; torch.cuda.empty_cache()
print('TESTS_OK',flush=True)
