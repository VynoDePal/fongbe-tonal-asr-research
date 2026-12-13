# MWER sur N-best fixe avec score de fusion : p_i = softmax_i( log P_CTC(h_i|x) [modele courant, differentiable] + o_i ),
# o_i = constante par hypothese (ici fa*KenLM + fb*mots). Risque du clip = somme_i p_i (e_i - moyenne(e)).
import torch, torch.nn.functional as F
def mwer_fused(lp_tbv,fl,groups,total_w):
    dev=lp_tbv.device; idx=[]; tg=[]; tl=[]; seg=[]; E=[]; O=[]; W=[]
    for b,hyps,errs,offs,w in groups:
        s0=len(tl)
        for h,e,o in zip(hyps,errs,offs): idx.append(b); tg.extend(h); tl.append(len(h)); E.append(float(e)); O.append(float(o))
        seg.append((s0,len(tl))); W.append(float(w))
    if not seg: return lp_tbv.sum()*0, {}
    it=torch.tensor(idx,device=dev)
    nll=F.ctc_loss(lp_tbv[:,it],torch.tensor(tg,device=dev,dtype=torch.long),fl[it],torch.tensor(tl,device=dev,dtype=torch.long),blank=0,reduction='none',zero_infinity=False)
    sc=-nll+torch.tensor(O,device=dev,dtype=nll.dtype); Et=torch.tensor(E,device=dev,dtype=nll.dtype)
    loss=sc.new_zeros(()); ee=0.0; top=0.0
    for (s0,s1),w in zip(seg,W):
        p=torch.softmax(sc[s0:s1],0); e=Et[s0:s1]
        loss=loss+w*(p*(e-e.mean())).sum(); ee+=w*float((p.detach()*e).sum()); top+=w*float(e[int(sc[s0:s1].detach().argmax())])
    sw=sum(W)
    return loss/total_w, {'exp_err':ee/sw,'top_err':top/sw,'finite':bool(torch.isfinite(nll).all())}
