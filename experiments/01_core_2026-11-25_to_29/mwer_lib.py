# Outils MWER pour CTC : N meilleures hypotheses par echantillonnage de chemins, erreur Zindi par clip, perte de risque.
import sys, collections
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0,'/workspace/zindi/official')
from score import tokens, _distance

def collapse_rows(paths):
    keep=np.ones(paths.shape,bool); keep[:,1:]=paths[:,1:]!=paths[:,:-1]; keep&=paths!=0
    return [tuple(r[k].tolist()) for r,k in zip(paths,keep)]

def ids2text(ids,voc): return ' '.join(''.join(voc[i] for i in ids).split())

def zindi_err(ref_tokens,text):
    # erreur Zindi d'un clip : distance d'edition en syllabes tonales / longueur de la reference
    return _distance(ref_tokens,tokens(text,False))/len(ref_tokens)

@torch.no_grad()
def nbest_sample(logits_tv,n_samples,max_hyps,temp,gen):
    # logits_tv : (T,V). Renvoie (hypotheses distinctes non vides, nb de transcriptions distinctes tirees, hypothese gloutonne).
    g=logits_tv.argmax(-1)
    pr=torch.softmax(logits_tv.float()/temp,-1)
    s=torch.multinomial(pr,n_samples,replacement=True,generator=gen).T
    paths=torch.cat([g[None],s],0).cpu().numpy()
    hyps=collapse_rows(paths)
    out=[hyps[0]] if hyps[0] else []
    for h,_ in collections.Counter(hyps[1:]).most_common():
        if len(out)>=max_hyps: break
        if h and h not in out: out.append(h)
    return out, len(set(hyps)), hyps[0]

def mwer_loss(lp_tbv,fl,groups,total_w):
    # lp_tbv : (T,B,V) log-probas differentiables. groups : (b, hypotheses, erreurs, poids du clip).
    # Risque du clip = somme_i p_i (e_i - moyenne(e)), p = softmax des log P_CTC(h_i|x) sur la liste.
    dev=lp_tbv.device; idx=[]; tg=[]; tl=[]; seg=[]; E=[]; W=[]
    for b,hyps,errs,w in groups:
        s0=len(tl)
        for h,e in zip(hyps,errs): idx.append(b); tg.extend(h); tl.append(len(h)); E.append(float(e))
        seg.append((s0,len(tl))); W.append(w)
    if not seg: return lp_tbv.sum()*0, {}
    it=torch.tensor(idx,device=dev)
    nll=F.ctc_loss(lp_tbv[:,it],torch.tensor(tg,device=dev,dtype=torch.long),fl[it],torch.tensor(tl,device=dev,dtype=torch.long),blank=0,reduction='none',zero_infinity=False)
    logp=-nll; Et=torch.tensor(E,device=dev,dtype=logp.dtype)
    loss=logp.new_zeros(()); ee=0.0
    for (s0,s1),w in zip(seg,W):
        p=torch.softmax(logp[s0:s1],0); e=Et[s0:s1]
        loss=loss+w*(p*(e-e.mean())).sum(); ee+=w*float((p.detach()*e).sum())
    return loss/total_w, {'exp_err':ee/sum(W),'finite':bool(torch.isfinite(nll).all())}
