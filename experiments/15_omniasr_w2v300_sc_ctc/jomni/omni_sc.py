# InterCTC + Self-Conditioned CTC hierarchique pour le modele Omni 300M (ctc_model.CTCModel, 24 couches).
# Brouillons caracteres aux couches taps : tete finale partagee (char_head='shared') ou tete dediee neuve (char_head='dedicated'),
# appliquee apres la normalisation finale, reinjection Linear(V->D)(softmax) initialisee a zero. Brouillons syllabes sans tons aux couches
# syl_taps : tete dediee, reinjection dediee initialisee a zero. Reinjection nulle sur le remplissage. Au depart, sorties identiques a CTCModel.
import os, sys, unicodedata, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from ctc_model import CTCModel, frame_lengths
_OFF=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),'official')

def syl_bases(text):
    if _OFF not in sys.path: sys.path.insert(0,_OFF)
    from syllabify import syllables
    return [unicodedata.normalize('NFC',b) for b,_ in syllables(text or '')]

class OmniSC(CTCModel):
    def __init__(s,vocab,n_syl,taps=(8,16),syl_taps=(4,12,20),char_head='shared',cond=True,**kw):
        super().__init__(vocab,**kw)
        L=len(s.layers); D=s.head.in_features
        s.taps=tuple(sorted(int(t) for t in taps)); s.syl_taps=tuple(sorted(int(t) for t in syl_taps))
        assert all(1<=t<L for t in s.taps+s.syl_taps) and not (set(s.taps)&set(s.syl_taps)), (s.taps,s.syl_taps)
        assert char_head in ('shared','dedicated')
        s.char_head=nn.Linear(D,vocab) if char_head=='dedicated' else None
        s.sc_cond=None
        if cond and s.taps:
            s.sc_cond=nn.Linear(vocab,D); nn.init.zeros_(s.sc_cond.weight); nn.init.zeros_(s.sc_cond.bias)
        s.syl_head=nn.Linear(D,int(n_syl)); s.syl_cond=nn.Linear(int(n_syl),D)
        nn.init.zeros_(s.syl_cond.weight); nn.init.zeros_(s.syl_cond.bias)
        s.sc_logits=[]; s.syl_logits=[]
    @staticmethod
    def _inject(proj,lg,valid,x):
        c=proj(torch.softmax(lg.float(),-1)).masked_fill(~valid[...,None],0.0)
        return x+c.to(x.dtype)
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
        s.sc_logits=[]; s.syl_logits=[]
        ch=s.char_head if s.char_head is not None else s.head
        for i,l in enumerate(s.layers):
            x=checkpoint(l,x,mask,use_reentrant=False) if (s.ckpt_layers and s.training) else l(x,mask)
            n=i+1
            if n in s.taps:
                lg=ch(s.fln(x)); s.sc_logits.append(lg)
                if s.sc_cond is not None: x=s._inject(s.sc_cond,lg,valid,x)
            if n in s.syl_taps:
                sl=s.syl_head(s.fln(x)); s.syl_logits.append(sl)
                x=s._inject(s.syl_cond,sl,valid,x)
        return s.head(s.fln(x)),fl
