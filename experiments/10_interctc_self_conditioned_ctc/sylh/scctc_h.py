# InterCTC + Self-Conditioned CTC hierarchique pour Wav2Vec2BertForCTC : branche caracteres de scctc.py (couches sc_taps, tete CTC
# partagee, reinjection partagee) + branche syllabes sans tons (couches sc_syl_taps, tete syllabique dediee, reinjection dediee
# initialisee a zero, nulle sur le remplissage). Au depart, sorties identiques au modele scctc charge.
import os, sys, types, unicodedata, torch, torch.nn as nn
from transformers.modeling_outputs import BaseModelOutput
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scctc
_OFF=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),'official')

def syl_bases(text):
    if _OFF not in sys.path: sys.path.insert(0,_OFF)
    from syllabify import syllables
    return [unicodedata.normalize('NFC',b) for b,_ in syllables(text or '')]

def _forward(self, hidden_states, attention_mask=None, output_attentions=False, output_hidden_states=False, return_dict=True):
    taps=self.sc_taps; staps=self.sc_syl_taps; head=self._sc_root[0].lm_head; cond=self.sc_cond
    shead=self.sc_syl_head; scond=self.sc_syl_cond
    self.sc_logits=[]; self.sc_syl_logits=[]
    all_h=() if output_hidden_states else None
    all_a=() if output_attentions else None
    conv_mask=attention_mask; keep=None
    if attention_mask is not None:
        keep=attention_mask.bool().unsqueeze(-1)
        hidden_states=hidden_states.masked_fill(~keep,0.0)
        attention_mask=1.0-attention_mask[:,None,None,:].to(dtype=hidden_states.dtype)
        attention_mask=attention_mask*torch.finfo(hidden_states.dtype).min
        attention_mask=attention_mask.expand(attention_mask.shape[0],1,attention_mask.shape[-1],attention_mask.shape[-1])
    hidden_states=self.dropout(hidden_states)
    rel=self.embed_positions(hidden_states) if self.embed_positions is not None else None
    for i,layer in enumerate(self.layers):
        if output_hidden_states: all_h=all_h+(hidden_states,)
        p=torch.rand([])
        if not (self.training and p<self.config.layerdrop):
            out=layer(hidden_states,attention_mask=attention_mask,relative_position_embeddings=rel,output_attentions=output_attentions,conv_attention_mask=conv_mask)
            hidden_states=out[0]
            if output_attentions: all_a=all_a+(out[1],)
        if i+1 in taps:
            lg=head(hidden_states); self.sc_logits.append(lg)
            if cond is not None:
                c=cond(torch.softmax(lg.float(),-1))
                if keep is not None: c=c.masked_fill(~keep,0.0)
                hidden_states=hidden_states+c.to(hidden_states.dtype)
        if i+1 in staps:
            sl=shead(hidden_states); self.sc_syl_logits.append(sl)
            c=scond(torch.softmax(sl.float(),-1))
            if keep is not None: c=c.masked_fill(~keep,0.0)
            hidden_states=hidden_states+c.to(hidden_states.dtype)
    if output_hidden_states: all_h=all_h+(hidden_states,)
    if not return_dict:
        return tuple(v for v in [hidden_states,all_h,all_a] if v is not None)
    return BaseModelOutput(last_hidden_state=hidden_states,hidden_states=all_h,attentions=all_a)

def install(model,taps,syl_taps,n_syl):
    scctc.install(model,taps,True)
    enc=model.wav2vec2_bert.encoder
    st=tuple(sorted(int(t) for t in syl_taps))
    assert st and all(1<=t<len(enc.layers) for t in st), st
    h=model.lm_head; D=h.in_features; dv=h.weight.device
    enc.sc_syl_taps=st; enc.sc_syl_logits=[]
    enc.sc_syl_head=nn.Linear(D,int(n_syl)).to(dv)
    enc.sc_syl_cond=nn.Linear(int(n_syl),D).to(dv)
    nn.init.zeros_(enc.sc_syl_cond.weight); nn.init.zeros_(enc.sc_syl_cond.bias)
    enc.forward=types.MethodType(_forward,enc)
    model.config.sc_syl_taps=list(st); model.config.sc_syl_n=int(n_syl)
    return model

def from_config(model):
    st=getattr(model.config,'sc_syl_taps',None)
    if st: return install(model,model.config.sc_taps,st,model.config.sc_syl_n)
    return scctc.from_config(model)
