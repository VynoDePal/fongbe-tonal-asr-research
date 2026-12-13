# InterCTC + Self-Conditioned CTC hierarchique pour Wav2Vec2ForCTC a encodeur StableLayerNorm (XLS-R 1B, 48 couches).
# Brouillons caracteres aux couches sc_taps : tete CTC finale partagee appliquee apres la normalisation finale de l'encodeur (partagee),
# reinjection h <- h + Linear(V->D)(softmax), initialisee a zero. Brouillons syllabes sans tons aux couches sc_syl_taps : tete dediee,
# reinjection dediee initialisee a zero. Reinjection nulle sur le remplissage. Au depart, sorties identiques au modele d'origine.
import os, sys, types, unicodedata, torch, torch.nn as nn
from transformers.modeling_outputs import BaseModelOutput
from transformers.masking_utils import create_bidirectional_mask
_OFF=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),'official')

def syl_bases(text):
    if _OFF not in sys.path: sys.path.insert(0,_OFF)
    from syllabify import syllables
    return [unicodedata.normalize('NFC',b) for b,_ in syllables(text or '')]

def _inject(proj,lg,keep,h):
    c=proj(torch.softmax(lg.float(),-1))
    if keep is not None: c=c.masked_fill(~keep,0.0)
    return h+c.to(h.dtype)

def _forward(self, hidden_states, attention_mask=None, output_attentions=False, output_hidden_states=False, return_dict=True):
    head=self._sc_root[0].lm_head; ln=self.layer_norm
    taps=self.sc_taps; staps=self.sc_syl_taps; cond=self.sc_cond; shead=self.sc_syl_head; scond=self.sc_syl_cond
    self.sc_logits=[]; self.sc_syl_logits=[]
    all_h=() if output_hidden_states else None
    all_a=() if output_attentions else None
    keep=None
    if attention_mask is not None:
        keep=attention_mask.bool().unsqueeze(-1)
        hidden_states=hidden_states.masked_fill(~keep,0.0)
    attention_mask=create_bidirectional_mask(config=self.config,inputs_embeds=hidden_states,attention_mask=attention_mask)
    hidden_states=hidden_states+self.pos_conv_embed(hidden_states)
    hidden_states=self.dropout(hidden_states)
    for i,layer in enumerate(self.layers):
        if output_hidden_states: all_h=all_h+(hidden_states,)
        skip=self.training and torch.rand([])<self.config.layerdrop
        if not skip:
            out=layer(hidden_states,attention_mask=attention_mask,output_attentions=output_attentions)
            hidden_states=out[0]
            if output_attentions: all_a=all_a+(out[1],)
        n=i+1
        if n in taps:
            lg=head(ln(hidden_states)); self.sc_logits.append(lg)
            if cond is not None: hidden_states=_inject(cond,lg,keep,hidden_states)
        if n in staps:
            sl=shead(ln(hidden_states)); self.sc_syl_logits.append(sl)
            hidden_states=_inject(scond,sl,keep,hidden_states)
    hidden_states=ln(hidden_states)
    if output_hidden_states: all_h=all_h+(hidden_states,)
    if not return_dict:
        return tuple(v for v in [hidden_states,all_h,all_a] if v is not None)
    return BaseModelOutput(last_hidden_state=hidden_states,hidden_states=all_h,attentions=all_a)

def install(model,taps,syl_taps,n_syl,cond=True):
    enc=model.wav2vec2.encoder
    assert type(enc).__name__=='Wav2Vec2EncoderStableLayerNorm', type(enc).__name__
    L=len(enc.layers)
    taps=tuple(sorted(int(t) for t in taps)); st=tuple(sorted(int(t) for t in syl_taps))
    assert all(1<=t<L for t in taps+st) and not (set(taps)&set(st)), (taps,st)
    h=model.lm_head; D=h.in_features; V=h.out_features; dv=h.weight.device
    enc.sc_taps=taps; enc.sc_syl_taps=st; enc._sc_root=[model]; enc.sc_logits=[]; enc.sc_syl_logits=[]
    enc.sc_cond=None; enc.sc_syl_head=None; enc.sc_syl_cond=None
    if cond and taps:
        enc.sc_cond=nn.Linear(V,D).to(dv); nn.init.zeros_(enc.sc_cond.weight); nn.init.zeros_(enc.sc_cond.bias)
    if st:
        enc.sc_syl_head=nn.Linear(D,int(n_syl)).to(dv)
        enc.sc_syl_cond=nn.Linear(int(n_syl),D).to(dv); nn.init.zeros_(enc.sc_syl_cond.weight); nn.init.zeros_(enc.sc_syl_cond.bias)
    enc.forward=types.MethodType(_forward,enc)
    model.config.sc_taps=list(taps); model.config.sc_cond=bool(cond and taps)
    model.config.sc_syl_taps=list(st); model.config.sc_syl_n=int(n_syl)
    return model

def from_config(model):
    c=model.config
    if getattr(c,'sc_taps',None) is not None or getattr(c,'sc_syl_taps',None):
        install(model,c.sc_taps or [],getattr(c,'sc_syl_taps',[]) or [],getattr(c,'sc_syl_n',2),getattr(c,'sc_cond',True))
    return model
