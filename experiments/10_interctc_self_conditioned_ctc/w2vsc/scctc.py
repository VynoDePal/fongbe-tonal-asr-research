# InterCTC (Lee & Watanabe 2021) + Self-Conditioned CTC (Nozaki & Komatsu 2021) pour Wav2Vec2BertForCTC (transformers 5.x).
# Aux couches sc_taps (numerotees de 1 a 24) : logits intermediaires par la tete CTC finale partagee (aucun parametre ajoute),
# reinjection h <- h + Linear(V->D)(softmax(logits)), projection partagee initialisee a zero (modele identique au depart),
# nulle sur les trames de remplissage. Calcul entre les couches : compatible avec le gradient checkpointing et l'INT8 dynamique.
import types, torch, torch.nn as nn
from transformers.modeling_outputs import BaseModelOutput

def _forward(self, hidden_states, attention_mask=None, output_attentions=False, output_hidden_states=False, return_dict=True):
    taps=self.sc_taps; head=self._sc_root[0].lm_head; cond=self.sc_cond
    self.sc_logits=[]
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
    if output_hidden_states: all_h=all_h+(hidden_states,)
    if not return_dict:
        return tuple(v for v in [hidden_states,all_h,all_a] if v is not None)
    return BaseModelOutput(last_hidden_state=hidden_states,hidden_states=all_h,attentions=all_a)

def install(model,taps,cond=True):
    enc=model.wav2vec2_bert.encoder
    taps=tuple(sorted(int(t) for t in taps))
    assert all(1<=t<len(enc.layers) for t in taps), taps
    enc.sc_taps=taps; enc._sc_root=[model]; enc.sc_logits=[]
    if cond and taps:
        h=model.lm_head; enc.sc_cond=nn.Linear(h.out_features,h.in_features)
        nn.init.zeros_(enc.sc_cond.weight); nn.init.zeros_(enc.sc_cond.bias)
        enc.sc_cond.to(h.weight.device)
    else:
        enc.sc_cond=None
    enc.forward=types.MethodType(_forward,enc)
    model.config.sc_taps=list(taps); model.config.sc_cond=bool(cond and taps)
    return model

def from_config(model):
    taps=getattr(model.config,'sc_taps',None)
    if taps: install(model,taps,getattr(model.config,'sc_cond',True))
    return model
