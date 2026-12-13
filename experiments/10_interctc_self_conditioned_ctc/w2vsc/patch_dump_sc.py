# Cree dump_val_logprobs_sc.py (log-probabilites de validation d'un checkpoint SC-CTC) a partir de dump_val_logprobs_w2v.py.
S='/workspace/zindi/scripts/'
t=open(S+'dump_val_logprobs_w2v.py',encoding='utf-8').read()
a="cfg=Wav2Vec2BertConfig.from_dict(ck['config']); m=Wav2Vec2BertForCTC(cfg); m.load_state_dict(ck['model'])"
assert t.count(a)==1
t=t.replace(a,"cfg=Wav2Vec2BertConfig.from_dict(ck['config']); m=Wav2Vec2BertForCTC(cfg); scctc.from_config(m); assert getattr(cfg,'sc_taps',None); m.load_state_dict(ck['model'])")
t="# Copie de dump_val_logprobs_w2v.py pour les checkpoints InterCTC + Self-Conditioned CTC (scctc.py).\nimport sys\nsys.path.append('/workspace/zindi/scripts')\nimport scctc\n"+t
open(S+'dump_val_logprobs_sc.py','x',encoding='utf-8').write(t); print('PATCH_DUMP_OK')
