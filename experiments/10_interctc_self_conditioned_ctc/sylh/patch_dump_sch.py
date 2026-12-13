# Cree dump_val_logprobs_sch.py (checkpoints scctc_h) a partir de dump_val_logprobs_sc.py.
S='/workspace/zindi/scripts/'
t=open(S+'dump_val_logprobs_sc.py',encoding='utf-8').read()
for x,y in (("import scctc\n","import scctc\nimport scctc_h\n"),("scctc.from_config(m)","scctc_h.from_config(m)")):
    assert t.count(x)==1,x; t=t.replace(x,y)
open(S+'dump_val_logprobs_sch.py','x',encoding='utf-8').write(t); print('PATCH_DUMP_SCH_OK')
