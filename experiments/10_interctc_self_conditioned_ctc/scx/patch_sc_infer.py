# Copies SC-CTC des scripts d'export et d'inference (les originaux ne sont pas modifies) :
# export_w2v_sc.py, infer_w2v_sc.py (chargement INT8 avec la couche de reinjection), infer_selx_sc.py (mode de selection 'beam'),
# run_test_xsel_sc.sh (transcription du test avec infer_selx_sc.py).
S='/workspace/zindi/scripts/'
def mk(src,dst,reps,head):
    t=open(S+src,encoding='utf-8').read()
    for a,b in reps:
        assert t.count(a)==1,(src,a); t=t.replace(a,b)
    if head:
        if t.startswith('#!'):
            i=t.index('\n')+1; t=t[:i]+head+t[i:]
        else: t=head+t
    open(S+dst,'x',encoding='utf-8').write(t)
mk('export_w2v.py','export_w2v_sc.py',[
 ("from infer_w2v import swap_pointwise\n","from infer_w2v import swap_pointwise\nimport scctc\n"),
 ("m=Wav2Vec2BertForCTC(cfg); m.load_state_dict(ck['model'])","m=Wav2Vec2BertForCTC(cfg); scctc.from_config(m); assert getattr(cfg,'sc_taps',None); m.load_state_dict(ck['model'])")],
 '# Copie de export_w2v.py pour les checkpoints InterCTC + Self-Conditioned CTC (scctc.py).\n')
mk('infer_w2v.py','infer_w2v_sc.py',[
 ("import numpy as np, torch, torch.nn as nn\n","import numpy as np, torch, torch.nn as nn\nsys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))\nimport scctc\n"),
 ("m=Wav2Vec2BertForCTC(cfg); swap_pointwise(m)","m=Wav2Vec2BertForCTC(cfg); scctc.from_config(m); assert getattr(cfg,'sc_taps',None); swap_pointwise(m)")],
 '# Copie de infer_w2v.py : modele w2v-BERT avec InterCTC + Self-Conditioned CTC (couche de reinjection INT8).\n')
mk('infer_selx.py','infer_selx_sc.py',[
 ("import infer_w2v as W\n","import infer_w2v_sc as W\n"),
 ("                    PEND.append((ri,len(pieces)-1,s0,texts,base))","                    if sel.get('mode')=='beam': base=[float(v) for v in comb]\n                    PEND.append((ri,len(pieces)-1,s0,texts,base))")],
 "# Copie de infer_selx.py : modele SC-CTC (infer_w2v_sc) et mode 'beam' (score du faisceau KenLM + lam x XLS-R).\n")
mk('run_test_xsel.sh','run_test_xsel_sc.sh',[("scripts/infer_selx.py","scripts/infer_selx_sc.py")],'# Copie de run_test_xsel.sh avec infer_selx_sc.py.\n')
print('PATCH_SC_INFER_OK')
