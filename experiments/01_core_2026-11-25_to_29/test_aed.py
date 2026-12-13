# Tests unitaires CPU du Mini-AED avant tout entrainement.
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='4'
import sys, json, csv, inspect, unicodedata, copy
import torch, torch.nn as nn, torch.nn.functional as F
S='/workspace/zindi'; sys.path.insert(0,S+'/scripts'); sys.path.insert(0,S+'/official')
from aed_lib import MiniAED, SOS, V, PAD, pad_targets, seq_scores, to_ids
torch.manual_seed(0); torch.set_num_threads(4)
FAILS=[]
def check(n,c,info=''):
    print(('OK    ' if c else 'ECHEC ')+n,info,flush=True)
    if not c: FAILS.append(n)
Bm=MiniAED(cross=True).eval(); Am=MiniAED(cross=False).eval()
nB=sum(p.numel() for p in Bm.parameters()); nA=sum(p.numel() for p in Am.parameters())
check('architecture_A_sans_acces_acoustique', not any('.ca.' in n or n.startswith('mem') for n,_ in Am.named_parameters()), 'parametres B=%d A=%d'%(nB,nA))
def rid(n): return torch.randint(1,36,(n,)).tolist()
with torch.no_grad():
    for nm,m in (('A',Am),('B',Bm)):
        mem=torch.randn(1,60,1024); kvs=m.cross_kv(mem)
        ys=torch.randint(1,36,(1,25)); ys[0,0]=SOS; t=12
        ys2=ys.clone(); ys2[0,t]=ys[0,t]%35+1
        l1=m(ys,kvs); l2=m(ys2,kvs)
        bef=(l1[0,:t]-l2[0,:t]).abs().max().item(); aft=(l1[0,t:]-l2[0,t:]).abs().max().item()
        check('absence_de_fuite_causale_'+nm, bef<1e-6 and aft>1e-4, 'avant=%.1e apres=%.1e'%(bef,aft))
    lt=[5,17,11]; lm=[40,73,20]; seqs=[rid(n) for n in lt]; mems=[torch.randn(1,T,1024) for T in lm]; Tm=max(lm)
    Mp=torch.randn(3,Tm,1024)*50; mk=torch.zeros(3,Tm,dtype=torch.bool)
    for j,(mm,T) in enumerate(zip(mems,lm)): Mp[j,:T]=mm[0]; mk[j,:T]=True
    yi,yo=pad_targets(seqs)
    for nm,m in (('A',Am),('B',Bm)):
        g,v=m.token_logprobs(yi,yo,m.cross_kv(Mp),mk[:,None,None,:])
        d=[]; dn=[]
        if m.cross: gn,_=m.token_logprobs(yi,yo,m.cross_kv(Mp),None)
        for j in range(3):
            y1,o1=pad_targets([seqs[j]]); g1,_=m.token_logprobs(y1,o1,m.cross_kv(mems[j]),None); n=lt[j]+1
            d.append((g[j,:n]-g1[0,:n]).abs().max().item())
            if m.cross and lm[j]<Tm: dn.append((gn[j,:n]-g1[0,:n]).abs().max().item())
        sens=(min(dn)>1e-3) if m.cross else True
        check('masques_padding_lot_egal_unitaire_'+nm, max(d)<1e-4 and sens, 'ecart max %.1e ; sans masque memoire %s'%(max(d),['%.1e'%x for x in dn]))
        check('positions_remplies_ignorees_'+nm, bool((g[~v]==0).all()) and int(v.sum())==sum(lt)+3)
    m=Bm; mem=torch.randn(1,80,1024); ss=[rid(n) for n in (3,9,14,1,22,7)]+[[]]
    s1,_=seq_scores(m,m.cross_kv(mem),ss); s2,_=seq_scores(m,m.cross_kv(mem.expand(len(ss),-1,-1).contiguous()),ss)
    check('partage_cles_valeurs_cross_attention', (s1-s2).abs().max().item()<1e-4, 'ecart max %.1e'%(s1-s2).abs().max().item())
    for nm,m in (('A',Am),('B',Bm)):
        kvs=m.cross_kv(mem); q=rid(15); tf=seq_scores(m,kvs,[q])[0].item(); tot=0.0; pre=[SOS]
        for tg in q+[SOS]:
            lp=torch.log_softmax(m(torch.tensor([pre]),kvs)[0,-1].float(),-1); tot+=lp[tg].item(); pre.append(tg)
        check('teacher_forcing_egal_calcul_pas_a_pas_'+nm, abs(tf-tot)<1e-4, 'ecart %.1e'%abs(tf-tot))
    m=Bm; kv=m.cross_kv(Mp); lg=m(yi,kv,mk[:,None,None,:]); ce=F.cross_entropy(lg.reshape(-1,V),yo.reshape(-1),ignore_index=-100)
    g,v=m.token_logprobs(yi,yo,kv,mk[:,None,None,:])
    check('perte_entrainement_egale_score_sequence', abs(ce.item()+(g.sum()/v.sum()).item())<1e-5)
    e1=seq_scores(Bm,Bm.cross_kv(mem),ss)[0]; e2=seq_scores(Bm,Bm.cross_kv(mem),ss)[0]
    Bm.train(); t1=seq_scores(Bm,Bm.cross_kv(mem),ss)[0]; t2=seq_scores(Bm,Bm.cross_kv(mem),ss)[0]; Bm.eval()
    check('dropout_inactif_en_evaluation', bool((e1==e2).all()) and not bool((t1==t2).all()))
    check('hypothese_vide_scoree', bool(torch.isfinite(e1[-1])))
    for nm,m,exp in (('A',Am,25),('B',Bm,42)):
        q8=torch.ao.quantization.quantize_dynamic(copy.deepcopy(m),{nn.Linear},dtype=torch.qint8)
        nq=sum(1 for x in q8.modules() if type(x).__name__=='Linear' and 'quantized' in type(x).__module__)
        a8=seq_scores(q8,q8.cross_kv(mem),ss)[0]; af=seq_scores(m,m.cross_kv(mem),ss)[0]
        check('export_int8_'+nm, nq==exp and bool(torch.isfinite(a8).all()), '%d couches INT8, ecart max %.3f nat (poids aleatoires)'%(nq,(a8-af).abs().max().item()))
from transformers.models.wav2vec2_bert import modeling_wav2vec2_bert as MWB
check('encodeur_accepte_mask_time_indices','mask_time_indices' in inspect.signature(MWB.Wav2Vec2BertModel.forward).parameters)
from syllabify import tonal_target
voc=json.load(open(S+'/scripts/vocab_b1.json'))['symbols']; sym2id={s:i for i,s in enumerate(voc)}
check('vocabulaire', len(voc)==36 and voc[0]=='<blank>' and SOS==len(voc) and V==37)
comb=[s for s in voc if len(s)==1 and unicodedata.combining(s)]
rows=lambda f: list(csv.DictReader(open(f'{S}/data/{f}.csv',encoding='utf-8-sig')))
tx=[r['transcription'] or '' for r in rows('Train_reliable')+rows('Train_religious')]
lost=0; nchar=0
for t in tx:
    tt=tonal_target(t); ids=to_ids(tt,sym2id); nchar+=len(tt); lost+=len(tt)-len(ids)
print('INFO symboles de ton combinants',len(comb),'; caracteres hors vocabulaire perdus',lost,'sur',nchar,flush=True)
print('TEST_OK' if not FAILS else 'TEST_KO '+' '.join(FAILS),flush=True)
