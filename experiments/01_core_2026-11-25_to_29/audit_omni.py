# Audit technique du checkpoint OmniASR-CTC-300M-v2 B1U (lecture seule, aucun entrainement, aucune sauvegarde de poids).
import sys, os, json, csv, math, collections, pickle
import numpy as np, torch, torch.nn.functional as F, soundfile as sf
S='/workspace/zindi'; sys.path.insert(0,S+'/scripts'); sys.path.insert(0,S+'/official')
from ctc_model import CTCModel
from syllabify import tonal_target, syllabify
from score import tokens
import mwer_lib as ML
out=sys.argv[1]; R={}
R['candidats']={}
for n in ('b1','b1u','kd'):
    ck=torch.load(S+'/runs/'+n+'/best.pt',map_location='cpu',weights_only=False); a=ck.get('args') or {}
    R['candidats'][n]=dict(pas=ck.get('step'),general=ck.get('general'),religieux=ck.get('religious'),arch=ck.get('arch') or {},init=a.get('init'),donnees_incertaines=a.get('extra_ids'),steps=a.get('steps'))
    del ck
ck=torch.load(S+'/runs/b1u/best.pt',map_location='cpu',weights_only=False); voc=ck['vocab']; arch=ck.get('arch') or {}
R['args_b1u']=ck.get('args')
vb=json.load(open(S+'/scripts/vocab_b1.json',encoding='utf-8'))['symbols']
vi=json.load(open(S+'/system_b1u_full/vocab.json',encoding='utf-8'))
vw=torch.load(S+'/runs/w2v/best.pt',map_location='cpu',weights_only=False)['vocab']
R['vocabulaire']=dict(taille=len(voc),symboles=voc,identique_vocab_b1=voc==vb,identique_int8_b1u_full=voc==vi,identique_w2v=voc==vw,blank_id=0,blank_symbole=voc[0],espace_id=voc.index(' '))
R['kenlm_systemes']={s:json.load(open(S+'/'+s+'/lm.json')) for s in ('system_b1u_lm','system_b1u_full') if os.path.exists(S+'/'+s+'/lm.json')}
R['kenlm_systemes']['system_combo_full']=json.load(open(S+'/system_combo_full/combo.json'))
m=CTCModel(len(voc),drop=0.0,mask_prob=0.0,**arch); m.load_state_dict(ck['model']); del ck
R['modele']=dict(parametres_M=round(sum(p.numel() for p in m.parameters())/1e6,1),tete=list(m.head.weight.shape),couches=len(m.layers),dim=m.layers[0].dim)
sym=set(voc); oov=collections.Counter(); n=0; same=0; marks=collections.Counter()
for f in ('Train_reliable','Train_religious'):
    for r in csv.DictReader(open(S+'/data/'+f+'.csv',encoding='utf-8-sig')):
        ref=r['transcription'] or ''; t=tonal_target(ref); n+=1
        for c in t:
            if c not in sym: oov[c]+=1
        for c in set(t):
            if 0x300<=ord(c)<=0x36f: marks['U+%04X'%ord(c)]+=1
        if syllabify(''.join(c for c in t if c in sym))==syllabify(ref): same+=1
R['diacritiques']=dict(transcriptions=n,caracteres_hors_vocab=dict(oov.most_common(10)),transcriptions_par_marque_tonale=dict(marks),aller_retour_vocab_syllabes_identique_pct=round(100*same/n,4))
fr={}
for name,p in (('b1u','lm/val_logprobs.pkl'),('w2v','lm/val_logprobs_w2v.pkl')):
    D=pickle.load(open(S+'/'+p,'rb')); q=np.array([x['lp'].shape[0]/x['dur'] for x in D['items'] if x['dur']>0])
    fr[name]=dict(trames_par_seconde_moy=round(float(q.mean()),3),min=round(float(q.min()),3),max=round(float(q.max()),3))
    if name=='b1u': VAL={x['id']:x for x in D['items']}
    del D
R['cadence_trames']=fr
m=m.cuda().eval()
rows=list(csv.DictReader(open(S+'/val_check.csv',encoding='utf-8-sig')))[:4]
ws=[]
for r in rows:
    w,sr=sf.read(S+'/data/'+r['audio_path'],dtype='float32')
    if w.ndim>1: w=w.mean(1)
    w=torch.from_numpy(w); ws.append((w-w.mean())/(w.std()+1e-7))
L=torch.tensor([len(w) for w in ws]); Wt=torch.zeros(len(ws),int(L.max()))
for j,w in enumerate(ws): Wt[j,:len(w)]=w
lg,fl=m(Wt.cuda(),L.cuda()); lgf=lg.float(); lp=F.log_softmax(lgf,-1).transpose(0,1)
gen=torch.Generator(device='cuda'); gen.manual_seed(0); groups=[]; tw=0.0; nh=[]; cmp=[]
for b,r in enumerate(rows):
    rt=tokens(r['transcription'],False); w=math.sqrt(len(rt)); tw+=w
    hy,nd,gr=ML.nbest_sample(lgf[b,:int(fl[b])].detach(),48,16,1.0,gen)
    errs=np.array([ML.zindi_err(rt,ML.ids2text(h,voc)) for h in hy]); nh.append(len(hy))
    if len(hy)>=2 and errs.max()>errs.min(): groups.append((b,hy,errs,w))
    v=VAL.get(r['id'])
    if v is not None:
        a1=lgf[b,:int(fl[b])].argmax(-1).cpu().numpy(); a2=v['lp'].argmax(-1)
        cmp.append(dict(id=r['id'],trames_lot=int(fl[b]),trames_seul=int(len(a2)),accord_argmax=round(float((a1[:len(a2)]==a2[:len(a1)]).mean()),4)))
loss,st=ML.mwer_loss(lp,fl,groups,tw)
gl=torch.autograd.grad(loss,lgf,retain_graph=True)[0]; gh=torch.autograd.grad(loss,m.head.weight)[0]
pad=[bool(gl[b,int(fl[b]):].abs().max()==0) for b in range(len(rows)) if int(fl[b])<gl.shape[1]]
R['differentiabilite']=dict(perte_mwer=float(loss),hypotheses_par_clip=nh,clips_avec_signal=len(groups),gradient_logits_fini=bool(torch.isfinite(gl).all()),norme_gradient_logits=float(gl.norm()),norme_gradient_tete=float(gh.norm()),trames_de_remplissage_sans_gradient=pad,lot_vs_clip_seul=cmp,perte_finie=st.get('finite'))
json.dump(R,open(out,'w'),ensure_ascii=False,indent=1)
print(json.dumps({k:v for k,v in R.items() if k!='args_b1u'},ensure_ascii=False)[:6000])
print('FIN_AUDIT')
