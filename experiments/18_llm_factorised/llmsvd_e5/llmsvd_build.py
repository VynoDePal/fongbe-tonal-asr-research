# Factorisation d'omniASR LLM 300M v2 sur les vrais poids. 1) verification de la reimplementation (encodeur ctc_model.py + decodeur
# llmsvd_model.py) contre la perte fairseq2 ; 2) degats en entropie croisee (vocabulaire d'origine) : 12 -> 6 couches, SVD rho,
# trames x2 ; 3) vocabulaire de syllabes tonales (syllabify officiel) et modele initial factorise, sauvegarde init.pt.
import os,sys,json,math,time,csv,argparse,collections,unicodedata,wave
import numpy as np,torch,torch.nn as nn,torch.nn.functional as F
S='/workspace/zindi'; sys.path.insert(0,S+'/scripts'); sys.path.insert(0,S+'/official')
from ctc_model import CTCModel
import llmsvd_model as LM
from syllabify import syllabify
torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
ap=argparse.ArgumentParser()
ap.add_argument('--ref',required=True); ap.add_argument('--out',required=True); ap.add_argument('--report',required=True)
ap.add_argument('--keep',default='0,2,4,6,9,11'); ap.add_argument('--rho',type=float,default=0.2); ap.add_argument('--stack',type=int,default=2)
ap.add_argument('--extra-labels',default=''); ap.add_argument('--extra-csv',default='')
a=ap.parse_args()
def log(*x): print(time.strftime('%H:%M:%S'),*x,flush=True)
assert not os.path.exists(a.out) and not os.path.exists(a.out+'.tmp'), a.out
dev=torch.device('cuda')
ck=torch.load(S+'/model/omniASR-LLM-300M-v2.pt',map_location='cpu',weights_only=False,mmap=True); sd=ck['model']
REF=json.load(open(a.ref,encoding='utf-8'))
FF=int(sd['llama_decoder.layers.0.ffn.gate_proj.weight'].shape[0]); NLAY=len({k.split('.')[2] for k in sd if k.startswith('llama_decoder.layers.')})
BOS,EOS,UNKO=REF['bos'],REF['eos'],REF['unk']
LID=REF['lid_marker'] if REF['lid_marker'] is not None else sd['text_frontend.weight'].shape[0]-1
LANG=REF['fon_idx']
if LANG is None: log('LANGUE_FON_INTROUVABLE'); sys.exit(4)
REP=dict(info={k:REF[k] for k in REF if k!='items'},ff=FF,couches=NLAY)
def read(p):
    with wave.open(S+'/data/'+p,'rb') as w:
        sr=w.getframerate(); ch=w.getnchannels(); x=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype(np.float32)/32768.0
    assert sr==16000, sr
    if ch>1: x=x.reshape(-1,ch).mean(1)
    x=torch.from_numpy(x.copy()); return F.layer_norm(x,x.shape)
enc=CTCModel(2,drop=0.0,mask_prob=0.0); enc.load_meta(sd); enc.head=nn.Identity(); enc=enc.to(dev).eval()
FE=[]
with torch.no_grad():
    for it in REF['items']:
        w=read(it['path']).to(dev); h,fl=enc(w[None],torch.tensor([w.shape[0]],device=dev)); FE.append((h[:,:int(fl[0])].clone(),it))
log('ENC clips',len(FE),'trames/s %.2f'%(sum(h.shape[1] for h,_ in FE)/sum(it['dur'] for _,it in FE)))
try:
    from fairseq2.data.tokenizers.hub import load_tokenizer
    TOK=load_tokenizer('omniASR_tokenizer_written_v2'); TENC=TOK.create_encoder(); TDEC=TOK.create_decoder()
except Exception as e:
    log('TOKENIZER_KO',type(e).__name__,e); sys.exit(5)
def tenc(t):
    ids=TENC(t).tolist()
    while ids and ids[0]==BOS: ids=ids[1:]
    while ids and ids[-1]==EOS: ids=ids[:-1]
    return ids
def tdec(ids):
    try: return str(TDEC(torch.tensor(ids,dtype=torch.long)))[:200]
    except Exception as e: return 'DECODE_KO '+type(e).__name__
def rank_of(m,n,rho): return int(round(rho*m*n/(m+n)))
SVDC={}
def setw(mod,W,key):
    if isinstance(mod,nn.Linear): mod.weight.data.copy_(W.float()); return None
    r=mod.A.weight.shape[0]; kk=(key,r)
    if kk not in SVDC:
        U,Sv,Vh=torch.linalg.svd(W.to(dev).float(),full_matrices=False); q=Sv[:r].sqrt()
        SVDC[kk]=((q[:,None]*Vh[:r]).cpu(),(U[:,:r]*q[None]).cpu(),float((Sv[:r]**2).sum()/(Sv**2).sum()))
        del U,Sv,Vh
    A,B,e=SVDC[kk]; mod.A.weight.data.copy_(A); mod.B.weight.data.copy_(B); return e
NAMES=[('q','self_attn.q_proj'),('k','self_attn.k_proj'),('v','self_attn.v_proj'),('o','self_attn.output_proj'),('gate','ffn.gate_proj'),('inner','ffn.inner_proj'),('out','ffn.output_proj')]
def build(keep,rho,stack,emb=None,out=None):
    rdd=rank_of(LM.D,LM.D,rho) if rho<1 else 0; rdf=rank_of(LM.D,FF,rho) if rho<1 else 0
    E=sd['text_frontend.weight'] if emb is None else emb; O=sd['final_proj.weight'] if out is None else out
    dec=LM.LLMDec(len(keep),rdd,rdf,E.shape[0],O.shape[0],stack,ff=FF); en=[]
    with torch.no_grad():
        W=sd['encoder_proj.weight'].float(); dec.proj.weight.copy_(torch.cat([W/stack]*stack,1)); dec.proj.bias.copy_(sd['encoder_proj.bias'])
        dec.prefix[0].copy_(sd['text_frontend.weight'][LID]); dec.prefix[1].copy_(sd['lang_embeddings.weight'][LANG])
        dec.emb.weight.copy_(E); dec.out.weight.copy_(O); dec.norm.weight.copy_(sd['llama_decoder.layer_norm.weight'])
        for j,li in enumerate(keep):
            L=dec.layers[j]; p='llama_decoder.layers.%d.'%li
            L.n1.weight.copy_(sd[p+'self_attn_layer_norm.weight']); L.n2.weight.copy_(sd[p+'ffn_layer_norm.weight'])
            for n,k in NAMES:
                e=setw(getattr(L,n),sd[p+k+'.weight'],p+k)
                if e is not None: en.append(e)
    return dec.to(dev).eval(),(sum(en)/len(en) if en else 1.0),rdd,rdf
def ce(dec):
    cl=[]; sa=0.0; na=0
    with torch.no_grad():
        for h,it in FE:
            lg,tg=dec.tf(h,[h.shape[1]],[it['ids']],BOS,EOS); l=F.cross_entropy(lg.float(),tg,reduction='none'); n=len(it['ids'])
            s_all=float(l.sum()); s_tok=float(l[:n].sum()); sa+=s_all; na+=n+1
            cl.append(dict(ref=it['loss'],a1=s_all/(n+1),a0=s_all/n,t0=s_tok/n))
    return sa/na,cl
def demo(dec,k=2):
    out=[]
    for h,it in FE[:k]:
        o=dec.greedy(h,h.shape[1],BOS,EOS,2*len(it['ids'])+10); out.append(dict(ref=it['text'][:200],hyp=tdec(o)))
    return out
keep=[int(x) for x in a.keep.split(',')]
m,_,_,_=build(list(range(NLAY)),1.0,1); c,cl=ce(m)
d={f:sum(abs(x['ref']-x[f]) for x in cl)/len(cl) for f in ('a1','a0','t0')}; best=min(d,key=d.get)
log('VERIF ecart_moyen_par_formule',json.dumps({k:round(v,5) for k,v in d.items()}),'meilleure',best,'exemples',json.dumps([[round(x['ref'],4),round(x[best],4)] for x in cl[:4]]))
REP['verification']=dict(ecarts=d,formule=best,ce_par_jeton=c)
REP['variantes']={}; g=demo(m); REP['variantes']['L12_complet']=dict(ce=c,glouton=g)
log('VARIANTE L12_complet ce_par_jeton %.4f'%c); log('GLOUTON L12_complet',json.dumps(g,ensure_ascii=False))
del m; torch.cuda.empty_cache()
if d[best]>0.05: log('IMPL_KO ecart',d[best]); json.dump(REP,open(a.report,'w'),ensure_ascii=False,indent=1); sys.exit(3)
for name,rho,stack in (('L6_complet',1.0,1),('L6_rho%g'%a.rho,a.rho,1),('L6_rho%g_x%d'%(a.rho,a.stack),a.rho,a.stack)):
    m,en,rdd,rdf=build(keep,rho,stack); c,_=ce(m); g=demo(m)
    REP['variantes'][name]=dict(ce=c,energie_svd=en,rangs=[rdd,rdf],glouton=g)
    log('VARIANTE',name,'ce_par_jeton %.4f'%c,'energie_svd_moyenne %.4f'%en,'rangs',rdd,rdf); log('GLOUTON',name,json.dumps(g,ensure_ascii=False))
    del m; torch.cuda.empty_cache()
def rows(f): return list(csv.DictReader(open(S+'/data/'+f+'.csv',encoding='utf-8-sig')))
texts=[r['transcription'] for r in rows('Train_reliable') if r['recommended_validation']!='1']+[r['transcription'] for r in rows('Train_religious') if r['book']!='JDG']
if a.extra_labels:
    LAB={r['id']:r['transcription'] for r in csv.DictReader(open(a.extra_labels,encoding='utf-8'))}
    texts+=[LAB[r['id']] for r in rows('Train_uncertain') if r['id'] in LAB]
if a.extra_csv: texts+=[r['transcription'] for r in csv.DictReader(open(a.extra_csv,encoding='utf-8'))]
C=collections.Counter(u for t in texts for u in syllabify(t or '').split())
units=[u for u,_ in C.most_common()]; VOC=['<pad>','<bos>','<eos>','<unk>']+units; V={u:i for i,u in enumerate(VOC)}
bad=[u for u in units if syllabify(LM.unit_text(u))!=u]; badocc=sum(C[u] for u in bad)/max(1,sum(C.values()))
val=[r['transcription'] for r in rows('Train_reliable') if r['recommended_validation']=='1']+[r['transcription'] for r in rows('Train_religious') if r['book']=='JDG']
vu=[u for t in val for u in syllabify(t or '').split()]; vunk=sum(1 for u in vu if u not in V)/max(1,len(vu))
log('VOCAB textes',len(texts),'syllabes',len(units),'vues>=100',sum(1 for u in units if C[u]>=100),'vues==1',sum(1 for u in units if C[u]==1),'part_inconnues_validation %.5f'%vunk)
log('ALLER_RETOUR syllabes_mal_reconstruites',len(bad),'part_occurrences %.6f'%badocc,'exemples',bad[:8])
REP['vocab']=dict(taille=len(VOC),inconnues_validation=vunk,aller_retour_ko=len(bad),aller_retour_ko_occ=badocc)
TF=sd['text_frontend.weight'].float(); FP=sd['final_proj.weight'].float()
E=torch.zeros(len(VOC),LM.D); O=torch.zeros(len(VOC),LM.D)
E[1]=TF[BOS]; E[2]=TF[EOS]; E[3]=TF[UNKO]; O[2]=FP[EOS]; O[3]=FP[UNKO]
for i,u in enumerate(units,4):
    ids=tenc(LM.unit_text(u)) or [UNKO]; E[i]=TF[ids].mean(0); O[i]=FP[ids].mean(0)
m,en,rdd,rdf=build(keep,a.rho,a.stack,E,O)
sl=0.0; sn=0
with torch.no_grad():
    for h,it in FE:
        ids=[V.get(u,3) for u in syllabify(it['text']).split()]
        lg,tg=m.tf(h,[h.shape[1]],[ids],1,2); sl+=float(F.cross_entropy(lg.float(),tg,reduction='sum')); sn+=len(ids)+1
np_=lambda mod: sum(p.numel() for p in mod.parameters())
nlin=sum(x.weight.numel() for x in m.modules() if isinstance(x,nn.Linear)); nencl=sum(x.weight.numel() for x in enc.modules() if isinstance(x,nn.Linear))
int8=(nlin+nencl)+4*(np_(m)-nlin+np_(enc)-nencl)
log('INIT ce_syllabes_par_jeton %.4f'%(sl/sn),'energie_svd %.4f'%en,'rangs',rdd,rdf,'parametres_decodeur %.1fM encodeur %.1fM'%(np_(m)/1e6,np_(enc)/1e6))
log('TAILLE estimation_int8 %.1f Mo'%(int8/1e6))
REP['init']=dict(ce_syllabes=sl/sn,energie_svd=en,rangs=[rdd,rdf],param_dec=np_(m),param_enc=np_(enc),taille_int8_estimee=int8)
cfg=dict(keep=keep,rho=a.rho,stack=a.stack,rdd=rdd,rdf=rdf,ff=FF,nemb=len(VOC),nout=len(VOC),bos=1,eos=2,unk=3,source='omniASR-LLM-300M-v2 sha 703105f3')
torch.save(dict(enc={k:v.detach().cpu() for k,v in enc.state_dict().items() if not k.startswith('head.')},dec={k:v.detach().cpu() for k,v in m.state_dict().items()},vocab=VOC,config=cfg,counts=dict(C)),a.out+'.tmp')
os.replace(a.out+'.tmp',a.out)
json.dump(REP,open(a.report,'w'),ensure_ascii=False,indent=1)
log('SAUVE',a.out,'%.2f Go'%(os.path.getsize(a.out)/1e9))
