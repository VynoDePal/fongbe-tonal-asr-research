# Pourquoi la meilleure transcription est dans le N-best de w2v-BERT sans etre choisie (analyse CPU, aucun entrainement).
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import sys, pickle, math, json, random, collections, time, argparse, csv
import numpy as np
from multiprocessing import Pool
S='/workspace/zindi'; sys.path.insert(0,S+'/official')
import torch, torch.nn.functional as F
torch.set_num_threads(1)
from score import tokens, _distance, _base_tone
ap=argparse.ArgumentParser()
ap.add_argument('--pkl',required=True); ap.add_argument('--split',required=True,choices=['val','train'])
ap.add_argument('--lm',default=S+'/lm/A_5.bin'); ap.add_argument('--uni',default=S+'/lm/A.unigrams.txt'); ap.add_argument('--alpha',type=float,default=0.5); ap.add_argument('--beta',type=float,default=0.5)
ap.add_argument('--beam',type=int,default=32); ap.add_argument('--K',type=int,default=16); ap.add_argument('--prune',action='store_true'); ap.add_argument('--nolm',action='store_true')
ap.add_argument('--labels',action='store_true'); ap.add_argument('--examples',action='store_true')
ap.add_argument('--procs',type=int,default=14); ap.add_argument('--tag',required=True); ap.add_argument('--outdir',required=True)
A=ap.parse_args()
D=pickle.load(open(A.pkl,'rb')); voc=D['vocab']; items=D['items']; del D
if A.split=='val':
    rg=random.Random(0); gi=[x for x in items if x['group']=='general']; ri=[x for x in items if x['group']=='religieux']
    items=rg.sample(gi,700)+rg.sample(ri,300)
ITEMS=items; SYM={s:i for i,s in enumerate(voc)}; LABELS=['']+voc[1:]
CTX=collections.defaultdict(collections.Counter); UNI=collections.defaultdict(collections.Counter)
def bases(t): return [_base_tone(x) for x in t]
def ctxkey(bt,k): return (bt[k-1][0] if k>0 else '<s>', bt[k][0], bt[k+1][0] if k+1<len(bt) else '</s>')
if A.labels:
    rows=lambda f: list(csv.DictReader(open(f'{S}/data/{f}.csv',encoding='utf-8-sig')))
    refs=[r['transcription'] or '' for r in rows('Train_reliable') if r['recommended_validation']!='1']+[r['transcription'] or '' for r in rows('Train_religious') if r['book']!='JDG']
    for ref in refs:
        bt=bases(tokens(ref,False))
        for k,(b,tn) in enumerate(bt): CTX[ctxkey(bt,k)][tn]+=1; UNI[b][tn]+=1
G={}
def init():
    torch.set_num_threads(1)
    from pyctcdecode import build_ctcdecoder
    G['d0']=build_ctcdecoder(LABELS)
    if not A.nolm:
        uni=open(A.uni,encoding='utf-8').read().split()
        G['d1']=build_ctcdecoder(LABELS,kenlm_model_path=A.lm,unigrams=uni,alpha=A.alpha,beta=A.beta)
    else: G['d1']=G['d0']
def norm(t): return ' '.join(t.split())
def exact_logp(lp64,texts):
    ids=[[SYM[c] for c in t if c in SYM] for t in texts]; n=len(ids); T,V=lp64.shape
    L=max(1,max(len(s) for s in ids)); tg=torch.zeros(n,L,dtype=torch.long)
    for j,s in enumerate(ids):
        if s: tg[j,:len(s)]=torch.tensor(s,dtype=torch.long)
    nll=F.ctc_loss(lp64[:,None,:].expand(T,n,V).contiguous(),tg,torch.full((n,),T,dtype=torch.long),torch.tensor([len(s) for s in ids],dtype=torch.long),blank=0,reduction='none',zero_infinity=False)
    return (-nll).numpy()
def align(r,h):
    n,m=len(r),len(h); M=[[0]*(m+1) for _ in range(n+1)]
    for i in range(n+1): M[i][0]=i
    for j in range(m+1): M[0][j]=j
    for i in range(1,n+1):
        for j in range(1,m+1): M[i][j]=min(M[i-1][j]+1,M[i][j-1]+1,M[i-1][j-1]+(r[i-1]!=h[j-1]))
    i,j=n,m; ed=[]
    while i>0 or j>0:
        if i>0 and j>0 and M[i][j]==M[i-1][j-1]+(r[i-1]!=h[j-1]):
            if r[i-1]!=h[j-1]: ed.append(('ton' if _base_tone(r[i-1])[0]==_base_tone(h[j-1])[0] else 'lettres',i-1,r[i-1],h[j-1]))
            i-=1; j-=1
        elif i>0 and M[i][j]==M[i-1][j]+1: ed.append(('suppression',i-1,r[i-1],None)); i-=1
        else: ed.append(('insertion',i,None,h[j-1])); j-=1
    return ed[::-1]
def sig(x): return 1/(1+math.exp(-max(-50,min(50,x))))
def tone_cats(rt,ed):
    # erreurs de ton seul : la tonalite de la reference est-elle majoritaire dans ce contexte (syllabe precedente, syllabe, suivante) a l entrainement ?
    bt=bases(rt); c=collections.Counter(); pr=[]
    for e in ed:
        if e[0]!='ton': continue
        cnt=CTX.get(ctxkey(bt,e[1])); n=sum(cnt.values()) if cnt else 0
        if n<5: c['contexte_rare']+=1; continue
        trf=_base_tone(e[2])[1]; thy=_base_tone(e[3])[1]; p_r=cnt[trf]/n; p_h=cnt[thy]/n; pr.append(p_r)
        if p_r>=max(cnt.values())/n: c['ref_majoritaire']+=1
        elif p_h>=max(cnt.values())/n: c['hyp_majoritaire_ref_minoritaire']+=1
        else: c['aucune_majoritaire']+=1
    return c,pr
def run(i):
    x=ITEMS[i]; rt=tokens(x['ref'],False)
    if not rt: return None
    lp64=torch.log_softmax(torch.from_numpy(x['lp'].astype(np.float32)).double(),-1); lpn=lp64.float().numpy()
    bl=[]; seen=set()
    for b in G['d1'].decode_beams(lpn,beam_width=A.beam,prune_history=A.prune):
        t=norm(b[0])
        if t in seen: continue
        seen.add(t); bl.append((t,float(b[-2]),float(b[-1])))
    t0=norm(G['d0'].decode_beams(lpn,beam_width=A.beam)[0][0])
    texts=[t for t,_,_ in bl]; allt=list(dict.fromkeys(texts+[t0]))
    LP=dict(zip(allt,exact_logp(lp64,allt))); TK={t:tokens(t,False) for t in allt}; ER={t:_distance(rt,TK[t])/len(rt) for t in allt}
    K=min(A.K,len(bl)); e=[ER[t] for t in texts[:K]]; top=texts[0]; io=int(np.argmin(e)); orc=texts[io]
    comb=[c for _,_,c in bl]; logit=[l for _,l,_ in bl]
    r=dict(id=x['id'],g=x['group'],w=math.sqrt(len(rt)),e_top=e[0],e_orc=e[io],e_rand=float(np.mean(e)),e_worst=float(max(e)),e_ctc0=ER[t0],n=K,ob=bool(e[io]<e[0]),rank=io)
    if r['ob']:
        ed=align(TK[top],TK[orc]); r['dist']=len(ed); r['ed_types']=dict(collections.Counter(z[0] for z in ed))
        et=align(rt,TK[top]); eo=align(rt,TK[orc]); so=collections.Counter((z[0],z[1]) for z in eo); st=collections.Counter((z[0],z[1]) for z in et)
        r['fixed']=dict(collections.Counter(k[0] for k in (st-so).elements())); r['broken']=dict(collections.Counter(k[0] for k in (so-st).elements()))
        r['dac']=float(LP[orc]-LP[top]); r['dlogit']=logit[io]-logit[0]; r['dlm']=(comb[io]-logit[io])-(comb[0]-logit[0]); r['dcomb']=comb[io]-comb[0]
        if A.examples and len(ed)==1: r['ex']=dict(ref=x['ref'],top=top,orc=orc,edit=list(ed[0][:1])+[ed[0][2],ed[0][3]],dcomb=round(r['dcomb'],3),dac=round(r['dac'],3),dlm=round(r['dlm'],3))
    alts=[]
    for j in range(1,K):
        tj=texts[j]; ed=align(TK[top],TK[tj])
        if len(ed)!=1: continue
        rel=int(np.sign(e[0]-ER[tj]))
        alts.append((ed[0][0],rel,sig(comb[j]-comb[0]),sig(float(LP[tj]-LP[top]))))
    r['alts']=alts
    if A.labels:
        et=align(rt,TK[top]); c,pr=tone_cats(rt,et); r['lab_top']=dict(c); r['pr_err']=pr
        c0,_=tone_cats(rt,align(rt,TK[t0])); r['lab_ctc0']=dict(c0)
        if r['ob']:
            eo=align(rt,TK[orc]); keys={(z[0],z[1]) for z in eo}; fx=[z for z in et if (z[0],z[1]) not in keys]; cf,_=tone_cats(rt,fx); r['lab_fixed']=dict(cf)
        bt=bases(rt); bad={z[1] for z in et if z[0]!='insertion'}; nc=0; nm=0; prc=[]
        for k in range(len(rt)):
            if k in bad: continue
            cnt=CTX.get(ctxkey(bt,k)); n=sum(cnt.values()) if cnt else 0
            if n<5: continue
            p=cnt[bt[k][1]]/n; nc+=1; nm+=int(p<max(cnt.values())/n); prc.append(p)
        r['corr_n']=nc; r['corr_min']=nm; r['pr_corr']=float(np.mean(prc)) if prc else None
    return r
if __name__=='__main__':
    t0=time.time()
    with Pool(A.procs,initializer=init) as p: rows=[r for r in p.map(run,range(len(ITEMS)),chunksize=4) if r]
    N=len(rows); W=np.array([r['w'] for r in rows]); GEN=np.array([r['g']=='general' for r in rows])
    def wagg(v):
        v=np.asarray(v,float); o={}
        for g,mk in (('general',GEN),('religieux',~GEN)): o[g]=round(float((W[mk]*v[mk]).sum()/W[mk].sum()),5)
        o['composite']=round(o['general']+0.5*o['religieux'],5); return o
    def csum(key,rs):
        c=collections.Counter()
        for r in rs: c.update(r.get(key,{}))
        return dict(c)
    res=dict(tag=A.tag,split=A.split,kenlm=None if A.nolm else [os.path.basename(A.lm),A.alpha,A.beta],elagage=A.prune,K=A.K,clips=N)
    res['scores']={k:wagg([r[k] for r in rows]) for k in ('e_top','e_orc','e_rand','e_worst','e_ctc0')}
    ob=[r for r in rows if r['ob']]
    res['pct_clips_oracle_meilleur']=round(100*len(ob)/N,1); res['hyp_distinctes_moy']=round(float(np.mean([r['n'] for r in rows])),2)
    bk=lambda k:'1' if k<=1 else '2' if k==2 else '3' if k==3 else '4-7' if k<=7 else '8-15'
    res['rang_oracle']=dict(collections.Counter(bk(r['rank']) for r in ob))
    db=lambda d:str(d) if d<=3 else '4+'
    res['distance_top1_oracle_syllabes']=dict(collections.Counter(db(r['dist']) for r in ob))
    tot=sum(r['w']*(r['e_top']-r['e_orc']) for r in ob)
    res['part_du_gain_oracle_par_distance_pct']={k:round(100*sum(r['w']*(r['e_top']-r['e_orc']) for r in ob if db(r['dist'])==k)/tot,1) for k in ('1','2','3','4+')}
    res['editions_top1_vers_oracle']=csum('ed_types',ob); res['erreurs_corrigees_par_oracle']=csum('fixed',ob); res['erreurs_creees_par_oracle']=csum('broken',ob)
    q=collections.Counter()
    for r in ob: q[('acoustique_pour' if r['dac']>0 else 'acoustique_contre')+'_'+('lm_pour' if r['dlm']>0 else 'lm_contre')]+=1
    res['qui_fait_perdre_l_oracle_pct']={k:round(100*v/len(ob),1) for k,v in q.items()}
    dc=np.array([r['dcomb'] for r in ob]); res['ecart_score_fusion_oracle_moins_top1']=dict(mediane=round(float(np.median(dc)),3),pct_moins_0_5_nat=round(100*float((dc>-0.5).mean()),1),pct_moins_1_nat=round(100*float((dc>-1).mean()),1),pct_moins_2_nat=round(100*float((dc>-2).mean()),1))
    da=np.array([r['dac'] for r in ob]); res['ecart_proba_ctc_exacte_oracle_moins_top1']=dict(mediane=round(float(np.median(da)),3),pct_positif=round(100*float((da>0).mean()),1))
    AL=[a for r in rows for a in r['alts']]
    def calib(sel,idx):
        edges=[0,0.05,0.1,0.2,0.3,0.4,0.5,1.01]; out=[]
        for lo,hi in zip(edges[:-1],edges[1:]):
            b=[a for a in sel if lo<=a[idx]<hi]
            if not b: continue
            nb=sum(a[1]==1 for a in b); nw=sum(a[1]==-1 for a in b)
            out.append(dict(intervalle=[lo,min(hi,1.0)],n=len(b),proba_predite=round(float(np.mean([a[idx] for a in b])),3),pct_meilleure=round(100*nb/len(b),1),pct_pire=round(100*nw/len(b),1),p_meilleure_si_decisive=round(nb/max(1,nb+nw),3)))
        return out
    res['alternatives_une_edition']=dict(n=len(AL),pct_meilleure=round(100*sum(a[1]==1 for a in AL)/max(1,len(AL)),1),pct_pire=round(100*sum(a[1]==-1 for a in AL)/max(1,len(AL)),1),
        par_type={t:dict(n=sum(a[0]==t for a in AL),pct_meilleure=round(100*sum(a[0]==t and a[1]==1 for a in AL)/max(1,sum(a[0]==t for a in AL)),1),pct_pire=round(100*sum(a[0]==t and a[1]==-1 for a in AL)/max(1,sum(a[0]==t for a in AL)),1)) for t in ('ton','lettres','insertion','suppression')},
        calibration_fusion=calib(AL,2),calibration_fusion_ton=calib([a for a in AL if a[0]=='ton'],2),calibration_ctc_exacte=calib(AL,3))
    if A.labels:
        lt=csum('lab_top',rows); l0=csum('lab_ctc0',rows); lf=csum('lab_fixed',ob)
        nc=sum(r['corr_n'] for r in rows); nm=sum(r['corr_min'] for r in rows); pe=[p for r in rows for p in r['pr_err']]
        res['tons_et_references']=dict(erreurs_ton_top1=lt,erreurs_ton_ctc_seul=l0,erreurs_ton_corrigees_par_oracle=lf,
            pct_syllabes_correctes_ref_minoritaire=round(100*nm/max(1,nc),1),proba_train_ton_ref_si_correct=round(float(np.mean([r['pr_corr'] for r in rows if r['pr_corr'] is not None])),3),proba_train_ton_ref_si_erreur_ton=round(float(np.mean(pe)),3) if pe else None)
        cons={}
        for b in ('nɔ','e','lɔ','nɛ','bo','ɔ','a','mi','na','yi','do','ma','wɛ','ka','ɛ'):
            u=UNI.get(b)
            if not u: continue
            n=sum(u.values()); cs=[(sum(c.values()),max(c.values())) for k,c in CTX.items() if k[1]==b and sum(c.values())>=5]
            cons[b]=dict(occurrences=n,tons=dict(u.most_common(4)),part_ton_majoritaire=round(max(u.values())/n,3),part_majoritaire_dans_contexte=round(sum(m for _,m in cs)/max(1,sum(t for t,_ in cs)),3))
        allc=[(sum(c.values()),max(c.values())) for c in CTX.values() if sum(c.values())>=5]
        res['coherence_tons_references_train']=dict(par_syllabe=cons,toutes_syllabes_part_majoritaire_dans_contexte=round(sum(m for _,m in allc)/sum(t for t,_ in allc),4),couverture_contextes_5plus=round(sum(t for t,_ in allc)/sum(sum(c.values()) for c in CTX.values()),3))
    if A.examples:
        ex=[r['ex'] for r in ob if 'ex' in r]; random.Random(1).shuffle(ex); res['exemples_une_edition']=[dict(id=None,**e) for e in ex[:40]]
        ids=[r['id'] for r in ob if 'ex' in r]; random.Random(1).shuffle(ids)
        for e,i in zip(res['exemples_une_edition'],ids[:40]): e['id']=i
    res['duree_s']=round(time.time()-t0)
    json.dump(res,open(os.path.join(A.outdir,'why_'+A.tag+'.json'),'w'),ensure_ascii=False,indent=1)
    sm={k:v for k,v in res.items() if k not in ('exemples_une_edition',)}
    print(json.dumps(sm,ensure_ascii=False))
    print('FIN_WHY',A.tag)
