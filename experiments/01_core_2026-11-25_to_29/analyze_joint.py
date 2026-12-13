# Analyse de l'essai Joint CTC/Attention (CPU, aucun entrainement). Reglages sur l'ensemble de reglage, mesures sur
# l'ensemble de test ; ensemble de confirmation jamais charge. Systemes : production, A (CTC poursuivi), B (joint),
# C (Mini-AED poursuivi sur encodeur gele), avec et sans reclassement AED, a candidats propres et identiques.
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import sys, json, pickle, math, random, argparse, collections, time, csv
import numpy as np, torch, torch.nn.functional as F
from multiprocessing import Pool
torch.set_num_threads(1)
S='/workspace/zindi'; sys.path.insert(0,S+'/official')
from score import tokens, _distance, _base_tone, measure
from rapidfuzz.distance import Levenshtein as LV
ap=argparse.ArgumentParser()
ap.add_argument('--split',default=S+'/diag_probe/split.json')
for k in ('nbP','nbA','nbB','lpA','lpB','scBown','scPB','scPC','out'): ap.add_argument('--'+k,required=True)
ap.add_argument('--lpP',default=S+'/lm/val_logprobs_w2v.pkl'); ap.add_argument('--runs',default='')
ap.add_argument('--boot',type=int,default=1000); ap.add_argument('--seed',type=int,default=20261129); ap.add_argument('--procs',type=int,default=14)
A=ap.parse_args(); t00=time.time()
def r5(v): return None if v is None or (isinstance(v,float) and math.isnan(v)) else round(float(v),5)
def r1(v): return None if v is None or (isinstance(v,float) and math.isnan(v)) else round(float(v),1)
def pct(m): return r1(100*float(np.mean(m))) if len(m) else None
voc=json.load(open(S+'/scripts/vocab_b1.json'))['symbols']; SYM={s:i for i,s in enumerate(voc)}
SPL=json.load(open(A.split)); SP={c['id']:c for c in SPL['val']}
def okid(i): return SP.get(i,{}).get('split') in ('tune','test')
NB={k:{x['id']:x for x in pickle.load(open(getattr(A,'nb'+k),'rb'))['items'] if okid(x['id'])} for k in 'PAB'}
LP={k:{x['id']:x['lp'] for x in pickle.load(open(getattr(A,'lp'+k),'rb'))['items'] if okid(x['id'])} for k in 'PAB'}
IDS=[c['id'] for c in SPL['val'] if okid(c['id']) and all(c['id'] in NB[k] and c['id'] in LP[k] for k in 'PAB') and tokens(NB['P'][c['id']]['ref'],False)]
REF={c:tokens(NB['P'][c]['ref'],False) for c in IDS}; SETIDS=set(IDS)
N=len(IDS); AR=np.arange(N)
GEN=np.array([SP[c]['group']=='general' for c in IDS]); Wt=np.array([math.sqrt(len(REF[c])) for c in IDS])
TUNE=np.array([SP[c]['split']=='tune' for c in IDS]); EVAL=~TUNE
print('clips',N,'reglage',int(TUNE.sum()),'test',int(EVAL.sum()),flush=True)
def rows(f): return list(csv.DictReader(open(S+'/data/'+f+'.csv',encoding='utf-8-sig')))
CTX=collections.defaultdict(collections.Counter)
def ctxkey(bt,k): return (bt[k-1][0] if k>0 else '<s>', bt[k][0], bt[k+1][0] if k+1<len(bt) else '</s>')
for ref in [r['transcription'] or '' for r in rows('Train_reliable') if r['recommended_validation']!='1']+[r['transcription'] or '' for r in rows('Train_religious') if r['book']!='JDG']:
    bt=[_base_tone(x) for x in tokens(ref,False)]
    for k in range(len(bt)): CTX[ctxkey(bt,k)][bt[k][1]]+=1
def minority(bt,k,tone):
    c=CTX.get(ctxkey(bt,k)); n=sum(c.values()) if c else 0
    if n<5: return None
    return c[tone]<max(c.values())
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
# ---------- CTC exact des hypotheses de production sous les log-probabilites de A et de B ----------
def exact_logp(lp64,texts):
    ids=[[SYM[c] for c in t if c in SYM] for t in texts]; n=len(ids); T,Vv=lp64.shape
    L=max(1,max(len(s) for s in ids)); tg=torch.zeros(n,L,dtype=torch.long)
    for j,s in enumerate(ids):
        if s: tg[j,:len(s)]=torch.tensor(s,dtype=torch.long)
    nll=F.ctc_loss(lp64[:,None,:].expand(T,n,Vv).contiguous(),tg,torch.full((n,),T,dtype=torch.long),torch.tensor([len(s) for s in ids],dtype=torch.long),blank=0,reduction='none',zero_infinity=False)
    return (-nll).numpy()
def job(cid):
    texts=[h['text'] for h in NB['P'][cid]['hyps'] if h.get('rank32',-1)>=0]; out={}
    for m in 'AB':
        lp64=torch.log_softmax(torch.from_numpy(LP[m][cid].astype(np.float32)).double(),-1)
        out[m]=dict(zip(texts,[float(v) for v in exact_logp(lp64,texts)]))
    return cid,out
with Pool(A.procs) as p: CX=dict(p.map(job,IDS,chunksize=8))
CTXA={c:CX[c]['A'] for c in IDS}; CTXB={c:CX[c]['B'] for c in IDS}
def scload(f):
    D=pickle.load(open(f,'rb')); out={}
    for cid,rec in D['clips'].items():
        if cid not in SETIDS: continue
        for k,v in rec['scores'].items():
            out.setdefault(k,{})[cid]={t:(float(v[j]),float(rec['ntok'][j])) for j,t in enumerate(rec['texts'])}
    return out,D.get('check')
AEDB,chkB=scload(A.scBown); AEDPB,chkPB=scload(A.scPB); AEDPC,chkPC=scload(A.scPC)
def cset(nbm,extras):
    rws=[[h for h in nbm[c]['hyps'] if h.get('rank32',-1)>=0] for c in IDS]; K=max(len(H) for H in rws)
    P=np.zeros((N,K),bool); ERR=np.full((N,K),np.nan); Fm={k:np.full((N,K),np.nan) for k in ('ctc','lm','nw','comb32')}
    ex={fn:np.full((N,K),np.nan) for fn in extras}; nt={fn:np.full((N,K),np.nan) for fn in extras}
    texts=[];toks=[];P0=np.zeros(N,int)
    for i,(cid,H) in enumerate(zip(IDS,rws)):
        tx=[h['text'] for h in H]; tk=[tokens(t,False) for t in tx]; texts.append(tx); toks.append(tk); R=REF[cid]; n=len(H); P[i,:n]=True
        ERR[i,:n]=[_distance(R,t)/len(R) for t in tk]
        for k,src in (('ctc','ctc'),('lm','lmU'),('nw','nw'),('comb32','comb32')): Fm[k][i,:n]=[float(h[src]) for h in H]
        P0[i]=[h['rank32'] for h in H].index(0)
        for fn,mp in extras.items():
            d=mp.get(cid,{})
            for j,t in enumerate(tx):
                v=d.get(t)
                if v is None: continue
                if isinstance(v,tuple): ex[fn][i,j]=v[0]; nt[fn][i,j]=v[1]
                else: ex[fn][i,j]=v
    for fn in extras:
        Fm[fn]=ex[fn]
        if not np.isnan(nt[fn]).all():
            with np.errstate(all='ignore'): Fm[fn+'/tok']=ex[fn]/nt[fn]*np.nanmean(nt[fn],1,keepdims=True)
    miss={fn:int((np.isnan(Fm[fn])&P).sum()) for fn in Fm}
    return dict(texts=texts,toks=toks,P=P,ERR=ERR,F=Fm,P0=P0,manquants=miss)
SETS={'P':cset(NB['P'],dict(ctcA=CTXA,ctcB=CTXB,**AEDPB,**AEDPC)),'B':cset(NB['B'],AEDB),'A':cset(NB['A'],{})}
def comp(e,sel):
    o={}
    for g,gm in (('general',GEN),('religieux',~GEN)):
        m=sel&gm; o[g]=r5((Wt[m]*e[m]).sum()/Wt[m].sum()) if m.any() else None
    o['composite']=r5((o['general'] or 0)+0.5*(o['religieux'] or 0)); return o
def compv(EV,sel):
    g=sel&GEN; r=sel&~GEN; out=np.zeros(EV.shape[0])
    if g.any(): out+=(EV[:,g]*Wt[g]).sum(1)/Wt[g].sum()
    if r.any(): out+=0.5*(EV[:,r]*Wt[r]).sum(1)/Wt[r].sum()
    return out
brng=np.random.default_rng(A.seed); IG=np.where(EVAL&GEN)[0]; IRl=np.where(EVAL&~GEN)[0]
BG=IG[brng.integers(0,len(IG),(A.boot,len(IG)))] if len(IG) else None; BR=IRl[brng.integers(0,len(IRl),(A.boot,len(IRl)))] if len(IRl) else None
def bcomp(e):
    o=np.zeros(A.boot)
    if BG is not None: o+=(Wt[BG]*e[BG]).sum(1)/Wt[BG].sum(1)
    if BR is not None: o+=0.5*(Wt[BR]*e[BR]).sum(1)/Wt[BR].sum(1)
    return o
def boot(e1,e0):
    d=bcomp(e1)-bcomp(e0); return dict(delta_moy=r5(d.mean()),ic95=[r5(np.percentile(d,2.5)),r5(np.percentile(d,97.5))],p_aucun_gain=round(float((d>=0).mean()),4))
def pick(Sc,Pm): return np.where(Pm,np.nan_to_num(Sc,nan=-1e18),-np.inf).argmax(1)
def build(cs,c):
    Fm=cs['F']
    Sc=Fm['comb32'].copy() if c['base']=='beam' else Fm[c['base']]+c['a']*Fm['lm']+c['b']*Fm['nw']
    for f,l in c['feat']: Sc=Sc+l*Fm[f]
    return Sc
AB=[(a,b) for a in (0.25,0.5,0.75,1.0) for b in (0.0,0.5,1.0,2.0)]; LAM=[0.02,0.05,0.1,0.2,0.3,0.5,0.75,1.0,1.5,2.0,3.0]
def fctrl(base,beam): return [{'base':base,'a':a,'b':b,'feat':[]} for a,b in AB]+([{'base':'beam','feat':[]}] if beam else [])
def fone(cs,base,f,beam):
    ws=[w for w in ('','/tok') if f+w in cs['F']]
    return [{'base':base,'a':a,'b':b,'feat':[(f+w,l)]} for a,b in AB for l in LAM for w in ws]+([{'base':'beam','feat':[(f+w,l)]} for l in LAM for w in ws] if beam else [])
def fit(cs,cfgs):
    IX=np.stack([pick(build(cs,c),cs['P']) for c in cfgs]); EV=cs['ERR'][AR[None,:],IX]; b=int(np.argmin(compv(EV,TUNE))); return IX[b],cfgs[b]
SYS={}
def add(name,cs,ix,cfg=None,ref=None,setname=''):
    SYS[name]=dict(toks=[cs['toks'][i][ix[i]] for i in range(N)],err=cs['ERR'][AR,ix],cfg=cfg,ref=ref,set=setname,diff_top1=pct((ix!=cs['P0'])[EVAL]),oracle=np.where(cs['P'],cs['ERR'],np.inf).min(1))
def M(name,cs,fam,ref,setname):
    if not fam: return
    ix,cf=fit(cs,fam); add(name,cs,ix,cf,ref,setname)
Ps,Bs,As=SETS['P'],SETS['B'],SETS['A']
add('P_top1_production',Ps,Ps['P0'],setname='P')
add('A_top1',As,As['P0'],ref='P_top1_production',setname='A')
add('B_top1',Bs,Bs['P0'],ref='A_top1',setname='B')
M('P_controle_reregle',Ps,fctrl('ctc',True),'P_top1_production','P')
M('A_controle_reregle',As,fctrl('ctc',True),'A_top1','A')
M('B_controle_reregle',Bs,fctrl('ctc',True),'B_top1','B')
if 'J' in Bs['F']:
    M('B_plus_aed_joint',Bs,fone(Bs,'ctc','J',True),'B_controle_reregle','B')
    M('B_plus_aed_joint_memoire_permutee',Bs,fone(Bs,'ctc','Jp',True),'B_controle_reregle','B')
M('Pcand_ctcA_kenlm',Ps,fctrl('ctcA',False),'P_controle_reregle','P')
M('Pcand_ctcB_kenlm',Ps,fctrl('ctcB',False),'Pcand_ctcA_kenlm','P')
for k,nm,base,ref in (('J','Pcand_ctcB_plus_aed_joint','ctcB','Pcand_ctcB_kenlm'),('Jp','Pcand_ctcB_plus_aed_joint_memoire_permutee','ctcB','Pcand_ctcB_kenlm'),
    ('C','Pcand_ctcprod_plus_aed_C_gele','ctc','P_controle_reregle'),('Cp','Pcand_ctcprod_plus_aed_C_gele_memoire_permutee','ctc','P_controle_reregle'),
    ('O','Pcand_ctcprod_plus_aed_B1500_reference','ctc','P_controle_reregle')):
    if k in Ps['F']: M(nm,Ps,fone(Ps,base,k,base=='ctc'),ref,'P')
def greedy_toks(lp):
    s=[];prev=-1
    for t in lp.argmax(-1).tolist():
        if t!=prev and t!=0: s.append(voc[t])
        prev=t
    return tokens(' '.join(''.join(s).split()),False)
for m,ref in (('P',None),('A','glouton_P'),('B','glouton_A')):
    tk=[greedy_toks(LP[m][c].astype(np.float32)) for c in IDS]
    SYS['glouton_'+m]=dict(toks=tk,err=np.array([_distance(REF[c],t)/len(REF[c]) for c,t in zip(IDS,tk)]),cfg=None,ref=ref,set='glouton',diff_top1=None,oracle=None)
PTK=SYS['P_top1_production']['toks']; PERR=SYS['P_top1_production']['err']; r0=comp(PERR,EVAL)['composite']
def tones(tk):
    cnt=collections.Counter()
    for i in np.where(EVAL)[0]:
        R=REF[IDS[i]]; ed=align(R,tk[i]); bad={z[1] for z in ed if z[0]!='insertion'}; bt=[_base_tone(x) for x in R]
        for k in range(len(bt)):
            m=minority(bt,k,bt[k][1])
            if m is None: continue
            t='min' if m else 'maj'; cnt[t]+=1; cnt[t+'_ok']+=int(k not in bad)
    sel=np.where(EVAL)[0]; mm=measure([(' '.join(REF[IDS[i]]),' '.join(tk[i])) for i in sel],syllabified=True)
    return dict(ton_minoritaire_correct_pct=r1(100*cnt['min_ok']/max(1,cnt['min'])),ton_majoritaire_correct_pct=r1(100*cnt['maj_ok']/max(1,cnt['maj'])),syllabes_ton_minoritaire=cnt['min'],
        TER_conditionnel=r5(mm['TER_conditional']),TSER=r5(mm['TSER']))
def errdelta(tk):
    fx=collections.Counter(); br=collections.Counter(); nch=0
    for i in np.where(EVAL)[0]:
        if tk[i]==PTK[i]: continue
        R=REF[IDS[i]]; nch+=1
        a=collections.Counter((z[0],z[1]) for z in align(R,PTK[i])); b=collections.Counter((z[0],z[1]) for z in align(R,tk[i]))
        fx.update(k[0] for k in (a-b).elements()); br.update(k[0] for k in (b-a).elements())
    return dict(clips_modifies=nch,erreurs_corrigees=dict(fx),erreurs_creees=dict(br),solde_corrigees_moins_creees=sum(fx.values())-sum(br.values()))
RES={}; TAB=[]
for name,s in SYS.items():
    rc=comp(s['err'],EVAL); o=dict(ensemble=s['set'],score=rc,delta_vs_production=r5(rc['composite']-r0),bootstrap_vs_production=boot(s['err'],PERR),
        bootstrap_vs_A_top1=boot(s['err'],SYS['A_top1']['err']),reference=s['ref'],bootstrap_vs_reference=boot(s['err'],SYS[s['ref']]['err']) if s['ref'] else None,
        config=s['cfg'],choix_different_du_top1_pct=s['diff_top1'])
    if s['oracle'] is not None:
        oc=comp(s['oracle'],EVAL)['composite']; o['oracle16_ensemble']=oc; o['part_ecart_oracle_production_pct']=r1(100*(r0-rc['composite'])/(r0-oc)) if r0>oc else None
    o.update(tones(s['toks'])); o['bilan_vs_production']=errdelta(s['toks']); RES[name]=o
    br=o['bootstrap_vs_reference'] or {}
    TAB.append([name,s['set'],s['ref'] or '',rc['general'],rc['religieux'],rc['composite'],o['delta_vs_production'],o['bootstrap_vs_production']['ic95'][0],o['bootstrap_vs_production']['ic95'][1],
        br.get('delta_moy',''),(br.get('ic95') or ['',''])[0],(br.get('ic95') or ['',''])[1],o.get('oracle16_ensemble',''),o.get('part_ecart_oracle_production_pct',''),o['TER_conditionnel'],o['ton_minoritaire_correct_pct'],o['ton_majoritaire_correct_pct'],s['diff_top1']])
# ---------- paires top 1 / variante sur les candidats de production (test) ----------
PL=collections.defaultdict(list)
for i in np.where(EVAL)[0]:
    tk=Ps['toks'][i]; p=Ps['P0'][i]; tp=tk[p]; btp=[_base_tone(x) for x in tp]
    for j,tj in enumerate(tk):
        if j==p or Ps['ERR'][i,j]==Ps['ERR'][i,p]: continue
        jb=Ps['ERR'][i,j]<Ps['ERR'][i,p]; nd=LV.distance(tp,tj); cat='3+'; mn=-1
        if nd==1:
            op=[o for o in LV.opcodes(tp,tj) if o.tag!='equal'][0]
            if op.tag=='replace' and _base_tone(tp[op.src_start])[0]==_base_tone(tj[op.dest_start])[0]:
                cat='1_ton'; good=_base_tone(tj[op.dest_start] if jb else tp[op.src_start])[1]; v=minority(btp,op.src_start,good); mn=-1 if v is None else int(v)
            else: cat='1_autre'
        elif nd==2: cat='2'
        PL['i'].append(i); PL['j'].append(j); PL['c'].append(cat); PL['m'].append(mn); PL['b'].append(jb)
PI=np.array(PL['i'],int); PJ=np.array(PL['j'],int); PC=np.array(PL['c']); PMN=np.array(PL['m'],int); PJB=np.array(PL['b'],bool)
CATS={'toutes':np.ones(len(PI),bool),'1_ton':PC=='1_ton','1_ton_bonne_minoritaire':(PC=='1_ton')&(PMN==1),'1_ton_bonne_majoritaire':(PC=='1_ton')&(PMN==0),'1_autre':PC=='1_autre','2':PC=='2','3+':PC=='3+'}
def pairacc(Sc):
    if not len(PI): return {}
    d=Sc[PI,PJ]-Sc[PI,Ps['P0'][PI]]; ok=np.where(np.isnan(d)|(d==0),0.5,((d>0)==PJB).astype(float))
    return {nm:dict(n=int(m.sum()),bon_choix_pct=pct(ok[m])) for nm,m in CATS.items()}
PAIRS={}
for k in ('ctc','ctcA','ctcB','lm','comb32','J','Jp','C','Cp','O'):
    if k in Ps['F']: PAIRS[k+'_seul']=pairacc(Ps['F'][k])
for nm in ('P_controle_reregle','Pcand_ctcA_kenlm','Pcand_ctcB_kenlm','Pcand_ctcB_plus_aed_joint','Pcand_ctcprod_plus_aed_C_gele','Pcand_ctcprod_plus_aed_B1500_reference'):
    if nm in SYS: PAIRS['fusion_'+nm]=pairacc(build(Ps,SYS[nm]['cfg']))
# ---------- courbes ----------
CURVES={}
for rd in [x for x in A.runs.split(',') if x]:
    f=os.path.join(rd,'metrics.jsonl')
    if not os.path.exists(f): continue
    ev=[];tr=[];gr=[]
    for l in open(f):
        d=json.loads(l); {'eval':ev,'train':tr,'grad':gr}[d['type']].append(d)
    o=dict(eval=ev,train=[d for d in tr if d['step']%100==0 or d['step'] in (1,10,25,50)])
    if gr:
        cs=np.array([d['cos_ctc_att'] for d in gr]); rt=np.array([d['gn_att']/max(1e-12,d['gn_ctc']) for d in gr])
        o['gradients']=dict(n=len(gr),cos_moyen=r5(cs.mean()),cos_min=r5(cs.min()),cos_negatif_pct=pct(cs<0),ratio_norme_att_sur_ctc_moyen=r5(rt.mean()),premier=gr[0],dernier=gr[-1])
    CURVES[os.path.basename(rd.rstrip('/'))]=o
OUT=dict(clips=N,clips_reglage=int(TUNE.sum()),clips_test=int(EVAL.sum()),controles_score_aed=dict(B_propre=chkB,P_avec_encodeur_B=chkPB,P_avec_encodeur_production=chkPC),
    hyp_moy={k:r1(SETS[k]['P'].sum(1).mean()) for k in SETS},manquants={k:SETS[k]['manquants'] for k in SETS},systemes=RES,paires_test=PAIRS,courbes=CURVES,duree_s=round(time.time()-t00))
json.dump(OUT,open(A.out,'w'),ensure_ascii=False,indent=1,default=lambda o:o.item() if hasattr(o,'item') else str(o))
HDR='systeme;ensemble;reference;general;religieux;composite;delta_vs_production;icp_bas;icp_haut;delta_vs_reference;icr_bas;icr_haut;oracle16;part_ecart_oracle_pct;TER_cond;ton_min;ton_maj;choix_diff_top1'
with open(A.out.replace('.json','.csv'),'w') as f:
    f.write(HDR+chr(10))
    for r in TAB: f.write(';'.join(str(v) for v in r)+chr(10))
print('HDR',HDR)
for r in TAB: print('SYS',r)
for k,v in PAIRS.items(): print('PAIRES',k,json.dumps({z:v[z]['bon_choix_pct'] for z in v}))
for k,v in CURVES.items(): print('COURBE',k,json.dumps(v['eval']),json.dumps(v.get('gradients')))
print('CONTROLES',json.dumps(OUT['controles_score_aed']),'HYP',json.dumps(OUT['hyp_moy']))
print('FIN_ANALYSE_JOINT','clips',N,'duree',OUT['duree_s'])
