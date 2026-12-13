# Verification des clips JML non transcrits (archives untranscribed 000-011) contre les audios Zindi : empreinte exacte des
# echantillons PCM, puis quasi-doublons (meme nombre d'echantillons, correlation de l'enveloppe d'energie >= 0.95) pour le test et
# la validation. Ecrit la liste des clips utilisables pour le pseudo-etiquetage. Comptages seulement, aucun texte affiche.
import os,sys,csv,wave,hashlib,json,collections,time
import numpy as np
from multiprocessing import Pool
J='/workspace/ext/jml'; X=J+'/xu'; S='/workspace/zindi/data'; O='/workspace/zindi/diag_jmlpl'
FR=320; SEUIL=0.95
def rows(p): return list(csv.DictReader(open(p,encoding='utf-8-sig')))
def info(p):
    try:
        with wave.open(p) as w:
            sr=w.getframerate(); ch=w.getnchannels(); sw=w.getsampwidth(); n=w.getnframes(); b=w.readframes(n)
    except Exception:
        return None
    env=None
    if sw==2 and ch==1:
        a=np.frombuffer(b,dtype='<i2').astype(np.float32); m=len(a)//FR
        if m>=10:
            e=np.log(np.sqrt((a[:m*FR].reshape(m,FR)**2).mean(1))+1.0)
            env=((e-e.mean())/(e.std()+1e-6)).astype(np.float16)
    return dict(h=hashlib.sha1(b).hexdigest(),n=n,sr=sr,ch=ch,sw=sw,env=env)
def r3(v): return round(float(v),3)
if __name__=='__main__':
    t0=time.time(); os.makedirs(O,exist_ok=True)
    un=rows(J+'/untranscribed.csv'); paths=[os.path.join(X,r['audio_path']) for r in un]
    with Pool(14) as p: JI=p.map(info,paths,chunksize=64)
    print('jml lus',sum(1 for x in JI if x),'/',len(un),'%.0fs'%(time.time()-t0),flush=True)
    JH=collections.defaultdict(list); JN=collections.defaultdict(list)
    for k,x in enumerate(JI):
        if x is None: continue
        JH[x['h']].append(k)
        if x['env'] is not None: JN[x['n']].append(k)
    MAT={}
    def mat(n):
        if n not in MAT: MAT[n]=np.stack([JI[k]['env'] for k in JN[n]]).astype(np.float32)
        return MAT[n]
    rel=rows(S+'/Train_reliable.csv'); bib=rows(S+'/Train_religious.csv')
    SETS=[('test',rows(S+'/Test.csv'),True),
          ('validation_generale',[r for r in rel if r['recommended_validation']=='1'],True),
          ('validation_religieuse',[r for r in bib if r['book']=='JDG'],True),
          ('fiable_entrainement',[r for r in rel if r['recommended_validation']!='1'],False),
          ('religieux_entrainement',[r for r in bib if r['book']!='JDG'],False),
          ('incertain',rows(S+'/Train_uncertain.csv'),False)]
    excl=set(); res={}
    for name,rs,near in SETS:
        with Pool(14) as p: ZI=p.map(info,[S+'/'+r['audio_path'] for r in rs],chunksize=64)
        ex=0; exj=set(); nq=0; nqj=set(); best=[]; pairs=0
        for x in ZI:
            if x is None: continue
            if x['h'] in JH: ex+=1; exj.update(JH[x['h']])
            if near and x['env'] is not None and x['n'] in JN:
                M=mat(x['n']); c=M@x['env'].astype(np.float32)/M.shape[1]; pairs+=len(c)
                best.append(float(c.max())); hit=np.where(c>=SEUIL)[0]
                if len(hit): nq+=1; nqj.update(JN[x['n']][i] for i in hit)
        excl|=exj|nqj
        o=dict(clips=len(rs),lus=sum(1 for x in ZI if x),audio_identique=ex,clips_jml_identiques=len(exj))
        if near:
            b=np.array(best) if best else np.zeros(1)
            o.update(paires_meme_longueur=pairs,clips_avec_candidat=len(best),quasi_doublons_corr095=nq,clips_jml_quasi=len(nqj),
                corr_max_mediane=r3(np.median(b)),corr_max_p99=r3(np.quantile(b,0.99)),corr_max_max=r3(b.max()),clips_corr_090=int((b>=0.9).sum()))
        res[name]=o; print(name,json.dumps(o),'%.0fs'%(time.time()-t0),flush=True)
        del ZI
    val_spk={r['speaker_id'] for r in rel if r['recommended_validation']=='1'}
    st=collections.Counter(); keep=[]; seen=set()
    for k,(r,x) in enumerate(zip(un,JI)):
        if x is None: st['illisible_ou_absent']+=1; continue
        if k in excl: st['recouvrement_zindi']+=1; continue
        if x['h'] in seen: st['doublon_interne']+=1; continue
        seen.add(x['h'])
        if r['speaker_id'] in val_spk: st['locuteur_validation']+=1; continue
        d=x['n']/x['sr'] if x['sr'] else 0.0
        if x['sr']!=16000 or x['ch']!=1 or x['sw']!=2 or abs(d-float(r['duration']))>0.05: st['format_different']+=1; continue
        if d<1.0 or d>30.0: st['duree_hors_bornes']+=1; continue
        keep.append(dict(id=r['id'],audio_path=paths[k],transcription='',speaker_id=r['speaker_id'],duration='%.3f'%d,protocol='jml'))
    keep.sort(key=lambda r:r['id'])
    with open(O+'/unt_candidates.csv','w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['id','audio_path','transcription','speaker_id','duration','protocol']); w.writeheader(); w.writerows(keep)
    open(O+'/unt_exclus_recouvrement.txt','w').write('\n'.join(sorted(un[k]['id'] for k in excl))+'\n')
    out=dict(jml_clips=len(un),jml_lus=sum(1 for x in JI if x),sets=res,exclusions=dict(st),candidats=len(keep),
        heures=round(sum(float(r['duration']) for r in keep)/3600,1),locuteurs=len({r['speaker_id'] for r in keep}),seuil_corr=SEUIL,duree_s=round(time.time()-t0))
    json.dump(out,open(O+'/overlap.json','w'),indent=1,ensure_ascii=False)
    print('RESULTAT',json.dumps(out,ensure_ascii=False),flush=True)
