# Mini Tone Encoder : pistes acoustiques independantes de W2V-BERT (grille 10 ms, trame t centree sur t*10 ms) et
# caracteristiques par syllabe. Colonnes de la piste : F0 Praat, force Praat, F0 autocorrelation, force autocorr., log-energie, 40 mel.
import numpy as np, torch, torchaudio, parselmouth
SR=16000; HOP=160; NF=45
LAGMIN=32; LAGMAX=267  # 500 Hz .. 60 Hz
GROUP_ORDER=[('f0p',13),('f0a',13),('relp',4),('rela',4),('dur',2),('en',4),('pos',1),('clip',4),('mel',120),('melctx',80),('f0pctx',26)]
GROUPS={}; _o=0
for _g,_n in GROUP_ORDER: GROUPS[_g]=(_o,_o+_n); _o+=_n
NFEAT=_o
CONFIGS={'B_praat':['f0p','relp','dur','en','pos','clip'],'B_ac':['f0a','rela','dur','en','pos','clip'],'C_mel':['mel'],'D_all':[g for g,_ in GROUP_ORDER]}
def cols(cfg): return np.concatenate([np.arange(*GROUPS[g]) for g in CONFIGS[cfg]])
def nframes(n): return 1+n//HOP
_SPEC=None; _HW=None
def _spec():
    global _SPEC
    if _SPEC is None:
        _SPEC=(torchaudio.transforms.Spectrogram(n_fft=512,win_length=400,hop_length=HOP,power=2.0,center=True),torchaudio.transforms.MelScale(n_mels=40,sample_rate=SR,n_stft=257))
    return _SPEC
def mel_energy(w,T):
    spec,mel=_spec()
    with torch.no_grad():
        S_=spec(torch.from_numpy(np.ascontiguousarray(w,dtype=np.float32)))
        M=torch.log(mel(S_)+1e-6).T.numpy(); E=torch.log(S_.sum(0)+1e-8).numpy()
    return M[:T],E[:T]
def _hann():
    global _HW
    if _HW is None:
        h=np.hanning(640); H=np.fft.rfft(h,1280); wac=np.fft.irfft(np.abs(H)**2)[:LAGMAX+2]; _HW=(h,wac/wac[0])
    return _HW
def f0_autocorr(w,T):
    # autocorrelation normalisee (fenetre de Hann 40 ms, correction par l'autocorrelation de la fenetre), penalite d'octave legere
    h,wac=_hann()
    x=np.pad(np.asarray(w,dtype=np.float64),(320,960))
    fr=x[np.arange(T)[:,None]*HOP+np.arange(640)[None,:]]; fr=(fr-fr.mean(1,keepdims=True))*h
    ac=np.fft.irfft(np.abs(np.fft.rfft(fr,1280,axis=1))**2,axis=1)[:,:LAGMAX+2]
    e=ac[:,0:1]; nac=ac/np.maximum(e,1e-12)/wac[None,:]
    seg=nac[:,LAGMIN:LAGMAX+1]; lags=np.arange(LAGMIN,LAGMAX+1)
    sc=seg*(1-0.08*np.log2(lags/LAGMIN)/np.log2(LAGMAX/LAGMIN))[None,:]
    k=sc.argmax(1); R=np.arange(T); kk=np.clip(k,1,seg.shape[1]-2)
    a_,b_,c_=seg[R,kk-1],seg[R,kk],seg[R,kk+1]; den=a_-2*b_+c_
    off=np.clip(np.where(np.abs(den)>1e-9,0.5*(a_-c_)/den,0.0),-1,1)
    f0=SR/(LAGMIN+kk+off)
    return f0.astype(np.float32),np.clip(seg[R,k],0,1.5).astype(np.float32),np.log(e[:,0]+1e-10).astype(np.float32)
def f0_praat(w,T):
    f=np.zeros(T,np.float32); s=np.zeros(T,np.float32)
    try:
        p=parselmouth.Sound(np.asarray(w,dtype=np.float64),sampling_frequency=SR).to_pitch_ac(time_step=0.01,pitch_floor=60.0,pitch_ceiling=500.0)
        sa=p.selected_array; idx=np.round(np.asarray(p.xs())/0.01).astype(int); ok=(idx>=0)&(idx<T)
        f[idx[ok]]=sa['frequency'][ok]; s[idx[ok]]=sa['strength'][ok]
    except Exception:
        pass
    return f,s
def frame_tracks(w):
    T=nframes(len(w)); M,E=mel_energy(w,T); fp,sp=f0_praat(w,T); fa,sa,_=f0_autocorr(w,T)
    return np.concatenate([np.stack([fp,sp,fa,sa,E],1),M],1).astype(np.float32)
def _st_track(f,cand):
    # demi-tons relatifs a la mediane du clip (normalisation locuteur/contexte vocal), sauts isoles corriges
    v=cand&(f>0)
    if v.sum()<5: return np.zeros(len(f),np.float32),np.zeros(len(f),bool),0.0
    st=12*np.log2(np.maximum(f,1.0)/np.median(f[v])); v=v&(st>-12)&(st<12)
    if len(st)>=3:
        p=np.r_[st[0],st[:-1]]; n=np.r_[st[1:],st[-1]]; vp=np.r_[False,v[:-1]]; vn=np.r_[v[1:],False]
        m3=np.median(np.stack([p,st,n]),0); st=np.where(v&vp&vn&(np.abs(st-m3)>4),m3,st)
    if v.sum()>=5: st=st-np.median(st[v])
    return st.astype(np.float32),v,float(v.mean())
def prosody(st,v,s0,e0):
    n=e0-s0; vv=v[s0:e0]; nv=int(vv.sum()); out=np.zeros(13,np.float32); out[0]=nv/max(1,n)
    if nv>=2:
        t=(np.arange(n)[vv])/max(1,n-1); y=st[s0:e0][vv]; tt=t-t.mean()
        out[1]=y.mean(); out[2:7]=np.interp(np.linspace(0,1,5),t,y); out[7]=(tt*(y-y.mean())).sum()/max(1e-6,(tt*tt).sum())
        out[8]=y.max()-y.min(); out[9]=y[-1]-y[0]; out[10]=t[y.argmax()]; out[11]=t[y.argmin()]; out[12]=1.0
    elif nv==1:
        y=st[s0:e0][vv][0]; out[1]=y; out[2:7]=y; out[12]=0.5
    return out
def _rel(X):
    mean=X[:,1]; has=X[:,12]>0; hp=np.r_[False,has[:-1]]; hn=np.r_[has[1:],False]
    prev=np.r_[0.0,mean[:-1]]; nxt=np.r_[mean[1:],0.0]
    return np.stack([np.where(has&hp,mean-prev,0.0),np.where(has&hn,nxt-mean,0.0),(has&hp).astype(float),(has&hn).astype(float)],1)
def clip_features(F,A,B,s=0,m=0):
    # A,B : debuts/fins de syllabe en trames de 20 ms (alignement force) ; s : decalage, m : marge (trames de 10 ms)
    F=np.asarray(F,dtype=np.float32); T=F.shape[0]; n=len(A)
    a0=np.clip(np.asarray(A)*2+s-m,0,T-1).astype(int); b0=np.clip(np.asarray(B)*2+s+m,1,T).astype(int); b0=np.maximum(b0,a0+1)
    fp,fa,sa,E=F[:,0],F[:,2],F[:,3],F[:,4]; M=F[:,5:]
    stp,vp,rp=_st_track(fp,fp>0)
    ethr=np.percentile(E,25) if T>4 else -np.inf
    sta,va,ra=_st_track(fa,(sa>0.5)&(E>ethr))
    En=E-E.max(); Mc=M-M.mean(0)
    P=np.stack([prosody(stp,vp,x,y) for x,y in zip(a0,b0)]); Q=np.stack([prosody(sta,va,x,y) for x,y in zip(a0,b0)])
    d=(b0-a0).astype(np.float64); dur=np.stack([np.log(d),np.log(d/d.mean())],1)
    en=np.zeros((n,4)); mel=np.zeros((n,120))
    for k,(x,y) in enumerate(zip(a0,b0)):
        h=x+(y-x)//2 if y-x>1 else y; e=En[x:y]
        en[k]=[e.mean(),e.max(),e.min(),(En[h:y].mean() if h<y else e.mean())-En[x:h].mean()]
        mel[k,:40]=Mc[x:y].mean(0); mel[k,40:80]=Mc[x:h].mean(0); mel[k,80:]=Mc[h:y].mean(0) if h<y else Mc[x:y].mean(0)
    pos=(np.arange(n)/max(1,n-1))[:,None]
    clipf=np.tile([float(rp>0),float(ra>0),rp,ra],(n,1))
    mm=mel[:,:40]; melctx=np.concatenate([np.r_[np.zeros((1,40)),mm[:-1]],np.r_[mm[1:],np.zeros((1,40))]],1)
    f0pctx=np.concatenate([np.r_[np.zeros((1,13)),P[:-1]],np.r_[P[1:],np.zeros((1,13))]],1)
    out=np.concatenate([P,Q,_rel(P),_rel(Q),dur,en,pos,clipf,mel,melctx,f0pctx],1).astype(np.float32)
    assert out.shape==(n,NFEAT), out.shape
    return out
if __name__=='__main__':
    t=np.arange(SR*2)/SR
    for f0 in (110,180,260):
        w=(sum(np.sin(2*np.pi*f0*k*t)/k for k in range(1,6))*0.1).astype(np.float32); F=frame_tracks(w); fp=F[20:-20,0]; fa=F[20:-20,2]
        mp=float(np.median(fp[fp>0])) if (fp>0).any() else -1; ma=float(np.median(fa))
        print('f0',f0,'praat %.1f voisement %.2f'%(mp,(fp>0).mean()),'autocorr %.1f force %.2f'%(ma,float(np.median(F[20:-20,3]))),flush=True)
        assert abs(mp-f0)<3 and abs(ma-f0)<0.03*f0
    f=120*2**(t/2); ph=2*np.pi*np.cumsum(f)/SR; w=((np.sin(ph)+0.5*np.sin(2*ph))*0.1).astype(np.float32)
    X=clip_features(frame_tracks(w),[10,40],[40,90])
    print('glissando montant : pente praat',X[:,7].round(2),'hauteur',X[:,1].round(2),'pente autocorr',X[:,13+7].round(2),flush=True)
    assert X[0,7]>0 and X[1,7]>0 and X[1,1]>X[0,1] and X[1,14]>X[0,14]
    F=frame_tracks((1e-4*np.random.default_rng(0).standard_normal(SR)).astype(np.float32))
    print('bruit faible : voisement praat %.2f, force autocorr mediane %.2f'%((F[:,0]>0).mean(),float(np.median(F[:,3]))),'colonnes',NFEAT)
    print('SELFTEST_OK')
