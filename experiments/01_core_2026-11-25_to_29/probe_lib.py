# Outils communs des sondes lineaires W2V-BERT : decoupage syllabique officiel avec positions des caracteres,
# alignement force CTC sur le texte SANS tons (segments independants du ton a predire).
import torch
import torchaudio.functional as TAF
from syllabify import tonal_target, TONES, VOWELS, TONE_DIGIT, _units
LAYERS=[4,8,12,16,20,22,23,24]
TCLS={'':0,'1':1,'2':2,'3':3}
TNAMES=['sans_ton','haut','bas','montant','autre']
def tone_class(d): return TCLS.get(''.join(sorted(d or '')),4)
def syl_struct(text,sym2id):
    t=tonal_target(text or ''); chars=[]; syls=[]
    for word in t.split():
        if chars: chars.append(' ')
        u=_units(word); p0=len(chars)
        for b,m in u: chars.append(b)
        i=0; onset=[]
        while i<len(u):
            b,m=u[i]; tone=''.join(sorted(x for x in m if x in TONES))
            if b in VOWELS:
                pos=onset+[p0+i]; onset=[]
                if i+1<len(u) and u[i+1][0]=='n' and not u[i+1][1] and (i+2>=len(u) or u[i+2][0] not in VOWELS):
                    pos.append(p0+i+1); i+=1
                syls.append((pos,tone)); i+=1
            elif tone:
                syls.append((onset+[p0+i],tone)); onset=[]; i+=1
            else:
                onset.append(p0+i); i+=1
        if onset: syls.append((onset,''))
    digits=[''.join(TONE_DIGIT[x] for x in tone) for _,tone in syls]
    return dict(ids=[sym2id[c] for c in chars],pos=[p for p,_ in syls],bases=[''.join(chars[k] for k in p) for p,_ in syls],
                digits=digits,cls=[tone_class(d) for d in digits])
def align(lp,st,extra=4):
    ids=st['ids']; L=len(ids); T=lp.shape[0]
    if L==0 or not st['pos']: return None
    rep=sum(1 for i in range(1,L) if ids[i]==ids[i-1])
    if T<L+rep: return None
    try:
        al,sc=TAF.forced_align(lp[None].float().cpu(),torch.tensor([ids],dtype=torch.int32),blank=0)
        spans=TAF.merge_tokens(al[0],sc[0])
    except Exception:
        return None
    if len(spans)!=L: return None
    s0=[s.start for s in spans]; e0=[s.end for s in spans]; A=[]; B=[]
    for pos in st['pos']:
        a=s0[pos[0]]; nx=pos[-1]+1
        b=s0[nx] if nx<L else min(T,e0[pos[-1]]+extra)
        A.append(int(a)); B.append(int(max(b,a+1)))
    return A,B
