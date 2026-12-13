# Comptage des unites produites par plusieurs tokenizers sur les transcriptions fongbe (lecture seule) :
# omni (SentencePiece omniASR_tokenizer_written_v2) ; fontok_ton (fon-tok v1.0 dataJML : graphemes avec tons, digraphes gb/kp/ny) ;
# fontok_sans_ton (FonTokenizer : sans tons, inutilisable seul pour la competition) ; syl_ton (syllabes tonales, syllabify officiel).
import sys,csv,json,unicodedata,collections
S='/workspace/zindi'
for p in (S+'/official',S+'/ext/fon_tok_v1'):
    if p not in sys.path: sys.path.insert(0,p)
from fon_tok import acoustic, clusters, detonalize
from syllabify import syllables
import sentencepiece as spm
SP=spm.SentencePieceProcessor(model_file=S+'/model/omniASR_tokenizer_written_v2.model')
TOKS=('omni','fontok_ton','fontok_sans_ton','syl_ton')
def units(t,tok):
    if tok=='omni': return SP.encode(t or '')
    a=acoustic(t or '')
    if tok=='fontok_ton': return clusters(a)
    if tok=='fontok_sans_ton': return clusters(detonalize(a))
    if tok=='syl_ton':
        out=[]
        for w in a.split():
            for j,(b,tn) in enumerate(syllables(w)):
                out.append(('_' if j==0 else '')+unicodedata.normalize('NFC',str(b))+'|'+str(tn))
        return out
    raise ValueError(tok)
def count(t,tok): return len(units(t,tok))
def main(out):
    C={k:collections.Counter() for k in TOKS}; R=[]; miss=0; nw=0
    for f in ('Train_reliable','Train_religious'):
        for r in csv.DictReader(open(S+'/data/'+f+'.csv',encoding='utf-8-sig')):
            t=r.get('transcription') or ''
            try: d=float(r['duration'])
            except Exception: continue
            if not t.strip() or d<=0: continue
            c={}
            for k in TOKS:
                u=units(t,k); c[k]=len(u); C[k].update(u)
            R.append((f,d,c))
            for w in acoustic(t).split():
                nw+=1
                base=''.join(unicodedata.normalize('NFC',str(b)) for b,_ in syllables(w))
                if base!=unicodedata.normalize('NFC',detonalize(w)): miss+=1
    res=dict(vocab={k:len(C[k])+4 for k in TOKS},vocab_frequent_100={k:sum(1 for v in C[k].values() if v>=100) for k in TOKS},
             syl_mots_non_reconstruits=round(miss/max(1,nw),4),groupes={})
    for f in ('Train_reliable','Train_religious'):
        X=[(d,c) for g,d,c in R if g==f]; dur=sum(d for d,_ in X); g={}
        no=sum(c['omni'] for _,c in X)
        for k in TOKS:
            n=sum(c[k] for _,c in X); v=sorted(c[k]/d for d,c in X)
            g[k]=dict(par_s=round(n/dur,2),med=round(v[len(v)//2],2),p99=round(v[int(.99*len(v))],2),ratio_vs_omni=round(n/no,3))
        res['groupes'][f]=dict(clips=len(X),**g)
    json.dump(res,open(out,'w'),indent=1,ensure_ascii=False); print('COMPTE',json.dumps(res,ensure_ascii=False))
if __name__=='__main__': main(sys.argv[1])
