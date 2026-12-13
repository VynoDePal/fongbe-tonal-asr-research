# Clips JML nouveaux (textes absents de Zindi) pour l'entrainement : exclut les locuteurs de la validation Zindi et les
# transcriptions avec chiffres ; verifie chaque WAV (16 kHz, mono, duree). Ecrit aussi les phrases pour le modele de langue.
import os,csv,sys,json,wave,unicodedata
sys.path.insert(0,'/workspace/zindi/official')
from syllabify import tonal_target
J='/workspace/ext/jml'; S='/workspace/zindi/data'; O='/workspace/zindi/diag_jml'
def rows(p): return list(csv.DictReader(open(p,encoding='utf-8-sig')))
def norm(t): return ' '.join(unicodedata.normalize('NFC',t or '').split())
rel=rows(S+'/Train_reliable.csv'); tr=rows(J+'/transcribed.csv')
ZT=set(norm(r['transcription']) for r in rel)
sv={r['speaker_id'] for r in rel if r['recommended_validation']=='1'}
ex=[r for r in tr if norm(r['transcription']) not in ZT]
dig=[r for r in ex if any(c.isdigit() for c in r['transcription'])]
keep=[]; bad=0
for r in ex:
    if any(c.isdigit() for c in r['transcription']): continue
    if not tonal_target(r['transcription']).strip(): bad+=1; continue
    keep.append(r)
lm=[' '.join(tonal_target(r['transcription']).split()) for r in keep]
train=[r for r in keep if r['speaker_id'] not in sv]
out=[]; err=0
for r in train:
    p=os.path.join(J,'x67',r['audio_path'])
    with wave.open(p) as w:
        sr=w.getframerate(); ch=w.getnchannels(); d=w.getnframes()/sr
    if sr!=16000 or ch!=1 or abs(d-float(r['duration']))>0.05: err+=1; continue
    out.append(dict(id=r['id'],audio_path=p,transcription=r['transcription'],duration='%.3f'%d,speaker_id=r['speaker_id']))
os.makedirs(O,exist_ok=True)
with open(O+'/jml_extra.csv','w',encoding='utf-8',newline='') as f:
    wr=csv.DictWriter(f,fieldnames=['id','audio_path','transcription','duration','speaker_id']); wr.writeheader(); wr.writerows(out)
open(O+'/jml_lm_lines.txt','w',encoding='utf-8').write(chr(10).join(l for l in lm if l)+chr(10))
print(json.dumps(dict(nouveaux=len(ex),avec_chiffres=len(dig),vides=bad,locuteurs_validation=sum(1 for r in keep if r['speaker_id'] in sv),wav_rejetes=err,clips_entrainement=len(out),heures=round(sum(float(r['duration']) for r in out)/3600,2),phrases_lm=len(lm),phrases_lm_uniques=len(set(lm)))),flush=True)
