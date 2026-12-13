#!/usr/bin/env python
# Transcription de fichiers audio en fongbe avec le systeme union w2v-BERT 2.0 SC-CTC + FonW2V (CPU, INT8, 1 thread).
# Accepte tout format lu par soundfile (wav, flac, ogg...), n'importe quelle frequence et nombre de canaux :
# l'audio est converti en mono 16 kHz 16 bits, puis passe par src/infer_union.py.
# Usage : python transcribe.py audio1.wav audio2.flac [--output resultats.csv]
import os, sys, csv, wave, argparse, tempfile, subprocess
from math import gcd
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__))

def load_audio(path):
    import soundfile as sf
    x,sr=sf.read(path,dtype='float32',always_2d=True)
    x=x.mean(1)
    if sr!=16000:
        try:
            import torch, torchaudio.functional as AF
            x=AF.resample(torch.from_numpy(np.ascontiguousarray(x)),sr,16000).numpy()
        except ImportError:
            from scipy.signal import resample_poly
            g=gcd(int(sr),16000); x=resample_poly(x,16000//g,int(sr)//g).astype(np.float32)
    return x

def write_wav(path,x):
    y=(np.clip(x,-1.0,1.0)*32767.0).astype('<i2')
    with wave.open(path,'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(y.tobytes())

def main():
    ap=argparse.ArgumentParser(description='Transcription fongbe (w2v-BERT SC-CTC + FonW2V, union des N-best, KenLM).')
    ap.add_argument('audio',nargs='+',help='fichiers audio a transcrire')
    ap.add_argument('--output',default='',help='fichier CSV de sortie (colonnes file, transcription)')
    a=ap.parse_args()
    with tempfile.TemporaryDirectory() as td:
        rows=[]
        for k,p in enumerate(a.audio):
            name='a%05d.wav'%k
            write_wav(os.path.join(td,name),load_audio(p))
            rows.append((str(k),name,p))
        cin=os.path.join(td,'in.csv'); cout=os.path.join(td,'out.csv')
        with open(cin,'w',newline='',encoding='utf-8') as f:
            w=csv.writer(f); w.writerow(['id','audio_path'])
            for i,n,_ in rows: w.writerow([i,n])
        cmd=[sys.executable,os.path.join(HERE,'src','infer_union.py'),'--csv',cin,'--root',td,'--output',cout,
             '--weights',os.path.join(HERE,'w2vclean'),'--fw',os.path.join(HERE,'fonw2v')]
        subprocess.run(cmd,check=True)
        res={r['id']:r['transcription'] for r in csv.DictReader(open(cout,encoding='utf-8'))}
    out=[(p,res.get(i,'')) for i,_,p in rows]
    if a.output:
        with open(a.output,'w',newline='',encoding='utf-8') as f:
            w=csv.writer(f); w.writerow(['file','transcription'])
            for p,t in out: w.writerow([p,t])
    for p,t in out: print(p+'\t'+t)

if __name__=='__main__': main()
