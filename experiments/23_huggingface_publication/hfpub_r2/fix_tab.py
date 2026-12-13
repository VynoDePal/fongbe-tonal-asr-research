p='/workspace/hfpub/fongbe-tonal-asr-union/transcribe.py'
t=open(p).read(); n=t.count("'\\t'")
assert n==1,n
open(p,'w').write(t.replace("'\\t'","'\t'")); print('TAB_CORRIGE')
