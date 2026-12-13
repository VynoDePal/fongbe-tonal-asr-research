# Convertit un fichier val_logprobs (3590 clips de validation) en shards lp_XX.pkl au format des dumps JML, tries par id,
# pour calibrer les marges de pseudo-etiquetage sur des clips a reference connue ; ecrit optionnellement un CSV pour jml_unt_select.py.
import sys,os,csv,pickle
src,dst,n=sys.argv[1],sys.argv[2],int(sys.argv[3]); out_csv=sys.argv[4] if len(sys.argv)>4 else ''
D=pickle.load(open(src,'rb')); it=sorted(D['items'],key=lambda x:x['id'])
assert len({x['id'] for x in it})==len(it)
os.makedirs(dst,exist_ok=True)
for k in range(n):
    rows=[dict(id=x['id'],protocol=x['group'],speaker='VAL',dur=float(x['dur']),ref=x['ref'] or '',lp=x['lp']) for x in it[k::n]]
    pickle.dump({'vocab':D['vocab'],'items':rows},open(os.path.join(dst,'lp_%02d.pkl'%k),'wb'))
if out_csv:
    with open(out_csv,'w',encoding='utf-8',newline='') as f:
        w=csv.writer(f); w.writerow(['id','audio_path','transcription','speaker_id','duration','protocol'])
        for x in it: w.writerow([x['id'],'',x['ref'] or '','VAL','%.3f'%x['dur'],x['group']])
print('VAL_SHARDS',src,len(it),n,flush=True)
