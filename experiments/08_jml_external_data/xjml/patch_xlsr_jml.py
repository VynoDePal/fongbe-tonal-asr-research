# Copie de train_xlsr_ext.py avec --extra-csv (clips externes JML, chemins audio absolus).
S='/workspace/zindi/scripts/'; NL=chr(10)
src=open(S+'train_xlsr_ext.py',encoding='utf-8').read()
pa="ap.add_argument('--step-offset',type=int,default=0)"
pb="n0=len(train); train=[x for x in train if x['dur']<=a.max_utt and feasible(x)]"
assert src.count(pa)==1 and src.count(pb)==1, (src.count(pa),src.count(pb))
assert "'path'" in src and 'def item(r)' in src and 'def log(' in src
src=src.replace(pa,pa+NL+"ap.add_argument('--extra-csv',default='')")
add=NL.join(["if a.extra_csv:",
"    EXT=list(csv.DictReader(open(a.extra_csv,encoding='utf-8')))",
"    for r in EXT:",
"        it=item(r); it['path']=r['audio_path']; train.append(it)",
"    log('clips externes',len(EXT))",""])
src=src.replace(pb,add+pb)
src='# Copie de train_xlsr_ext.py avec --extra-csv (clips JML).'+NL+src
open(S+'train_xlsr_jml.py','w',encoding='utf-8').write(src)
print('PATCH_OK')
