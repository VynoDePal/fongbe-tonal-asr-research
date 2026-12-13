# Cree jml_unt_dump_w2v.py et jml_unt_dump_c1b.py a partir des scripts des incertaines : liste --csv deja filtree, chemins absolus.
S='/workspace/zindi/scripts/'
def patch(src,dst):
    t=open(S+src,encoding='utf-8').read()
    reps=[("R=[r for r in csv.DictReader(open(S+'/data/Train_uncertain.csv',encoding='utf-8-sig')) if r['speaker_id'] not in val_spk]","R=list(csv.DictReader(open(a.csv,encoding='utf-8')))"),
          ("sf.read(S+'/data/'+r['audio_path'],dtype='float32')","sf.read(r['audio_path'],dtype='float32')"),
          ("ap.add_argument('--limit',type=int,default=0);","ap.add_argument('--csv',required=True); ap.add_argument('--limit',type=int,default=0);")]
    for a,b in reps:
        assert t.count(a)==1,(src,a); t=t.replace(a,b)
    t='# Copie de %s pour les clips JML non transcrits (--csv, chemins absolus, liste deja filtree).\n'%src+t
    open(S+dst,'x',encoding='utf-8').write(t)
patch('unc_dump_w2v.py','jml_unt_dump_w2v.py'); patch('unc_dump_c1b.py','jml_unt_dump_c1b.py'); print('PATCH_DUMP_OK')
