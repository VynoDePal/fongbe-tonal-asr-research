import csv,os,collections
D='data'
def rows(p): return list(csv.DictReader(open(p,encoding='utf-8')))
def dur(r):
    for k in ('duration','dur'):
        v=r.get(k)
        if v not in ('',None):
            try: return float(v)
            except Exception: pass
    return None
H={}
for n in ('Train_reliable','Train_uncertain','Train_religious','Test'):
    R=rows(D+'/'+n+'.csv'); print('COLS',n,list(R[0].keys()))
    H[n]={r['id']:dur(r) for r in R}
    print('FICHIER',n,'clips',len(R),'heures %.2f'%(sum(dur(r) or 0 for r in R)/3600),'locuteurs',len({r.get('speaker_id') for r in R}))
    if n=='Train_reliable':
        v=[r for r in R if r.get('recommended_validation')=='1']
        print('  dont_validation clips',len(v),'heures %.2f'%(sum(dur(r) or 0 for r in v)/3600))
    if n=='Train_uncertain':
        c=collections.defaultdict(float)
        for r in R: c[r.get('protocol')]+=dur(r) or 0
        print('  par_protocole',{k:round(v/3600,2) for k,v in c.items()})
    if n=='Train_religious':
        v=[r for r in R if r.get('book')=='JDG']
        print('  dont_livre_JDG clips',len(v),'heures %.2f'%(sum(dur(r) or 0 for r in v)/3600))
UNC=H['Train_uncertain']
for p in ('diag_unc/full/sel/train_lam12_m2.csv','diag_jml/jml_extra.csv','diag_jmlpl3h/sel_A/labels_m2.csv','diag_w2vsc4/extra_jml_pl3h.csv'):
    if not os.path.exists(p): print('ABSENT',p); continue
    R=rows(p); print('COLS',p,list(R[0].keys()))
    ds=[dur(r) if dur(r) is not None else UNC.get(r.get('id')) for r in R]
    known=[d for d in ds if d is not None]
    print('FICHIER',p,'clips',len(R),'heures %.2f'%(sum(known)/3600),'sans_duree',len(ds)-len(known))
