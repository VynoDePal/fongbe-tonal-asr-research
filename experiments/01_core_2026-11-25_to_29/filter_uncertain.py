import csv
S='/workspace/zindi'
val_spk={r['speaker_id'] for r in csv.DictReader(open(S+'/data/Train_reliable.csv',encoding='utf-8-sig')) if r['recommended_validation']=='1'}
meta={r['id']:r for r in csv.DictReader(open(S+'/data/Train_uncertain.csv',encoding='utf-8-sig'))}
keep=[];h=0.0;excl=0
for p in (0,1):
    for r in csv.DictReader(open(f'{S}/logs/unc_{p}.csv')):
        if r['ser']=='': continue
        if meta[r['id']]['speaker_id'] in val_spk: excl+=1; continue
        if float(r['ser_base'])<=0.20 and float(r['ser'])<=0.40 and float(r['duration'])<=30:
            keep.append(r['id']); h+=float(r['duration'])
open(S+'/scripts/uncertain_keep.txt','w').write('\n'.join(keep))
print('gardees',len(keep),'heures %.1f'%(h/3600),'exclues locuteur val',excl)

