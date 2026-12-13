import csv, random
D='/workspace/zindi/data'
rel=[r for r in csv.DictReader(open(D+'/Train_reliable.csv',encoding='utf-8-sig')) if r['recommended_validation']=='1']
bib=[r for r in csv.DictReader(open(D+'/Train_religious.csv',encoding='utf-8-sig')) if r['book']=='JDG']
rg=random.Random(0); g=rg.sample(rel,150); b=rg.sample(bib,45)+sorted(bib,key=lambda r:-float(r['duration']))[:5]
w=csv.writer(open('/workspace/zindi/val_check.csv','w',encoding='utf-8',newline='')); w.writerow(['id','audio_path','transcription'])
for r in g+b: w.writerow([r['id'],r['audio_path'],r['transcription']])
print('lignes',len(g)+len(b),'heures %.2f'%(sum(float(r['duration']) for r in g+b)/3600),'max %.1fs'%max(float(r['duration']) for r in g+b))

