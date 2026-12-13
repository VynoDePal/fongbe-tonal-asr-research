import csv, collections
rows=[]
for p in (0,1):
    rows+=list(csv.DictReader(open(f'/workspace/zindi/logs/unc_{p}.csv')))
rows=[r for r in rows if r['ser']!='']
print('lignes notees',len(rows))
def q(v,ps=(0.1,0.25,0.5,0.75,0.9)):
    v=sorted(v); return ' '.join('p%d=%.3f'%(int(p*100),v[int(p*(len(v)-1))]) for p in ps)
by=collections.defaultdict(list)
for r in rows: by[r['protocol']].append(r)
for pr,rs in sorted(by.items()):
    h=sum(float(r['duration']) for r in rs)/3600
    ser=[float(r['ser']) for r in rs]; base=[float(r['ser_base']) for r in rs]
    tone=[s-b for s,b in zip(ser,base)]
    print('==',pr,len(rs),'lignes %.1fh'%h)
    print('  SER     ',q(ser)); print('  SER base',q(base)); print('  part ton',q(tone))
    for t in (0.15,0.25,0.35,0.5):
        k=[r for r in rs if float(r['ser'])<=t]
        print('   SER<=%.2f garde %d lignes %.1fh'%(t,len(k),sum(float(r['duration']) for r in k)/3600))
print('reference validation generale B1: SER ~0.175')

