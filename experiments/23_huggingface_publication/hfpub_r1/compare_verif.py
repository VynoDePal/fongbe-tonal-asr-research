import csv,sys
a=[r['transcription'] for r in csv.DictReader(open(sys.argv[1],encoding='utf-8'))]
b=[r['transcription'] for r in csv.DictReader(open(sys.argv[2],encoding='utf-8'))]
same=sum(x==y for x,y in zip(a,b))
print('VERIF clips_systeme',len(a),'clips_paquet',len(b),'identiques',same,flush=True)
sys.exit(0 if len(a)==len(b) and same==len(a) else 1)
