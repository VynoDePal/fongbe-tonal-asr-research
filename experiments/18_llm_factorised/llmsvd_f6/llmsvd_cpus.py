# Choix des CPU : coeur physique le plus haut (avec ses jumeaux) reserve a la mesure de frugalite, le reste a l'entrainement.
import os
def parse(s):
    out=set()
    for p in s.strip().split(','):
        if '-' in p:
            x,y=p.split('-'); out|=set(range(int(x),int(y)+1))
        elif p: out.add(int(p))
    return out
allc=sorted(os.sched_getaffinity(0)); c=max(allc)
sib=parse(open('/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list'%c).read())
train=[x for x in allc if x not in sib]
print(','.join(str(x) for x in sorted(sib)),','.join(str(x) for x in train),min(sib))
