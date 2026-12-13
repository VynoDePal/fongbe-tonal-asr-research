import json,sys
L=[json.loads(l) for l in open(sys.argv[1]) if l.startswith("{")]
L.sort(key=lambda d:d["general"]+0.5*d["religieux"])
print("configurations",len(L))
for d in L[:12]: print(d["lm"],d["alpha"],d["beta"],d["beam"],d["general"],d["religieux"],d["dec_rtf"])
print("meilleur general",min(L,key=lambda d:d["general"]))
print("meilleur religieux",min(L,key=lambda d:d["religieux"]))
print("glouton",[d for d in L if d["lm"]=="none"])
