import os
p="scripts/run_llmsvd_frug.sh"
t=open(p).read()
a="scripts/infer_llmsvd.py"; b="scripts/infer_llmsvd2.py"
n=t.count(a); assert n==2, n
open(p+".tmp","w").write(t.replace(a,b)); os.replace(p+".tmp",p)
print("PATCH_FRUG_OK",n)
