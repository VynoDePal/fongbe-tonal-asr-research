import sys
s=open(sys.argv[1],encoding='utf-8').read()
a="ap.add_argument('--procs',type=int,default=15)"; b="D=pickle.load(open(O+'/val_logprobs.pkl','rb'))"
assert s.count(a)==1 and s.count(b)==1
s=s.replace(a,a+"; ap.add_argument('--pkl',default='/workspace/zindi/lm/val_logprobs.pkl')").replace(b,"D=pickle.load(open(A.pkl,'rb'))")
open(sys.argv[2],'w',encoding='utf-8').write(s); print('patch ok')
