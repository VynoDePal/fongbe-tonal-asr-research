import sys
p=sys.argv[1]; s=open(p,encoding='utf-8').read()
if '--nbest-alpha' not in s:
    rep=[("ap.add_argument('--procs',type=int,default=14)","ap.add_argument('--nbest-alpha',type=float,default=0.5); ap.add_argument('--procs',type=int,default=14)"),
         ("sorted(set(ALPHAS+[0.5]))","sorted(set(ALPHAS+[A.nbest_alpha]))"),
         ("d5=G['d'][0.5]","d5=G['d'][A.nbest_alpha]"),
         ("'| lm0.5',o['lm0.5']['composite']","'| lm_nbest',o['lm%g'%A.nbest_alpha]['composite']")]
    for a,b in rep:
        assert s.count(a)==1,(a,s.count(a)); s=s.replace(a,b)
    open(p,'w',encoding='utf-8').write(s)
print('PATCH_OK',p)
