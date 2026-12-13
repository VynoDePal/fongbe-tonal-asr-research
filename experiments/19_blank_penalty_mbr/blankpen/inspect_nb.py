import pickle
for f in ['diag_avgsc/nb_avgsc3h.pkl','diag_avgsc/sel_avgsc3h.pkl']:
    D=pickle.load(open(f,'rb'))
    print('==',f,type(D).__name__)
    if isinstance(D,dict):
        for k,v in D.items():
            if isinstance(v,list):
                print(' key',k,'list',len(v))
                x=v[0] if v else None
                if isinstance(x,dict):
                    for kk,vv in x.items():
                        if isinstance(vv,str): s='<str len %d>'%len(vv)
                        elif isinstance(vv,list) and vv and isinstance(vv[0],(tuple,list)): s='list[%d] of tuple %s'%(len(vv),[type(e).__name__ for e in vv[0]])
                        elif isinstance(vv,list) and vv and isinstance(vv[0],dict): s='list[%d] of dict keys %s'%(len(vv),list(vv[0].keys()))
                        elif isinstance(vv,list): s='list[%d] of %s'%(len(vv),type(vv[0]).__name__ if vv else '-')
                        elif hasattr(vv,'shape'): s='array %s %s'%(vv.shape,vv.dtype)
                        else: s=repr(vv)[:80]
                        print('   ',kk,type(vv).__name__,s)
                else: print('  elem',type(x).__name__)
            elif hasattr(v,'shape'): print(' key',k,'array',v.shape,v.dtype)
            else: print(' key',k,type(v).__name__,repr(v)[:200])
    elif isinstance(D,list): print(' list',len(D),type(D[0]).__name__)
