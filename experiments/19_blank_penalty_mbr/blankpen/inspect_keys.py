import pickle,collections,math
D=pickle.load(open('diag_avgsc/nb_avgsc3h.pkl','rb'))['items']
C=collections.Counter(); N=0; pos=collections.Counter(); nh=collections.Counter(); vals=collections.defaultdict(list)
for x in D:
    nh[len(x['hyps'])]+=1
    for j,h in enumerate(x['hyps']):
        N+=1; C[tuple(sorted(h.keys()))]+=1
        if 'comb32' not in h: pos[j]+=1
        for k in ('rank32','logit32','comb32','ctc','lmU','nw','noov','oovc'):
            v=h.get(k)
            if isinstance(v,(int,float)) and not (isinstance(v,float) and math.isinf(v)): vals[k].append(v)
            elif v is not None and isinstance(v,float): vals[k+'_inf'].append(1)
print('hyps',N); print('nb_hyps_par_clip',sorted(nh.items()))
for k,v in C.most_common(): print('KEYS',v,k)
print('sans_comb32_par_rang',sorted(pos.items()))
for k,v in vals.items(): print('VAL',k,len(v),round(min(v),3),round(max(v),3))
