# Moyenne de poids de deux checkpoints OmniSC (meme architecture, meme normalisation audio). w = poids du premier.
# Usage : fw_avg.py ckpt_a ckpt_b w sortie
import os,sys,torch
A_,B_,w,OUT=sys.argv[1],sys.argv[2],float(sys.argv[3]),sys.argv[4]
if os.path.exists(OUT): sys.exit('sortie deja presente : '+OUT)
A=torch.load(A_,map_location='cpu',weights_only=False); B=torch.load(B_,map_location='cpu',weights_only=False)
assert A['omni_sc']==B['omni_sc'] and A['vocab']==B['vocab'] and A['syl_vocab']==B['syl_vocab'],'architectures differentes'
assert bool(A['args'].get('no_norm',False))==bool(B['args'].get('no_norm',False)),'normalisation differente'
sa,sb=A['model'],B['model']; assert sa.keys()==sb.keys()
m={k:((w*sa[k].float()+(1-w)*sb[k].float()).to(sa[k].dtype) if sa[k].is_floating_point() else sb[k]) for k in sb}
ck={k:v for k,v in B.items() if k not in ('general','religious','model')}
ck['model']=m; ck['avg']=dict(a=A_,b=B_,w_a=w)
os.makedirs(os.path.dirname(OUT),exist_ok=True)
torch.save(ck,OUT+'.tmp'); os.replace(OUT+'.tmp',OUT)
print('MOYENNE',A_,w,B_,1-w,'cles',len(m),flush=True)
