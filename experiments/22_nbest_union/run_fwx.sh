#!/bin/bash
# Essai : a3h (N-best KenLM AJ_5) verifie par XLS-R INT8 et FonW2V fwft4 (FP32) combines. Fusion des log-probabilites trame par
# trame (poids W pour XLS-R), renormalisee, puis meme script de selection (reglage sur 1000 clips) et bootstrap face a a3h + XLS-R.
# Reference : fwft4 seul comme verificateur. Aucun checkpoint ni soumission modifie.
set -u
cd /workspace/zindi || exit 1
export PYTHONUNBUFFERED=1
O=diag_fwx
[ -e $O/done ] && { echo DEJA_FAIT; exit 1; }
for f in lm/val_logprobs_xlsr_ext_int8.pkl lm/val_logprobs_fwft4.pkl diag_avgsc/nb_avgsc3h.pkl diag_avgsc/sel_avgsc3h.pkl scripts/sel_avg70_v.py scripts/cmp_align.py; do [ -s $f ] || { echo ABSENT $f; exit 1; }; done
ps -eo args | grep -E 'torchrun|fw_train_ft|sel_avg70|measure_frugality' | grep -v grep && { echo PROCESSUS_ACTIF; exit 1; }
mkdir -p $O
F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
[ $F -ge 1 ] || { echo DISQUE_INSUFFISANT; exit 1; }
[ -s $O/inputs_sha256.txt ] || sha256sum lm/val_logprobs_xlsr_ext_int8.pkl lm/val_logprobs_fwft4.pkl diag_avgsc/nb_avgsc3h.pkl diag_avgsc/sel_avgsc3h.pkl > $O/inputs_sha256.txt
[ -s $O/fuse_lp.py ] || cat > $O/fuse_lp.py <<'PY'
import sys,os,pickle,numpy as np
A,B,W,OUT=sys.argv[1],sys.argv[2],float(sys.argv[3]),sys.argv[4]
if os.path.exists(OUT): sys.exit('sortie deja presente : '+OUT)
DA=pickle.load(open(A,'rb')); DB=pickle.load(open(B,'rb'))
assert DA['vocab']==DB['vocab'],'vocabulaires differents'
LB={x['id']:x for x in DB['items']}
out=[];diff=0;maxd=0;miss=0
for x in DA['items']:
    y=LB.get(x['id'])
    if y is None: miss+=1; continue
    a=x['lp'].astype(np.float32); b=y['lp'].astype(np.float32)
    d=abs(len(a)-len(b)); diff+=int(d>0); maxd=max(maxd,d)
    T=min(len(a),len(b)); z=W*a[:T]+(1-W)*b[:T]
    z=z-np.logaddexp.reduce(z,axis=-1,keepdims=True)
    out.append(dict(x,lp=z.astype(np.float16)))
pickle.dump({'vocab':DA['vocab'],'items':out},open(OUT+'.tmp','wb')); os.replace(OUT+'.tmp',OUT)
print('FUSION',W,'clips',len(out),'absents',miss,'longueurs_differentes',diff,'ecart_max',maxd,flush=True)
PY
echo DEBUT $(date -u +%H:%M:%S)
sel(){
  N=$1; LP=$2; RTF=$3
  [ -s $O/sel_$N.pkl ] || taskset -c 0-13 python -I scripts/sel_avg70_v.py --nb diag_avgsc/nb_avgsc3h.pkl --lp $LP --rtf-kd $RTF --out $O/sel_$N.json --dump $O/sel_$N.pkl --procs 12 > logs/fwx_sel_$N.log 2>&1 || { echo SEL_KO $N; tail -n 15 logs/fwx_sel_$N.log; return 1; }
  echo CHOIX $N rtf_verif $RTF; grep CHOIX logs/fwx_sel_$N.log | head -n 1 | cut -c1-900
  python -I scripts/cmp_align.py diag_avgsc/sel_avgsc3h.pkl $O/sel_$N.pkl $O/cmp_$N.json > logs/fwx_cmp_$N.log 2>&1 || { echo CMP_KO $N; return 1; }
  python3 -I -c "import json;d=json.load(open('$O/cmp_$N.json'));print('VS_A3H_XLSR $N', json.dumps({k:d[k] for k in ('nouveau_choix_vs_ancien_A',) if k in d}), 'test_nouveau', json.dumps(d['best_e']['nouveau']['test']), 'test_ancien', json.dumps(d['best_e']['ancien']['test']))"
}
sel fw4 lm/val_logprobs_fwft4.pkl 0.5623 || exit 1
for W in 0.5 0.7 0.3; do
  N=fx$(echo $W | tr -d .)
  [ -s $O/lp_$N.pkl ] || python3 -I $O/fuse_lp.py lm/val_logprobs_xlsr_ext_int8.pkl lm/val_logprobs_fwft4.pkl $W $O/lp_$N.pkl > logs/fwx_fuse_$N.log 2>&1 || { echo FUSE_KO $N; tail -n 10 logs/fwx_fuse_$N.log; exit 1; }
  grep FUSION logs/fwx_fuse_$N.log
  sel $N $O/lp_$N.pkl 1.0238 || exit 1
done
sel fx05u $O/lp_fx05.pkl 0.4615 || exit 1
sha256sum -c $O/inputs_sha256.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
df -h /workspace | tail -n 1
touch $O/done; echo FIN_TOUT $(date -u +%H:%M:%S)
