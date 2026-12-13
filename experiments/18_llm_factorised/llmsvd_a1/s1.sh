set -u
cd /workspace/zindi
ps -eo args | grep -E '^(python|torchrun|/opt/conda/bin/python)' | grep -q . && { echo PROCESSUS_ACTIF; exit 1; }
F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
[ "$F" -ge 15 ] || { echo DISQUE_INSUFFISANT; exit 1; }
test ! -e model/omniASR-LLM-300M-v2.pt || { echo DEJA_PRESENT; exit 1; }
test ! -e logs/llmsvd_download.log || { echo LOG_PRESENT; exit 1; }
mkdir -p diag_llmsvd logs
setsid nohup bash -c 'cd /workspace/zindi/model && wget -q -c -O omniASR-LLM-300M-v2.pt.part https://dl.fbaipublicfiles.com/mms/omniASR-LLM-300M-v2.pt && echo "703105f3e4612a030110a1ba1ae419d5d4f75c6dc10175a38b2ddbb4bdf3817b  omniASR-LLM-300M-v2.pt.part" | sha256sum -c && mv omniASR-LLM-300M-v2.pt.part omniASR-LLM-300M-v2.pt && echo TELECHARGE_OK' > logs/llmsvd_download.log 2>&1 < /dev/null &
echo DL_LANCE
python3 -I - <<'EOF'
import csv
import sentencepiece as spm
S='/workspace/zindi'
sp=spm.SentencePieceProcessor(model_file=S+'/model/omniASR_tokenizer_written_v2.model')
print('vocab_tokenizer',sp.get_piece_size(),'unk',sp.unk_id())
R=[]; used=set(); unk=0; tot=0
for f in ('Train_reliable','Train_religious'):
    for r in csv.DictReader(open(S+'/data/'+f+'.csv',encoding='utf-8-sig')):
        t=r.get('transcription') or ''
        try: d=float(r['duration'])
        except Exception: continue
        if not t.strip() or d<=0: continue
        ids=sp.encode(t); used.update(ids); unk+=sum(1 for i in ids if i==sp.unk_id()); tot+=len(ids)
        R.append((f,len(ids),len(t),d))
for f in ('Train_reliable','Train_religious'):
    x=sorted(n/d for g,n,c,d in R if g==f); y=sorted(c/n for g,n,c,d in R if g==f)
    sn=sum(n for g,n,c,d in R if g==f); sd=sum(d for g,n,c,d in R if g==f)
    print(f,'clips',len(x),'jetons/s global %.2f med %.2f p90 %.2f p99 %.2f'%(sn/sd,x[len(x)//2],x[int(.9*len(x))],x[int(.99*len(x))]),'car/jeton med %.2f'%y[len(y)//2])
print('jetons_distincts_utilises',len(used),'part_inconnus %.5f'%(unk/max(1,tot)))
EOF
echo ===EVAL; sed -n 1,90p scripts/eval_teacher.py
echo ===TRAIN; sed -n 40,190p scripts/train_teacher.py
echo ===DL; sleep 20; ls -la model/ | grep -i llm; cat logs/llmsvd_download.log
