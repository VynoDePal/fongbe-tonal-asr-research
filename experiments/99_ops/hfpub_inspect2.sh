#!/bin/bash
cd /workspace/zindi
echo PROCESSUS $(ps -eo args | grep -c -E "[f]w_dump|[w]nb_prepare|[u]nion_sel|[i]nfer_union|[t]orchrun")
tail -n 4 logs/run_fwu4.log | cut -c1-300
df -h /workspace | tail -1
echo ===== HF
[ -s /root/.cache/huggingface/token ] && echo JETON_PRESENT || echo JETON_ABSENT
cat > /tmp/hf_whoami.py <<"PY"
try:
    from huggingface_hub import HfApi
    import huggingface_hub as h
    api=HfApi(); w=api.whoami()
    print("HF_VERSION",h.__version__)
    print("USER",w.get("name"),"ORGS",[o.get("name") for o in w.get("orgs",[])])
    print("ROLE_JETON",(w.get("auth") or {}).get("accessToken",{}).get("role"))
    for m in api.list_models(author=w["name"]): print("MODEL",m.id,"private" if m.private else "public")
    for c in api.list_collections(owner=w["name"]): print("COLLECTION",c.slug,c.title)
except Exception as e: print("HF_ERREUR",type(e).__name__,str(e)[:300])
PY
python3 -I /tmp/hf_whoami.py; rm -f /tmp/hf_whoami.py
echo ===== SYSTEMES
for d in system_w2vclean_full system_fwu_wcl system_avgsc3h_full system_fwu_fw4 system_xlsr_selCL; do echo $d; ls -la $d | tail -n +2; done
cat system_w2vclean_full/lm.json; echo; cat system_fwu_wcl/sel.json; echo; cat system_xlsr_selCL/sel.json; echo
head -c 1200 system_w2vclean_full/config.json; echo
echo ===== CHECKPOINTS
ls -la runs/w2vclean runs/avgsc3h runs/fwft4 runs/xlsr_ext /workspace/fonw2v/runs/stage3/ckpt_step005000 2>&1
echo ===== SCRIPTS
for f in infer_union.py infer_selx_sc.py infer_w2v_sc.py fw_int8.py omni_sc.py ctc_model.py scctc.py xlsr_int8.py export_w2v_sc.py; do [ -f scripts/$f ] && echo SCRIPT $f $(wc -l < scripts/$f) lignes; done
grep -h -E "^(import|from) " scripts/infer_union.py scripts/infer_w2v_sc.py scripts/fw_int8.py scripts/omni_sc.py scripts/ctc_model.py scripts/scctc.py scripts/xlsr_int8.py 2>/dev/null | sort -u
ls official
pip list 2>/dev/null | grep -i -E "^(torch|transformers|pyctcdecode|kenlm|numpy|soundfile|huggingface)"
echo ===== CONVENTIONS
head -80 data/conventions.md 2>/dev/null
