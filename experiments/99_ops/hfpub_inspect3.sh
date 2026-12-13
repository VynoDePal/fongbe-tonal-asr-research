#!/bin/bash
cd /workspace/zindi/scripts
echo ===== infer_w2v_sc.py; cat infer_w2v_sc.py
echo ===== scctc.py; cat scctc.py
echo ===== ctc_model.py head; head -33 ctc_model.py
echo ===== export_w2v_sc.py; cat export_w2v_sc.py
echo ===== chemins; grep -n "/workspace" infer_union.py infer_w2v_sc.py scctc.py fw_int8.py omni_sc.py ctc_model.py
echo ===== libs; python3 -I -c "import safetensors;print(safetensors.__version__)" 2>&1; python3 -V
cat ../system_w2vclean_full/preprocessor_config.json; echo; cat ../system_fwu_wcl/config.json; echo; cat ../system_fwu_fw4/sel.json; echo
head -3 ../val_check.csv; wc -l ../val_check.csv
