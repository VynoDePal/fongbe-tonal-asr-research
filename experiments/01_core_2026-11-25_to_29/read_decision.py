import json,sys
d=json.load(open(sys.argv[1]))['decision']
print(d['robust'],d['best_mwer_step'],*d['best_mwer_cfg'])
