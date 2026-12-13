P='/workspace/zindi/scripts/compare_steps.py'
NL=chr(10)
src=open(P,encoding='utf-8').read()
old="xs=sorted(D['xlsr'])"
if 'xlsr_ext' in src:
    print('DEJA_PATCHE')
else:
    assert src.count(old)==1
    add=NL.join(["fx=os.path.join(S,'xlsr_ext','metrics.jsonl')",
    "if os.path.exists(fx):",
    "    for l in open(fx):",
    "        try: d=json.loads(l)",
    "        except Exception: continue",
    "        g=d['general']['score']; rr=d['religious']['score']; D['xlsr'][int(d['step'])]=(g,rr,g+0.5*rr)",
    old])
    open(P,'w',encoding='utf-8').write(src.replace(old,add))
    print('PATCH_OK')
