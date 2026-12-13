# Cree train_xlsr_ext.py : copie de train_xlsr.py avec --init (reprise d'un checkpoint) et --step-offset (numerotation cumulee).
P='/workspace/zindi/scripts/'
NL=chr(10)
src=open(P+'train_xlsr.py',encoding='utf-8').read()
a="ap.add_argument('--base',default=S+'/model/xls-r-300m')"
b='model.freeze_feature_encoder()'
c="f.write(json.dumps({'step':step,"
d="log('EVAL pas',step,"
for s in (a,b,c,d): assert src.count(s)==1, s
src=src.replace(a,a+NL+"ap.add_argument('--init',default='')"+NL+"ap.add_argument('--step-offset',type=int,default=0)")
src=src.replace(b,'if a.init:'+NL+"    model.load_state_dict(torch.load(a.init,map_location='cpu',weights_only=False)['model']); log('init depuis',a.init)"+NL+b)
src=src.replace(c,"f.write(json.dumps({'step':step+a.step_offset,'local_step':step,")
src=src.replace(d,"log('EVAL pas',step,'cumul',step+a.step_offset,")
src='# Copie de train_xlsr.py avec --init et --step-offset.'+NL+src
open(P+'train_xlsr_ext.py','w',encoding='utf-8').write(src)
print('COPIE_OK')
