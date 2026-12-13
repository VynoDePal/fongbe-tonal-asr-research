# Budget RTF du verificateur ajuste a la vitesse mesuree : 0.4615 x rtf(rho) / rtf(1.0).
import json,sys
d=json.load(open(sys.argv[1])); print('%.4f'%(0.4615*d[sys.argv[2]]/d['1.0']))
