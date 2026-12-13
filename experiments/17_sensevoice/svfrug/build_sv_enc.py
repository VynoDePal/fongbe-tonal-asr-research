# Cree scripts/sv_enc.py : classes de l encodeur SenseVoiceSmall (lignes 18-579 de model.py officiel, SHA verifie),
# sans les imports FunASR ni le decorateur d enregistrement. Refuse d ecraser un fichier existant.
import hashlib, os, sys
src = 'model/sensevoice_src/model.py'; dst = 'scripts/sv_enc.py'
if os.path.exists(dst) or os.path.exists(dst + '.tmp'): sys.exit('DEJA_PRESENT')
h = hashlib.sha256(open(src, 'rb').read()).hexdigest()
assert h == 'd57f26dd0c914a3613b145b30a91354b2315ddcc978072c24eccae7ff57b1c05', h
NL = chr(10)
L = open(src, encoding='utf-8').read().split(NL)
assert L[17].startswith('class SinusoidalPositionEncoder'), L[17]
assert L[579].startswith('@tables.register(') and 'model_classes' in L[579], L[579]
body = [l for l in L[17:579] if not l.startswith('@tables.')]
assert not any(('import' in l and 'funasr' in l) for l in body)
head = ['# Encodeur SenseVoiceSmall extrait de model.py (FunAudioLLM/SenseVoice, SHA ' + h[:16] + '), sans FunASR.',
        'import math, torch', 'from torch import nn', 'import torch.nn.functional as F', 'from typing import Iterable, Optional', '']
t = NL.join(head + body) + NL
assert '@tables' not in t
compile(t, dst, 'exec')
open(dst + '.tmp', 'w', encoding='utf-8').write(t); os.replace(dst + '.tmp', dst); print('SV_ENC_OK', len(body), 'lignes')
