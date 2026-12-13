# Log-probabilites de validation (format val_logprobs.pkl) d'un SenseVoiceSmall affine (train_sv.py). Sources en lecture seule.
# Usage : dump_val_sv.py export best.pt DOSSIER_INT8 | dump_val_sv.py gpu best.pt sortie.pkl | dump_val_sv.py int8 DOSSIER_INT8 sortie.pkl PROCS
import os, sys, csv, json, pickle
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch, soundfile as sf, torch.nn.functional as F
import sv_fon as SF
import sv_int8 as SVI
S = '/workspace/zindi'
def items():
    rows = lambda f: list(csv.DictReader(open(f'{S}/data/{f}.csv', encoding='utf-8-sig')))
    return [('general', r) for r in rows('Train_reliable') if r['recommended_validation'] == '1'] + [('religieux', r) for r in rows('Train_religious') if r['book'] == 'JDG']
def read(p):
    w, sr = sf.read(p, dtype='float32')
    if w.ndim > 1: w = w.mean(1)
    assert sr == 16000, sr
    return w
M = None; C = None
def _init(d):
    global M, C
    torch.set_num_threads(1); M, C = SF.load_lowmem(d)
def _work(a):
    j, p = a
    return j, SF.logprobs(M, C, read(p)).numpy().astype(np.float16)
def save(voc, IT, LP, out):
    assert not os.path.exists(out), out
    res = [dict(id=r['id'], group=g, ref=r['transcription'] or '', dur=float(r['duration']), lp=lp) for (g, r), lp in zip(IT, LP)]
    pickle.dump({'vocab': voc, 'items': res}, open(out + '.tmp', 'wb')); os.replace(out + '.tmp', out); print('FIN', len(res), flush=True)
def main():
    mode = sys.argv[1]
    if mode == 'export':
        SF.export(sys.argv[2], sys.argv[3], S + '/model/SenseVoiceSmall'); return
    IT = items()
    if mode == 'gpu':
        ck = torch.load(sys.argv[2], map_location='cpu', weights_only=False); voc = ck['vocab']
        print('pas', ck.get('step'), 'general', ck.get('general'), 'religieux', ck.get('religious'), flush=True)
        m = SF.build(ck).cuda().eval(); del ck
        cm = SVI.load_cmvn(S + '/model/SenseVoiceSmall/am.mvn'); LP = []
        with torch.no_grad():
            for j, (g, r) in enumerate(IT):
                x = SVI.features(read(S + '/data/' + r['audio_path']), cm).cuda(); n = torch.tensor([x.shape[1]], device='cuda')
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    lg, _, _ = m(x, n)
                LP.append(F.log_softmax(lg[0].float(), -1).cpu().numpy().astype(np.float16))
                if j % 500 == 0: print('fait', j, len(IT), flush=True)
        save(voc, IT, LP, sys.argv[3])
    elif mode == 'int8':
        d = sys.argv[2]; voc = json.load(open(os.path.join(d, 'vocab.json'), encoding='utf-8')); procs = int(sys.argv[4])
        import multiprocessing as mp
        LP = [None] * len(IT)
        with mp.get_context('spawn').Pool(procs, initializer=_init, initargs=(d,)) as pool:
            for k, (j, lp) in enumerate(pool.imap_unordered(_work, [(j, S + '/data/' + r['audio_path']) for j, (g, r) in enumerate(IT)], chunksize=8)):
                LP[j] = lp
                if k % 500 == 0: print('fait', k, len(IT), flush=True)
        assert all(x is not None for x in LP)
        save(voc, IT, LP, sys.argv[3])
    else:
        sys.exit('mode inconnu')
if __name__ == '__main__': main()
