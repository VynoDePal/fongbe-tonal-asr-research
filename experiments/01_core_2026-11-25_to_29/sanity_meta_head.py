import sys, csv, torch, soundfile as sf, sentencepiece as spm
sys.path.insert(0,'/workspace/zindi/scripts'); from ctc_model import CTCModel
sd=torch.load('/workspace/zindi/model/omniASR-CTC-300M-v2.pt',map_location='cpu',weights_only=False)['model']
m=CTCModel(10288,drop=0.0,mask_prob=0.0); m.load_meta(sd,keep_head=True); m=m.cuda().eval()
sp=spm.SentencePieceProcessor(model_file='/workspace/zindi/model/omniASR_tokenizer_written_v2.model')
print('sp vocab',sp.get_piece_size(),'ids 0..3',[sp.id_to_piece(i) for i in range(4)])
rows=list(csv.DictReader(open('/workspace/zindi/data/Train_reliable.csv',encoding='utf-8-sig')))[:4]
for r in rows:
    w,sr=sf.read('/workspace/zindi/data/'+r['audio_path'],dtype='float32'); assert sr==16000
    w=torch.tensor(w); w=(w-w.mean())/(w.std()+1e-7)
    with torch.no_grad(): lg,fl=m(w[None].cuda(),torch.tensor([len(w)]).cuda())
    ids=lg[0].argmax(-1).tolist(); out=[]; prev=-1
    for i in ids:
        if i!=prev and i!=0: out.append(i)
        prev=i
    print('REF',r['transcription'][:90]); print('HYP',sp.decode([i for i in out if i<sp.get_piece_size()])[:90]); print('ids uniques',sorted(set(out))[:5])

