from huggingface_hub import HfApi
api = HfApi()
c = api.get_collection('VynoDePal/fongbe-asr-modeles-fon-6ac07396a938f1359f5983cf')
print('COLL', c.title, 'private', c.private)
for i in c.items:
    print('ITEM', i.item_type, i.item_id)
for n in ['fongbe-tonal-asr-union', 'fongbe-w2v-bert-2.0-sc-ctc', 'fonw2v-300m']:
    m = api.model_info('VynoDePal/' + n)
    print('REPO', n, 'private', m.private, 'files', sorted(s.rfilename for s in m.siblings))
