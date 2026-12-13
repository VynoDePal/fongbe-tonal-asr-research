# Creation des depots (prives) et envoi. Le jeton n'est jamais affiche.
from huggingface_hub import HfApi
api=HfApi(); user=api.whoami()['name']
H='/workspace/hfpub'
SLUG='VynoDePal/fongbe-asr-modeles-fon-6ac07396a938f1359f5983cf'
R=[('fongbe-tonal-asr-union','Systeme complet CPU INT8 : w2v-BERT 2.0 SC-CTC + FonW2V, union des N-best + KenLM. 0,068408 au classement public Zindi.'),
   ('fongbe-w2v-bert-2.0-sc-ctc','w2v-BERT 2.0 InterCTC + Self-Conditioned CTC pour le fongbe tonal, poids FP32.'),
   ('fonw2v-300m','FonW2V : omniASR_W2V_300M pre-entraine sur ~491 h de fongbe, et sa version affinee CTC.')]
for name,note in R:
    rid=user+'/'+name
    api.create_repo(rid,repo_type='model',private=True,exist_ok=True)
    api.upload_folder(folder_path=H+'/'+name,repo_id=rid,repo_type='model',commit_message='Publication initiale : poids, code et documentation')
    info=api.model_info(rid,files_metadata=True)
    print('DEPOT',rid,'prive',info.private,'fichiers',len(info.siblings),'taille_Mo',round(sum((s.size or 0) for s in info.siblings)/1e6,1),flush=True)
    try:
        api.add_collection_item(SLUG,item_id=rid,item_type='model',note=note,exists_ok=True); print('COLLECTION_AJOUT',rid,flush=True)
    except Exception as e: print('COLLECTION_ERREUR',rid,type(e).__name__,str(e)[:200],flush=True)
c=api.get_collection(SLUG); print('COLLECTION',c.title,[i.item_id for i in c.items],flush=True)
print('UPLOAD_OK',flush=True)
