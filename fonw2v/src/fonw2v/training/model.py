"""omniASR_W2V_300M : architecture large_lv60k de fairseq2 0.6, chargement strict (audit du 8 decembre 2026)."""
from __future__ import annotations

import hashlib

import torch

EXPECTED_PARAMS = 317_390_592


def sha256_file(path, block=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def large_lv60k_config():
    from fairseq2.models.transformer import TransformerNormOrder
    from fairseq2.models.wav2vec2 import Wav2Vec2Config
    c = Wav2Vec2Config()
    e = c.encoder_config
    e.model_dim, e.num_encoder_layers, e.num_encoder_attn_heads, e.ffn_inner_dim = 1024, 24, 16, 4096
    e.dropout_p = 0.0
    c.quantized_dim, c.final_dim = 768, 768
    e.layer_norm_features = False
    e.feature_extractor_bias = True
    e.feature_extractor_layer_norm_convs = True
    e.layer_drop_p = 0.0
    e.norm_order = TransformerNormOrder.PRE
    c.codebook_sampling_temperature = (2.0, 0.1, 0.999995)
    return c


def current_temperature(q):
    mx, mn, dc = q.codebook_sampling_temperature
    return max(mx * dc ** int(q.num_updates), mn)


def build_model(mcfg, state_dict=None, fresh=True):
    """Charge le checkpoint officiel (ou un etat de reprise) en mode strict ; aucune cle ignoree."""
    from fairseq2.models.wav2vec2.factory import create_wav2vec2_model
    info = {}
    if state_dict is None:
        want = mcfg.get("checkpoint_sha256")
        if want:
            got = sha256_file(mcfg["checkpoint"])
            if got != want:
                raise SystemExit("empreinte du checkpoint inattendue : " + got)
            info["checkpoint_sha256"] = got
        ck = torch.load(mcfg["checkpoint"], map_location="cpu", weights_only=True)
        state_dict = ck["model"] if "model" in ck else ck
        info["source"] = mcfg["checkpoint"]
    else:
        info["source"] = "reprise"
    model = create_wav2vec2_model(large_lv60k_config())
    res = model.load_state_dict(state_dict, strict=True)
    n = sum(p.numel() for p in model.parameters())
    if n != EXPECTED_PARAMS:
        raise SystemExit("nombre de parametres inattendu : %d" % n)
    qo = mcfg.get("quantizer_override")
    if qo:
        model.quantizer.codebook_sampling_temperature = tuple(float(v) for v in qo["temperature"])
        if fresh and qo.get("reset_num_updates"):
            model.quantizer.num_updates.zero_()
    info.update(strict=str(res), params=n, num_updates=int(model.quantizer.num_updates),
                temperature=current_temperature(model.quantizer), quantizer_override=qo)
    return model, info


def enable_activation_checkpointing(model):
    from fairseq2.models.wav2vec2.ac import apply_ac_to_wav2vec2
    apply_ac_to_wav2vec2(model, 1)
