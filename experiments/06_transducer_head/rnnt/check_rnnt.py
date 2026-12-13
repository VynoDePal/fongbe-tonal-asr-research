# Verifie la disponibilite de la perte RNN-T (torchaudio) sur GPU.
import torch
print('torch', torch.__version__)
try:
    import torchaudio, torchaudio.functional as AF
    print('torchaudio', torchaudio.__version__, 'rnnt_loss', hasattr(AF, 'rnnt_loss'))
    lg = torch.randn(2, 10, 5, 37, device='cuda', requires_grad=True)
    tg = torch.randint(1, 37, (2, 4), dtype=torch.int32, device='cuda')
    l = AF.rnnt_loss(lg, tg, torch.tensor([10, 8], dtype=torch.int32, device='cuda'), torch.tensor([4, 3], dtype=torch.int32, device='cuda'), blank=0, reduction='mean')
    l.backward(); print('rnnt_ok', float(l), float(lg.grad.abs().sum()) > 0)
except Exception as e:
    print('RNNT_KO', type(e).__name__, e)
