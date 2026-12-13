"""Taux d'apprentissage : warmup lineaire puis decroissance cosinus, calcule a partir du pas (aucun etat)."""
import math


def lr_at(step, planned, peak, warmup_frac, min_ratio=0.0):
    """step : indice (0, 1, ...) de la mise a jour a effectuer."""
    warm = max(1, int(round(warmup_frac * planned)))
    if step < warm:
        return peak * (step + 1) / warm
    prog = min(1.0, (step - warm) / max(1, planned - warm))
    return peak * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))
