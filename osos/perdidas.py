"""Funciones de perdida.

Deteccion: perdida focal para la confianza (Lin et al. 2017) + Smooth L1 para las cajas.
Reidentificacion: triplet batch-hard (Hermans et al. 2017).
"""
import torch
import torch.nn.functional as F


def perdida_focal(logits, objetivo, alfa=0.25, gamma=2.0):
    """logits y objetivo (0/1) del mismo tamano. Devuelve la suma (se normaliza afuera)."""
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, objetivo, reduction="none")
    p_t = p * objetivo + (1 - p) * (1 - objetivo)
    alfa_t = alfa * objetivo + (1 - alfa) * (1 - objetivo)
    return (alfa_t * (1 - p_t) ** gamma * ce).sum()


def perdida_deteccion(deltas, logits, etiquetas, objetivos, alfa=0.25, gamma=2.0, peso_cajas=5.0):
    """
    deltas (B,A,4), logits (B,A) o (B,A,C): salida del modelo.
    etiquetas (B,A): 0 fondo, -1 ignorar, >=1 clase positiva (1 = clase 0, 2 = clase 1, ...).
    objetivos (B,A,4): desplazamientos reales.
    La perdida se divide por el numero de anclas positivas, como en RetinaNet.
    """
    deltas, logits = deltas.float(), logits.float()           # la perdida siempre en FP32 (con AMP)
    validas = etiquetas >= 0
    positivas = etiquetas >= 1
    n_pos = positivas.sum().clamp(min=1).float()
    if logits.ndim == 2:
        l_conf = perdida_focal(logits[validas], positivas[validas].float(), alfa, gamma) / n_pos
    else:
        num_c = logits.shape[-1]
        obj_c = torch.zeros_like(logits)
        if positivas.any():
            cls_idx = (etiquetas[positivas] - 1).clamp(0, num_c - 1)
            obj_c[positivas] = F.one_hot(cls_idx, num_classes=num_c).float()
        l_conf = perdida_focal(logits[validas], obj_c[validas], alfa, gamma) / n_pos
    if positivas.any():
        l_caja = F.smooth_l1_loss(deltas[positivas], objetivos[positivas], beta=1 / 9,
                                  reduction="sum") / n_pos
    else:
        l_caja = deltas.sum() * 0
    total = l_conf + peso_cajas * l_caja
    return total, {"conf": l_conf.item(), "caja": l_caja.item(), "positivas": int(positivas.sum())}


def triplet_batch_hard(emb, ids, margen=0.3):
    """Para cada foto (ancla) usa el positivo mas lejano y el negativo mas cercano del lote.

    emb: (N,D) normalizados; ids: (N,) individuo de cada foto.
    """
    # Distancias a mano con un minimo, para que la raiz no de gradiente NaN cuando la distancia es 0
    d2 = (emb ** 2).sum(1, keepdim=True) + (emb ** 2).sum(1)[None] - 2 * emb @ emb.T
    d = d2.clamp(min=1e-12).sqrt()                             # (N,N)
    mismo = ids[:, None] == ids[None, :]
    eye = torch.eye(len(ids), dtype=torch.bool, device=emb.device)
    d_pos = (d * (mismo & ~eye)).max(dim=1).values
    d_neg = d.masked_fill(mismo, float("inf")).min(dim=1).values
    perdida = F.relu(d_pos - d_neg + margen)
    activos = (perdida > 0).float().mean().item()              # fraccion de tripletas que aun ensenan
    return perdida.mean(), {"activos": activos, "d_pos": d_pos.mean().item(),
                            "d_neg": d_neg[torch.isfinite(d_neg)].mean().item()}


def triplet_semi_hard(emb, ids, margen=0.3):
    """Minado semi-dificil para Estrategia B (sin etiquetas): evita castigar falsos negativos
    cuando dos secuencias distintas corresponden al mismo oso (Propuesta v4, seccion 4.3).
    """
    d2 = (emb ** 2).sum(1, keepdim=True) + (emb ** 2).sum(1)[None] - 2 * emb @ emb.T
    d = d2.clamp(min=1e-12).sqrt()
    mismo = ids[:, None] == ids[None, :]
    eye = torch.eye(len(ids), dtype=torch.bool, device=emb.device)
    d_pos = (d * (mismo & ~eye)).max(dim=1).values             # (N,)
    # Negativos mas lejanos que d_pos (semi-hard); si no hay, usa el negativo mas cercano
    mascara_semi = (~mismo) & (d > d_pos[:, None])
    d_semi = d.masked_fill(~mascara_semi, float("inf")).min(dim=1).values
    d_hard = d.masked_fill(mismo, float("inf")).min(dim=1).values
    d_neg = torch.where(torch.isfinite(d_semi), d_semi, d_hard)
    perdida = F.relu(d_pos - d_neg + margen)
    activos = (perdida > 0).float().mean().item()
    return perdida.mean(), {"activos": activos, "d_pos": d_pos.mean().item(),
                            "d_neg": d_neg[torch.isfinite(d_neg)].mean().item()}
