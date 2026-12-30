"""Metricas que no dependen de PyTorch.

Deteccion (ademas del mAP de pycocotools):
  - umbral de confianza elegido en validacion (maximo F1 por caja con IoU 0.5, como la curva F1
    de Ultralytics que uso la tesis),
  - Precision, Recall y F1 por caja a ese umbral,
  - por foto: fotos con oso detectadas y falsas alarmas en fotos sin oso (tabla de la tesis).
Reidentificacion: Rank-1, Rank-5 y mAP; agrupamiento: ARI, NMI y Silhouette.

Formato de predicciones: dict nombre_foto -> (cajas xyxy (N,4), puntajes (N,))
Formato de verdad:       dict nombre_foto -> cajas xyxy (M,4)  (M = 0 si no hay oso)
"""
import numpy as np

from .cajas import iou_matriz


def emparejar(preds, gts, iou_umbral=0.5):
    """Marca cada deteccion como acierto (TP) o error (FP), emparejando de mayor a menor puntaje."""
    puntajes, aciertos = [], []
    total_gt = 0
    for nombre, gt in gts.items():
        gt = np.asarray(gt, np.float32).reshape(-1, 4)
        total_gt += len(gt)
        cajas, p = preds.get(nombre, (np.zeros((0, 4)), np.zeros(0)))
        if len(p) == 0:
            continue
        orden = np.argsort(-p)
        cajas, p = np.asarray(cajas)[orden], np.asarray(p)[orden]
        usado = np.zeros(len(gt), bool)
        iou = iou_matriz(cajas, gt) if len(gt) else np.zeros((len(p), 0))
        for i in range(len(p)):
            ok = False
            if len(gt):
                candidatos = np.where(~usado & (iou[i] >= iou_umbral))[0]
                if len(candidatos):
                    j = candidatos[np.argmax(iou[i, candidatos])]
                    usado[j] = ok = True
            puntajes.append(p[i])
            aciertos.append(ok)
    return np.array(puntajes), np.array(aciertos, bool), total_gt


def curva_f1(preds, gts, iou_umbral=0.5):
    p, tp, total_gt = emparejar(preds, gts, iou_umbral)
    orden = np.argsort(-p)
    p, tp = p[orden], tp[orden]
    tp_acum = np.cumsum(tp)
    fp_acum = np.cumsum(~tp)
    precision = tp_acum / np.maximum(tp_acum + fp_acum, 1)
    recall = tp_acum / max(total_gt, 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    return p, precision, recall, f1


def elegir_umbral(preds_val, gts_val, iou_umbral=0.5):
    """Umbral de confianza con el mejor F1 en validacion. Nunca se elige mirando la prueba."""
    p, precision, recall, f1 = curva_f1(preds_val, gts_val, iou_umbral)
    if len(f1) == 0:
        return 0.5, {}
    i = int(np.argmax(f1))
    return float(p[i]), {"precision": float(precision[i]), "recall": float(recall[i]),
                         "f1": float(f1[i])}


def metricas_caja(preds, gts, umbral, iou_umbral=0.5):
    """Precision, Recall y F1 por caja con las detecciones que superan el umbral."""
    filtradas = {k: (np.asarray(c)[np.asarray(s) >= umbral], np.asarray(s)[np.asarray(s) >= umbral])
                 for k, (c, s) in preds.items()}
    p, tp, total_gt = emparejar(filtradas, gts, iou_umbral)
    n_tp = int(tp.sum())
    prec = n_tp / max(len(tp), 1)
    rec = n_tp / max(total_gt, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return {"precision": prec, "recall": rec, "f1": f1, "tp": n_tp,
            "fp": int(len(tp) - n_tp), "fn": int(total_gt - n_tp)}


def metricas_por_foto(preds, gts, umbral):
    """Fotos con oso detectadas (alguna caja sobre el umbral) y falsas alarmas en fotos sin oso."""
    con, con_det, sin, sin_alarma = 0, 0, 0, 0
    for nombre, gt in gts.items():
        _, s = preds.get(nombre, (None, np.zeros(0)))
        hay_det = bool(np.any(np.asarray(s) >= umbral))
        if len(np.asarray(gt).reshape(-1, 4)):
            con += 1
            con_det += hay_det
        else:
            sin += 1
            sin_alarma += hay_det
    return {"fotos_con_oso_detectadas": con_det / max(con, 1),
            "falsas_alarmas": sin_alarma / max(sin, 1),
            "n_con_oso": con, "n_sin_oso": sin}


def filtrar(dic, nombres):
    return {k: v for k, v in dic.items() if k in nombres}


# ---------------------------------------------------------------- reidentificacion

def distancias(a, b):
    """Distancia euclidiana entre embeddings (ya normalizados a largo 1)."""
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    d2 = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * a @ b.T
    return np.sqrt(np.clip(d2, 0, None))


def rank_k_y_map(emb, ids, ks=(1, 5)):
    """Protocolo "todos contra todos": cada foto es consulta y el resto es la galeria.

    Solo cuentan las consultas cuyo individuo tiene al menos otra foto en la galeria.
    """
    emb, ids = np.asarray(emb), np.asarray(ids)
    d = distancias(emb, emb)
    np.fill_diagonal(d, np.inf)
    aciertos = {k: [] for k in ks}
    aps = []
    for q in range(len(ids)):
        mismo = ids == ids[q]
        mismo[q] = False
        if not mismo.any():
            continue
        orden = np.argsort(d[q])
        orden = orden[orden != q]
        rel = mismo[orden]
        for k in ks:
            aciertos[k].append(bool(rel[:k].any()))
        pos = np.where(rel)[0]
        precisiones = (np.arange(len(pos)) + 1) / (pos + 1)
        aps.append(precisiones.mean())
    out = {f"rank{k}": float(np.mean(v)) for k, v in aciertos.items()}
    out["mAP"] = float(np.mean(aps)) if aps else 0.0
    out["consultas"] = len(aps)
    return out


def metricas_agrupamiento(emb, etiquetas_grupo, ids_reales=None):
    """Silhouette (no necesita etiquetas reales); ARI y NMI si se conocen los individuos."""
    from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                                 silhouette_score)
    etiquetas_grupo = np.asarray(etiquetas_grupo)
    out = {"grupos": int(len(set(etiquetas_grupo) - {-1})),
           "ruido": float(np.mean(etiquetas_grupo == -1))}
    validos = etiquetas_grupo != -1
    if len(set(etiquetas_grupo[validos])) >= 2:
        out["silhouette"] = float(silhouette_score(np.asarray(emb)[validos], etiquetas_grupo[validos]))
    if ids_reales is not None:
        out["ARI"] = float(adjusted_rand_score(ids_reales, etiquetas_grupo))
        out["NMI"] = float(normalized_mutual_info_score(ids_reales, etiquetas_grupo))
    return out


def agrupar_hdbscan(emb, min_cluster=3):
    """Agrupa los embeddings sin decirle cuantos osos hay. -1 = foto que no se asigno a ningun grupo."""
    from sklearn.cluster import HDBSCAN
    return HDBSCAN(min_cluster_size=min_cluster, metric="euclidean", copy=True).fit_predict(np.asarray(emb))
