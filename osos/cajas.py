"""Operaciones con cajas en numpy (sin PyTorch), para poder probarlas en cualquier lado.

Convenciones:
- xyxy: (x1, y1, x2, y2) en pixeles.
- cxcywh: (centro x, centro y, ancho, alto) en pixeles.
- Las anclas son pares (ancho, alto) en pixeles a la resolucion de entrada.
"""
import numpy as np


def cxcywh_a_xyxy(c):
    c = np.asarray(c, dtype=np.float32)
    return np.stack([c[..., 0] - c[..., 2] / 2, c[..., 1] - c[..., 3] / 2,
                     c[..., 0] + c[..., 2] / 2, c[..., 1] + c[..., 3] / 2], axis=-1)


def xyxy_a_cxcywh(b):
    b = np.asarray(b, dtype=np.float32)
    return np.stack([(b[..., 0] + b[..., 2]) / 2, (b[..., 1] + b[..., 3]) / 2,
                     b[..., 2] - b[..., 0], b[..., 3] - b[..., 1]], axis=-1)


def iou_matriz(a, b):
    """IoU entre cada caja de a (N,4) y cada caja de b (M,4), ambas xyxy. Devuelve (N,M)."""
    a = np.asarray(a, dtype=np.float32).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float32).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def iou_forma(wh, anclas):
    """IoU solo por forma (cajas centradas en el mismo punto). wh (N,2), anclas (K,2) -> (N,K)."""
    wh = np.asarray(wh, dtype=np.float64)[:, None, :]
    an = np.asarray(anclas, dtype=np.float64)[None, :, :]
    inter = np.minimum(wh[..., 0], an[..., 0]) * np.minimum(wh[..., 1], an[..., 1])
    return inter / (wh[..., 0] * wh[..., 1] + an[..., 0] * an[..., 1] - inter)


def kmeans_anclas(wh, k=9, semilla=0, iteraciones=300):
    """k-means con distancia 1 - IoU (como YOLOv2/SqueezeDet) sobre anchos y altos de las cajas.

    wh: (N,2) anchos y altos en pixeles a la resolucion de entrada.
    Devuelve (anclas ordenadas por area, IoU medio de cada caja con su mejor ancla).
    """
    wh = np.asarray(wh, dtype=np.float64)
    rng = np.random.default_rng(semilla)
    centros = wh[rng.choice(len(wh), k, replace=False)].copy()
    asign_prev = None
    for _ in range(iteraciones):
        asign = np.argmax(iou_forma(wh, centros), axis=1)
        if asign_prev is not None and np.array_equal(asign, asign_prev):
            break
        for j in range(k):
            miembros = wh[asign == j]
            if len(miembros):
                centros[j] = np.median(miembros, axis=0)
        asign_prev = asign
    centros = centros[np.argsort(centros[:, 0] * centros[:, 1])]
    iou_medio = float(iou_forma(wh, centros).max(axis=1).mean())
    return centros.astype(np.float32), iou_medio


def rejilla_anclas(tam_rejilla, tam_entrada, anclas):
    """Todas las anclas de la rejilla en formato cxcywh, en el mismo orden que la salida de ConvDet.

    Orden: fila (y), columna (x), ancla. Total = Gh * Gw * K.
    """
    gh, gw = tam_rejilla
    anclas = np.asarray(anclas, dtype=np.float32)
    k = len(anclas)
    paso_x, paso_y = tam_entrada / gw, tam_entrada / gh
    cx = (np.arange(gw) + 0.5) * paso_x
    cy = (np.arange(gh) + 0.5) * paso_y
    cy, cx = np.meshgrid(cy, cx, indexing="ij")
    centros = np.stack([cx, cy], axis=-1)[:, :, None, :].repeat(k, axis=2)        # (gh,gw,k,2)
    tam = np.broadcast_to(anclas[None, None], (gh, gw, k, 2))
    return np.concatenate([centros, tam], axis=-1).reshape(-1, 4)


def codificar(gt_cxcywh, anclas_cxcywh):
    """Desplazamientos que la red debe predecir (parametrizacion de Faster R-CNN / SqueezeDet)."""
    g, a = np.asarray(gt_cxcywh, np.float32), np.asarray(anclas_cxcywh, np.float32)
    return np.stack([(g[:, 0] - a[:, 0]) / a[:, 2], (g[:, 1] - a[:, 1]) / a[:, 3],
                     np.log(g[:, 2] / a[:, 2]), np.log(g[:, 3] / a[:, 3])], axis=1)


def decodificar(deltas, anclas_cxcywh, max_log=4.0):
    d, a = np.asarray(deltas, np.float32), np.asarray(anclas_cxcywh, np.float32)
    dw, dh = np.clip(d[:, 2], None, max_log), np.clip(d[:, 3], None, max_log)
    return np.stack([a[:, 0] + d[:, 0] * a[:, 2], a[:, 1] + d[:, 1] * a[:, 3],
                     a[:, 2] * np.exp(dw), a[:, 3] * np.exp(dh)], axis=1)


def asignar_anclas(gt_xyxy, anclas_cxcywh, iou_pos=0.5, iou_neg=0.4):
    """Decide que anclas aprenden a ver un oso.

    Devuelve:
      etiqueta (A,): 1 positiva, 0 negativa (fondo), -1 ignorada.
      indice_gt (A,): caja real asociada a cada ancla positiva.
    Cada caja real recibe al menos su mejor ancla, aunque su IoU sea bajo
    (importante para osos pequenos o lejanos).
    """
    n_anclas = len(anclas_cxcywh)
    etiqueta = np.zeros(n_anclas, dtype=np.int64)
    indice_gt = np.zeros(n_anclas, dtype=np.int64)
    gt_xyxy = np.asarray(gt_xyxy, np.float32).reshape(-1, 4)
    if len(gt_xyxy) == 0:
        return etiqueta, indice_gt
    iou = iou_matriz(cxcywh_a_xyxy(anclas_cxcywh), gt_xyxy)      # (A,G)
    mejor_iou = iou.max(axis=1)
    indice_gt = iou.argmax(axis=1)
    etiqueta[(mejor_iou >= iou_neg) & (mejor_iou < iou_pos)] = -1
    etiqueta[mejor_iou >= iou_pos] = 1
    mejor_ancla = iou.argmax(axis=0)                              # (G,)
    etiqueta[mejor_ancla] = 1
    indice_gt[mejor_ancla] = np.arange(len(gt_xyxy))
    return etiqueta, indice_gt


def nms(cajas_xyxy, puntajes, iou_umbral=0.5):
    """Supresion de no maximos en numpy (la version de entrenamiento usa torchvision.ops.nms)."""
    cajas = np.asarray(cajas_xyxy, np.float32)
    orden = np.argsort(-np.asarray(puntajes))
    quedan = []
    while len(orden):
        i = orden[0]
        quedan.append(int(i))
        if len(orden) == 1:
            break
        iou = iou_matriz(cajas[i:i + 1], cajas[orden[1:]])[0]
        orden = orden[1:][iou < iou_umbral]
    return np.array(quedan, dtype=np.int64)
