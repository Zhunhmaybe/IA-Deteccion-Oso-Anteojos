"""Lectura, redimensionado y aumento de datos con OpenCV (sin PyTorch).

Las cajas viajan siempre en xyxy y en pixeles de la imagen que se esta transformando.
"""
import cv2
import numpy as np

COLOR_RELLENO = (114, 114, 114)   # gris, el mismo relleno que usa Ultralytics


def leer_imagen(ruta):
    """Lee la foto en BGR de 3 canales. Las infrarrojas de un canal se copian a los tres."""
    img = cv2.imread(str(ruta), cv2.IMREAD_COLOR)   # IMREAD_COLOR ya replica el canal gris
    if img is None:
        raise FileNotFoundError(ruta)
    return img


def es_gris(img, tolerancia=3):
    """True si la foto es en blanco y negro (infrarroja nocturna): los tres canales casi iguales."""
    peq = cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA).astype(np.int16)
    return int(np.abs(peq[..., 0] - peq[..., 1]).max()) <= tolerancia and \
        int(np.abs(peq[..., 1] - peq[..., 2]).max()) <= tolerancia


def letterbox(img, tam=640):
    """Achica sin deformar y rellena hasta tam x tam. Devuelve (imagen, escala, (pad_x, pad_y))."""
    h, w = img.shape[:2]
    escala = tam / max(h, w)
    nw, nh = int(round(w * escala)), int(round(h * escala))
    interp = cv2.INTER_AREA if escala < 1 else cv2.INTER_LINEAR
    redim = cv2.resize(img, (nw, nh), interpolation=interp)
    pad_x, pad_y = (tam - nw) // 2, (tam - nh) // 2
    salida = cv2.copyMakeBorder(redim, pad_y, tam - nh - pad_y, pad_x, tam - nw - pad_x,
                                cv2.BORDER_CONSTANT, value=COLOR_RELLENO)
    return salida, escala, (pad_x, pad_y)


def cajas_a_letterbox(cajas, escala, pad):
    c = np.asarray(cajas, np.float32).reshape(-1, 4).copy()
    c[:, [0, 2]] = c[:, [0, 2]] * escala + pad[0]
    c[:, [1, 3]] = c[:, [1, 3]] * escala + pad[1]
    return c


def cajas_desde_letterbox(cajas, escala, pad, ancho, alto):
    """Regresa las cajas predichas a pixeles de la foto original."""
    c = np.asarray(cajas, np.float32).reshape(-1, 4).copy()
    c[:, [0, 2]] = (c[:, [0, 2]] - pad[0]) / escala
    c[:, [1, 3]] = (c[:, [1, 3]] - pad[1]) / escala
    c[:, [0, 2]] = c[:, [0, 2]].clip(0, ancho)
    c[:, [1, 3]] = c[:, [1, 3]].clip(0, alto)
    return c


def yolo_a_xyxy(etiquetas, ancho, alto):
    """Lineas YOLO (clase, cx, cy, w, h normalizados) -> cajas xyxy en pixeles."""
    e = np.asarray(etiquetas, np.float32).reshape(-1, 5)
    cx, cy, w, h = e[:, 1] * ancho, e[:, 2] * alto, e[:, 3] * ancho, e[:, 4] * alto
    return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)


# ---------------------------------------------------------------- aumentos

def aumento_hsv(img, h=0.015, s=0.7, v=0.4, rng=np.random):
    """Cambia tono, saturacion y brillo al azar (mismo esquema que Ultralytics), usando tablas LUT."""
    r = rng.uniform(-1, 1, 3) * [h, s, v] + 1
    tono, sat, val = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    x = np.arange(256, dtype=np.int16)
    lut_h = ((x * r[0]) % 180).astype(np.uint8)
    lut_s = np.clip(x * r[1], 0, 255).astype(np.uint8)
    lut_v = np.clip(x * r[2], 0, 255).astype(np.uint8)
    hsv = cv2.merge((cv2.LUT(tono, lut_h), cv2.LUT(sat, lut_s), cv2.LUT(val, lut_v)))
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def a_grises(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def volteo_horizontal(img, cajas):
    w = img.shape[1]
    c = cajas.copy()
    c[:, [0, 2]] = w - cajas[:, [2, 0]]
    return cv2.flip(img, 1), c


def escala_traslacion(img, cajas, escala=0.5, traslacion=0.1, tam=640, rng=np.random,
                      area_min_frac=0.25, devolver_mascara=False):
    """Escala y traslada al azar, sin rotar. Descarta cajas que quedan casi fuera de la imagen."""
    s = rng.uniform(1 - escala, 1 + escala)
    tx = rng.uniform(0.5 - traslacion, 0.5 + traslacion) * tam
    ty = rng.uniform(0.5 - traslacion, 0.5 + traslacion) * tam
    h, w = img.shape[:2]
    M = np.array([[s, 0, tx - s * w / 2], [0, s, ty - s * h / 2]], dtype=np.float32)
    salida = cv2.warpAffine(img, M, (tam, tam), flags=cv2.INTER_LINEAR,
                            borderValue=COLOR_RELLENO)
    if len(cajas) == 0:
        return (salida, cajas, np.zeros((0,), dtype=bool)) if devolver_mascara else (salida, cajas)
    c = cajas * s
    c[:, [0, 2]] += M[0, 2]
    c[:, [1, 3]] += M[1, 2]
    area_antes = (c[:, 2] - c[:, 0]) * (c[:, 3] - c[:, 1])
    c = c.clip(0, tam)
    area_despues = (c[:, 2] - c[:, 0]) * (c[:, 3] - c[:, 1])
    ok = (area_despues > area_min_frac * area_antes) & (c[:, 2] - c[:, 0] > 2) & (c[:, 3] - c[:, 1] > 2)
    return (salida, c[ok], ok) if devolver_mascara else (salida, c[ok])


def mosaic(imgs_cajas, tam=640, rng=np.random):
    """Une 4 fotos en una de 2*tam x 2*tam alrededor de un centro al azar (Mosaic de YOLOv4).

    imgs_cajas: lista de 4 (imagen letterbox tam x tam, cajas xyxy).
    El resultado luego pasa por escala_traslacion, que lo devuelve a tam x tam.
    """
    lienzo = np.full((2 * tam, 2 * tam, 3), COLOR_RELLENO, dtype=np.uint8)
    xc, yc = (int(rng.uniform(0.5 * tam, 1.5 * tam)) for _ in range(2))
    todas = []
    for i, (img, cajas) in enumerate(imgs_cajas):
        h, w = img.shape[:2]
        if i == 0:   # arriba izquierda
            x1a, y1a, x2a, y2a = max(xc - w, 0), max(yc - h, 0), xc, yc
            x1b, y1b, x2b, y2b = w - (x2a - x1a), h - (y2a - y1a), w, h
        elif i == 1:  # arriba derecha
            x1a, y1a, x2a, y2a = xc, max(yc - h, 0), min(xc + w, 2 * tam), yc
            x1b, y1b, x2b, y2b = 0, h - (y2a - y1a), min(w, x2a - x1a), h
        elif i == 2:  # abajo izquierda
            x1a, y1a, x2a, y2a = max(xc - w, 0), yc, xc, min(2 * tam, yc + h)
            x1b, y1b, x2b, y2b = w - (x2a - x1a), 0, w, min(y2a - y1a, h)
        else:         # abajo derecha
            x1a, y1a, x2a, y2a = xc, yc, min(xc + w, 2 * tam), min(2 * tam, yc + h)
            x1b, y1b, x2b, y2b = 0, 0, min(w, x2a - x1a), min(y2a - y1a, h)
        lienzo[y1a:y2a, x1a:x2a] = img[y1b:y2b, x1b:x2b]
        if len(cajas):
            c = cajas.copy()
            c[:, [0, 2]] += x1a - x1b
            c[:, [1, 3]] += y1a - y1b
            todas.append(c)
    cajas = np.concatenate(todas, 0) if todas else np.zeros((0, 4), np.float32)
    cajas = cajas.clip(0, 2 * tam)
    ok = (cajas[:, 2] - cajas[:, 0] > 2) & (cajas[:, 3] - cajas[:, 1] > 2)
    return lienzo, cajas[ok]
