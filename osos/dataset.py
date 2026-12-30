"""Lectura del dataset "deteccionoso" de la tesis de M. Vallejos (Kaggle).

Estructura documentada en la tesis:
  images/{train,val,test}/   fotos
  labels/{train,val,test}/   un .txt por foto (vacio si no hay oso): "0 cx cy w h" normalizados
  dataset.yaml               rutas y clase
  val_inat.txt, val_ena24.txt, test_inat.txt, test_ena24.txt   listas por fuente
Los archivos de ENA24 empiezan con "ena24_"; los de iNaturalist conservan el id de la observacion.
"""
import json
import os
from pathlib import Path

import cv2
import numpy as np

EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PARTICIONES = ("train", "val", "test")


def encontrar_raiz(carpeta):
    """Busca la carpeta que contiene images/ y labels/ (kagglehub puede anidarla)."""
    carpeta = Path(carpeta)
    candidatos = [carpeta] + [p.parent for p in carpeta.rglob("dataset.yaml")] + \
                 [p.parent for p in carpeta.rglob("images") if p.is_dir()]
    for c in candidatos:
        if (c / "images").is_dir() and (c / "labels").is_dir():
            return c
    raise FileNotFoundError(f"No encontre images/ y labels/ dentro de {carpeta}")


def fuente_de(nombre):
    return "ena24" if Path(nombre).name.lower().startswith("ena24_") else "inat"


def leer_etiquetas(ruta_txt):
    """Devuelve un arreglo (N,5) con las lineas YOLO; vacio si la foto no tiene oso."""
    if not os.path.exists(ruta_txt):
        return np.zeros((0, 5), np.float32)
    filas = [l.split() for l in open(ruta_txt).read().strip().splitlines() if l.strip()]
    return np.array(filas, dtype=np.float32).reshape(-1, 5)


def listar_particion(raiz, particion):
    """Lista de dicts {imagen, etiquetas, nombre, fuente} de una particion."""
    raiz = Path(raiz)
    carpeta_img = raiz / "images" / particion
    registros = []
    for p in sorted(carpeta_img.iterdir()):
        if p.suffix.lower() not in EXTENSIONES:
            continue
        txt = raiz / "labels" / particion / (p.stem + ".txt")
        registros.append({"imagen": str(p), "etiquetas": str(txt), "nombre": p.name,
                          "fuente": fuente_de(p.name)})
    return registros


def leer_lista_fuente(raiz, nombre_lista):
    """Lee val_inat.txt, etc. y devuelve el conjunto de nombres de archivo que contiene.

    Acepta lineas con ruta completa, relativa o solo el nombre.
    """
    rutas = list(Path(raiz).rglob(nombre_lista))
    if not rutas:
        return None
    return {Path(l.strip()).name for l in open(rutas[0]) if l.strip()}


def resumen(registros, detectar_nocturnas=False):
    """Conteos como los de la tabla de division de la tesis (para verificar que todo cargo bien)."""
    con_oso = cajas = noct = 0
    por_fuente = {"inat": 0, "ena24": 0}
    for r in registros:
        e = leer_etiquetas(r["etiquetas"])
        con_oso += int(len(e) > 0)
        cajas += len(e)
        por_fuente[r["fuente"]] += 1
        if detectar_nocturnas:
            from .imagenes import leer_imagen, es_gris
            noct += int(es_gris(leer_imagen(r["imagen"])))
    out = {"imagenes": len(registros), "con_oso": con_oso, "sin_oso": len(registros) - con_oso,
           "cajas": cajas, "inat": por_fuente["inat"], "ena24": por_fuente["ena24"]}
    if detectar_nocturnas:
        out["nocturnas"] = noct
    return out


def tamanos_cajas(registros, tam_entrada=640):
    """Anchos y altos de las cajas, llevados a la escala del letterbox (para calcular anclas)."""
    wh, area_rel = [], []
    for r in registros:
        e = leer_etiquetas(r["etiquetas"])
        if not len(e):
            continue
        h, w = tam_exacto(r["imagen"])
        escala = tam_entrada / max(h, w)
        for fila in e:
            wh.append((fila[3] * w * escala, fila[4] * h * escala))
            area_rel.append(fila[3] * fila[4])
            # area relativa a la foto: la tesis reporta medianas de 6.8 % (iNat) y 12.6 % (ENA24)
    return np.array(wh, np.float32), np.array(area_rel, np.float32)


def subconjunto_estratificado(registros, fraccion, semilla=0):
    """E5: toma una fraccion del entrenamiento manteniendo la proporcion por fuente y con/sin oso."""
    if fraccion >= 1:
        return list(registros)
    rng = np.random.default_rng(semilla)
    grupos = {}
    for r in registros:
        clave = (r["fuente"], len(leer_etiquetas(r["etiquetas"])) > 0)
        grupos.setdefault(clave, []).append(r)
    elegidos = []
    for clave in sorted(grupos):
        g = grupos[clave]
        n = max(1, int(round(len(g) * fraccion)))
        idx = rng.choice(len(g), n, replace=False)
        elegidos += [g[i] for i in sorted(idx)]
    return elegidos


def yolo_a_coco(registros, ruta_json=None):
    """Arma las anotaciones COCO (para pycocotools) a partir de las etiquetas YOLO.

    Si el dataset ya trae su version COCO se puede usar esa; esta funcion asegura que los
    id de imagen coincidan con los que usa nuestro evaluador.
    """
    imagenes, anotaciones = [], []
    id_anot = 1
    for id_img, r in enumerate(registros, start=1):
        h, w = tam_exacto(r["imagen"])
        imagenes.append({"id": id_img, "file_name": r["nombre"], "width": int(w), "height": int(h)})
        for fila in leer_etiquetas(r["etiquetas"]):
            bw, bh = float(fila[3] * w), float(fila[4] * h)
            x, y = float(fila[1] * w - bw / 2), float(fila[2] * h - bh / 2)
            anotaciones.append({"id": id_anot, "image_id": id_img, "category_id": 1,
                                "bbox": [x, y, bw, bh], "area": bw * bh, "iscrowd": 0})
            id_anot += 1
    coco = {"images": imagenes, "annotations": anotaciones,
            "categories": [{"id": 1, "name": "oso"}]}
    if ruta_json:
        with open(ruta_json, "w") as f:
            json.dump(coco, f)
    return coco


def tam_exacto(ruta):
    """Alto y ancho de la foto tal como la lee OpenCV (ya girada segun su EXIF, igual que en el
    entrenamiento), para que las cajas en pixeles coincidan."""
    h, w = cv2.imread(str(ruta), cv2.IMREAD_COLOR).shape[:2]
    return h, w
