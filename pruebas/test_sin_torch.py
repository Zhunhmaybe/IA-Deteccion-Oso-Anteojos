"""Pruebas de las partes que no necesitan PyTorch, con un dataset sintetico.

Ejecutar desde la carpeta del proyecto:  python -m pytest -q pruebas   (o python pruebas/test_sin_torch.py)
"""
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from osos import cajas as C, imagenes as I, dataset as D, metricas as M  # noqa: E402


def crear_dataset_sintetico(raiz, n=24, semilla=0):
    """Fotos de colores con 'osos' (rectangulos oscuros); la mitad sin oso, algunas en gris."""
    rng = np.random.default_rng(semilla)
    for part in ("train", "val", "test"):
        (raiz / "images" / part).mkdir(parents=True)
        (raiz / "labels" / part).mkdir(parents=True)
    for k in range(n):
        part = ("train", "val", "test")[k % 3]
        nombre = (f"ena24_{k:04d}" if k % 2 else f"{1000 + k}_{k}")
        w, h = (1920, 1080) if k % 2 else (800, 600)
        img = np.full((h, w, 3), rng.integers(80, 200, 3), np.uint8)
        lineas = []
        if k % 4 < 2:
            bw, bh = rng.uniform(0.1, 0.4) * w, rng.uniform(0.1, 0.4) * h
            cx, cy = rng.uniform(bw / 2, w - bw / 2), rng.uniform(bh / 2, h - bh / 2)
            cv2.rectangle(img, (int(cx - bw / 2), int(cy - bh / 2)), (int(cx + bw / 2), int(cy + bh / 2)),
                          (20, 20, 20), -1)
            lineas.append(f"0 {cx / w:.6f} {cy / h:.6f} {bw / w:.6f} {bh / h:.6f}")
        if k % 5 == 0:
            img = I.a_grises(img)
        cv2.imwrite(str(raiz / "images" / part / f"{nombre}.jpg"), img)
        (raiz / "labels" / part / f"{nombre}.txt").write_text("\n".join(lineas))
    (raiz / "dataset.yaml").write_text("path: .\ntrain: images/train\nval: images/val\nnames: ['oso']\n")
    (raiz / "val_ena24.txt").write_text("\n".join(f"./images/val/{p.name}" for p in
                                                  (raiz / "images/val").glob("ena24_*")))


def test_iou_y_nms():
    a = np.array([[0, 0, 10, 10]], np.float32)
    b = np.array([[0, 0, 10, 10], [5, 5, 15, 15], [20, 20, 30, 30]], np.float32)
    iou = C.iou_matriz(a, b)[0]
    assert abs(iou[0] - 1) < 1e-6 and abs(iou[1] - 25 / 175) < 1e-6 and iou[2] == 0
    keep = C.nms(np.array([[0, 0, 10, 10], [1, 1, 10, 10], [20, 20, 30, 30]]), np.array([0.9, 0.8, 0.7]))
    assert list(keep) == [0, 2]


def test_rejilla_y_conteos():
    an = np.ones((9, 2)) * 50
    assert len(C.rejilla_anclas((39, 39), 640, an)) == 13689          # 39 x 39 x 9
    assert len(C.rejilla_anclas((25, 25), 416, an)) == 5625           # a 416 px
    # tamano de la rejilla que produce SqueezeNet 1.1: conv k3 s2 + 3 maxpool k3 s2 (ceil)
    def rejilla(t):
        t = (t - 3) // 2 + 1
        for _ in range(3):
            t = -(-(t - 3) // 2) + 1
        return t
    assert rejilla(640) == 39 and rejilla(416) == 25


def test_codificar_decodificar_y_asignacion():
    anclas = C.rejilla_anclas((39, 39), 640, [[40, 40], [120, 90], [300, 260]])
    gt = np.array([[100, 120, 260, 300], [400, 50, 430, 80]], np.float32)
    etq, idx = C.asignar_anclas(gt, anclas)
    assert (etq == 1).sum() >= 2                                       # cada oso recibe al menos un ancla
    assert set(idx[etq == 1]) == {0, 1}
    pos = etq == 1
    d = C.codificar(C.xyxy_a_cxcywh(gt[idx[pos]]), anclas[pos])
    rec = C.cxcywh_a_xyxy(C.decodificar(d, anclas[pos]))
    assert np.allclose(rec, gt[idx[pos]], atol=1e-3)
    etq0, _ = C.asignar_anclas(np.zeros((0, 4)), anclas)              # foto sin oso: todo es fondo
    assert (etq0 == 0).all()


def test_kmeans():
    rng = np.random.default_rng(0)
    wh = np.concatenate([rng.normal(m, 5, (200, 2)) for m in (30, 90, 250)]).clip(5)
    anclas, iou_medio = C.kmeans_anclas(wh, k=3)
    assert np.allclose(sorted(anclas[:, 0]), [30, 90, 250], atol=10) and iou_medio > 0.8


def test_letterbox_ida_y_vuelta():
    img = np.zeros((1080, 1920, 3), np.uint8)
    lb, escala, pad = I.letterbox(img, 640)
    assert lb.shape == (640, 640, 3) and pad == (0, 140)
    caja = np.array([[100, 200, 900, 1000]], np.float32)
    ida = I.cajas_a_letterbox(caja, escala, pad)
    assert np.allclose(I.cajas_desde_letterbox(ida, escala, pad, 1920, 1080), caja, atol=1e-3)


def test_aumentos_mantienen_cajas_validas():
    rng = np.random.RandomState(0)
    img = np.full((640, 640, 3), 128, np.uint8)
    cajas = np.array([[100, 100, 300, 260]], np.float32)
    v, cv = I.volteo_horizontal(img, cajas)
    assert np.allclose(cv, [[340, 100, 540, 260]])
    for _ in range(20):
        m, cm = I.mosaic([(img, cajas)] * 4, 640, rng)
        assert m.shape == (1280, 1280, 3)
        e, ce = I.escala_traslacion(m, cm, 0.5, 0.1, 640, rng)
        assert e.shape == (640, 640, 3)
        assert ((ce >= 0) & (ce <= 640)).all() and (ce[:, 2] > ce[:, 0]).all()
        h = I.aumento_hsv(e, rng=rng)
        assert h.shape == e.shape and h.dtype == np.uint8
    assert I.es_gris(I.a_grises(np.random.randint(0, 255, (50, 50, 3), np.uint8)))


def test_dataset_sintetico_y_coco():
    with tempfile.TemporaryDirectory() as t:
        raiz = Path(t) / "kaggle" / "deteccionoso"
        crear_dataset_sintetico(raiz)
        assert D.encontrar_raiz(Path(t)) == raiz
        train = D.listar_particion(raiz, "train")
        res = D.resumen(train, detectar_nocturnas=True)
        assert res["imagenes"] == 8 and res["con_oso"] + res["sin_oso"] == 8 and res["nocturnas"] >= 1
        wh, area = D.tamanos_cajas(train)
        assert len(wh) == res["cajas"] and (wh > 0).all() and (wh <= 640).all()
        sub = D.subconjunto_estratificado(train, 0.5)
        assert 2 <= len(sub) <= 6
        coco = D.yolo_a_coco(D.listar_particion(raiz, "val"))
        assert len(coco["images"]) == 8 and all(a["area"] > 0 for a in coco["annotations"])
        lista = D.leer_lista_fuente(raiz, "val_ena24.txt")
        assert lista and all(n.startswith("ena24_") for n in lista)


def test_metricas_deteccion():
    gts = {"a": np.array([[0, 0, 10, 10]]), "b": np.zeros((0, 4)), "c": np.array([[50, 50, 80, 80]])}
    preds = {"a": (np.array([[0, 0, 10, 11]]), np.array([0.9])),
             "b": (np.array([[5, 5, 9, 9]]), np.array([0.4])),
             "c": (np.array([[0, 0, 5, 5]]), np.array([0.6]))}
    u, info = M.elegir_umbral(preds, gts)
    assert u == 0.9 and abs(info["precision"] - 1) < 1e-9
    pf = M.metricas_por_foto(preds, gts, 0.3)
    assert pf["fotos_con_oso_detectadas"] == 1.0 and pf["falsas_alarmas"] == 1.0
    pf = M.metricas_por_foto(preds, gts, 0.5)
    assert pf["falsas_alarmas"] == 0.0
    mc = M.metricas_caja(preds, gts, 0.5)
    assert mc["tp"] == 1 and mc["fp"] == 1 and mc["fn"] == 1


def test_metricas_reid():
    rng = np.random.default_rng(0)
    centros = rng.normal(size=(5, 16))
    emb = np.concatenate([c + rng.normal(0, 0.05, (6, 16)) for c in centros])
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    ids = np.repeat(np.arange(5), 6)
    r = M.rank_k_y_map(emb, ids)
    assert r["rank1"] == 1.0 and r["mAP"] > 0.99
    grupos = M.agrupar_hdbscan(emb, 3)
    g = M.metricas_agrupamiento(emb, grupos, ids)
    assert g["ARI"] > 0.9 and g["NMI"] > 0.9 and g["silhouette"] > 0.5


if __name__ == "__main__":
    fallas = 0
    for nombre, fn in list(globals().items()):
        if nombre.startswith("test_"):
            try:
                fn(); print("OK   ", nombre)
            except Exception as e:
                fallas += 1; print("FALLA", nombre, repr(e))
    sys.exit(fallas)
