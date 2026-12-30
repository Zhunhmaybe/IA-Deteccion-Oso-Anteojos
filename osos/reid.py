"""Reidentificacion de individuos con aprendizaje metrico (red Triplet sobre SqueezeNet 1.1).

Flujo: recorte del oso (del detector) -> SqueezeNet 1.1 -> vector de 128 numeros (embedding)
normalizado. Fotos del mismo oso quedan cerca; de osos distintos, lejos (perdida triplet batch-hard).

Estrategia A (supervisada): carpetas con fotos de individuos conocidos (p. ej. Andean BearID),
  una carpeta por individuo. Se separan individuos para entrenar y para probar.
Estrategia B (sin etiquetas): las fotos de una misma secuencia de una camara se toman como el
  mismo oso (pseudo-positivos). Despues los embeddings se agrupan con HDBSCAN.
"""
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision.models import squeezenet1_1, SqueezeNet1_1_Weights

from . import imagenes as I
from .modelo import a_tensor
from .perdidas import triplet_batch_hard, triplet_semi_hard

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class RedEmbedding(nn.Module):
    """SqueezeNet 1.1 (ImageNet) + promedio global + capa lineal a 128 + BatchNorm + norma 1."""

    def __init__(self, dim=128, preentrenado=True):
        super().__init__()
        pesos = SqueezeNet1_1_Weights.IMAGENET1K_V1 if preentrenado else None
        self.backbone = squeezenet1_1(weights=pesos).features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proy = nn.Linear(512, dim)
        self.bn = nn.BatchNorm1d(dim)

    def forward(self, x):
        f = self.pool(self.backbone(x)).flatten(1)
        return F.normalize(self.bn(self.proy(f)), dim=1)


# ---------------------------------------------------------------- datos

def recortar(img, caja_xyxy, margen=0.1):
    """Recorta el oso con un margen alrededor (para no cortar orejas o patas)."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = caja_xyxy
    mx, my = (x2 - x1) * margen, (y2 - y1) * margen
    x1, y1 = int(max(0, x1 - mx)), int(max(0, y1 - my))
    x2, y2 = int(min(w, x2 + mx)), int(min(h, y2 + my))
    return img[y1:y2, x1:x2]


def listar_individuos(raiz):
    """Estrategia A: raiz/<individuo>/*.jpg -> lista de (ruta, individuo)."""
    items = []
    for carpeta in sorted(p for p in Path(raiz).iterdir() if p.is_dir()):
        for f in sorted(carpeta.rglob("*")):
            if f.suffix.lower() in EXT:
                items.append((str(f), carpeta.name))
    return items


def separar_individuos(items, fraccion_prueba=0.3, semilla=0):
    """Separa por INDIVIDUO (no por foto): los osos de prueba nunca se ven al entrenar."""
    ids = sorted({i for _, i in items})
    rng = random.Random(semilla)
    rng.shuffle(ids)
    n_prueba = max(2, int(round(len(ids) * fraccion_prueba)))
    prueba = set(ids[:n_prueba])
    return [x for x in items if x[1] not in prueba], [x for x in items if x[1] in prueba]


def fecha_exif(ruta):
    """Fecha y hora de la foto desde el EXIF (DateTimeOriginal). None si no tiene."""
    try:
        from PIL import Image
        with Image.open(ruta) as im:
            exif = im.getexif()
            valor = exif.get_ifd(0x8769).get(36867) or exif.get(306)
        return datetime.strptime(valor, "%Y:%m:%d %H:%M:%S") if valor else None
    except Exception:
        return None


def pseudo_ids_por_secuencia(items, hueco_s=60):
    """Estrategia B. items: lista de (ruta, camara, fecha datetime).

    Fotos de la misma camara separadas por menos de hueco_s segundos forman una secuencia;
    cada secuencia recibe un id propio (se asume que es el mismo oso).
    """
    orden = sorted(items, key=lambda x: (x[1], x[2]))
    salida, seq, previo = [], -1, None
    for ruta, camara, fecha in orden:
        if previo is None or camara != previo[0] or (fecha - previo[1]).total_seconds() > hueco_s:
            seq += 1
        salida.append((ruta, f"{camara}_seq{seq:05d}"))
        previo = (camara, fecha)
    return salida


class DatasetRecortes(Dataset):
    def __init__(self, items, tam=224, entrenar=True, prob_volteo=0.0):
        self.items = items
        ids = sorted({i for _, i in items})
        self.id_a_num = {k: n for n, k in enumerate(ids)}
        self.nums = [self.id_a_num[i] for _, i in items]
        self.tam, self.entrenar, self.prob_volteo = tam, entrenar, prob_volteo

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        img = I.leer_imagen(self.items[k][0])
        img, _, _ = I.letterbox(img, self.tam)
        if self.entrenar:
            vacio = np.zeros((0, 4), np.float32)
            img, _ = I.escala_traslacion(img, vacio, 0.15, 0.05, self.tam)
            # Por Propuesta v4 (seccion 4.3): prob_volteo=0.0 por defecto porque las marcas
            # faciales y de pecho del oso andino NO son simetricas.
            if self.prob_volteo > 0 and np.random.rand() < self.prob_volteo:
                img = cv2_flip(img)
            if not I.es_gris(img):
                img = I.a_grises(img) if np.random.rand() < 0.3 else I.aumento_hsv(img, 0.01, 0.4, 0.3)
        return a_tensor(img), self.nums[k]


def cv2_flip(img):
    import cv2
    return cv2.flip(img, 1)


class MuestreoPK(Sampler):
    """Cada lote trae P individuos con K fotos cada uno, para que haya positivos y negativos.

    Si permitir_una_foto=True (Estrategia B), secuencias de 1 sola foto tambien participan
    generando K vistas aumentadas distintas del mismo recorte.
    """

    def __init__(self, nums, p=8, k=4, semilla=0, permitir_una_foto=False):
        self.por_id = {}
        for idx, n in enumerate(nums):
            self.por_id.setdefault(n, []).append(idx)
        min_fotos = 1 if permitir_una_foto else 2
        self.validos = [n for n, v in self.por_id.items() if len(v) >= min_fotos]
        self.p, self.k = min(p, len(self.validos)), k
        self.rng = random.Random(semilla)
        self.n_lotes = max(1, len(nums) // max(1, self.p * self.k))

    def __len__(self):
        return self.n_lotes

    def __iter__(self):
        for _ in range(self.n_lotes):
            lote = []
            for n in self.rng.sample(self.validos, self.p):
                fotos = self.por_id[n]
                lote += self.rng.sample(fotos, self.k) if len(fotos) >= self.k else \
                    [self.rng.choice(fotos) for _ in range(self.k)]
            yield lote


# ---------------------------------------------------------------- entrenamiento

def entrenar_reid(cfg, items_train, registro=print, nombre="reid", permitir_una_foto=False):
    torch.manual_seed(cfg.semilla); np.random.seed(cfg.semilla); random.seed(cfg.semilla)
    disp = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    carpeta = Path(cfg.carpeta_salida) / f"{nombre}_s{cfg.semilla}"
    carpeta.mkdir(parents=True, exist_ok=True)
    ds = DatasetRecortes(items_train, cfg.tam_entrada, entrenar=True,
                         prob_volteo=getattr(cfg, "prob_volteo", 0.0))
    sampler = MuestreoPK(ds.nums, cfg.p_individuos, cfg.k_fotos, cfg.semilla,
                         permitir_una_foto=permitir_una_foto or getattr(cfg, "minado", "hard") == "semi_hard")
    cargador = DataLoader(ds, batch_sampler=sampler, num_workers=2, pin_memory=True)
    red = RedEmbedding(cfg.dim_embedding).to(disp)
    opt = torch.optim.AdamW(red.parameters(), lr=cfg.tasa_aprendizaje,
                            weight_decay=cfg.decaimiento_pesos)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.epocas)
    amp = cfg.usar_amp and disp.type == "cuda"
    escalador = torch.amp.GradScaler("cuda", enabled=amp)
    fn_perdida = triplet_semi_hard if getattr(cfg, "minado", "hard") == "semi_hard" else triplet_batch_hard
    inicio, historial = 0, []
    ultimo = carpeta / "ultimo.pt"
    if ultimo.exists():
        ck = torch.load(ultimo, map_location=disp, weights_only=False)
        red.load_state_dict(ck["red"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        inicio, historial = ck["epoca"] + 1, ck["historial"]
    for epoca in range(inicio, cfg.epocas):
        red.train()
        suma, n, activos = 0.0, 0, 0.0
        for x, ids in cargador:
            x, ids = x.to(disp), ids.to(disp)
            with torch.autocast(device_type=disp.type, enabled=amp):
                emb = red(x)
            perdida, info = fn_perdida(emb.float(), ids, cfg.margen)
            opt.zero_grad(set_to_none=True)
            escalador.scale(perdida).backward()
            escalador.step(opt); escalador.update()
            suma += perdida.item(); activos += info["activos"]; n += 1
        sched.step()
        fila = {"epoca": epoca, "perdida": suma / max(n, 1), "tripletas_activas": activos / max(n, 1)}
        historial.append(fila)
        registro(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in fila.items()}))
        torch.save({"red": red.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoca": epoca, "historial": historial}, ultimo)
    torch.save({"red": red.state_dict(), "cfg": cfg.__dict__}, carpeta / "final.pt")
    return red, historial


@torch.no_grad()
def extraer_embeddings(red, rutas, tam=224, lote=64):
    disp = next(red.parameters()).device
    red.eval()
    salida = []
    for i in range(0, len(rutas), lote):
        x = torch.stack([a_tensor(I.letterbox(I.leer_imagen(r), tam)[0]) for r in rutas[i:i + lote]])
        salida.append(red(x.to(disp)).float().cpu().numpy())
    return np.concatenate(salida) if salida else np.zeros((0, red.proy.out_features), np.float32)


def fusionar_distancias(d_rostro, d_cuerpo, alpha=0.5, tiene_rostro=None):
    """R4 (Propuesta v4): combina distancias de rostro y cuerpo como d = alpha*d_rostro + (1-alpha)*d_cuerpo.
    Si una foto no tiene rostro (tiene_rostro[i] == False), usa solo la distancia de cuerpo.
    """
    d_fus = alpha * np.asarray(d_rostro, np.float32) + (1.0 - alpha) * np.asarray(d_cuerpo, np.float32)
    if tiene_rostro is not None:
        mask = ~np.asarray(tiene_rostro, dtype=bool)
        d_fus[mask, :] = d_cuerpo[mask, :]
        d_fus[:, mask] = d_cuerpo[:, mask]
    return d_fus


def evaluar_matriz_distancias(d, ids, ks=(1, 5)):
    """Rank-k y mAP directamente sobre una matriz de distancias (util para R4 fusion)."""
    d = np.asarray(d, np.float32).copy()
    ids = np.asarray(ids)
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
        aps.append(((np.arange(len(pos)) + 1) / (pos + 1)).mean())
    out = {f"rank{k}": float(np.mean(v)) for k, v in aciertos.items()}
    out["mAP"] = float(np.mean(aps)) if aps else 0.0
    out["consultas"] = len(aps)
    return out


def buscar_en_galeria(emb_consulta, emb_galeria, ids_galeria, umbral=0.6, top_k=3):
    """Prototipo funcional: busca un embedding en la galeria por distancia coseno (1 - dot).
    Devuelve lista de top_k coincidencias y si supera el umbral se marca como posible nuevo individuo.
    """
    q = np.asarray(emb_consulta, np.float32).reshape(1, -1)
    g = np.asarray(emb_galeria, np.float32)
    if len(g) == 0:
        return {"es_nuevo": True, "mejor_id": "Posible individuo nuevo", "distancia": 1.0, "top_k": []}
    dist_cos = (1.0 - (q @ g.T)[0]).clip(0.0, 2.0)
    orden = np.argsort(dist_cos)[:top_k]
    top = [{"individuo": str(ids_galeria[i]), "distancia_coseno": float(dist_cos[i]),
            "similitud": float(1.0 - dist_cos[i])} for i in orden]
    es_nuevo = top[0]["distancia_coseno"] > umbral
    return {"es_nuevo": es_nuevo,
            "mejor_id": "Posible individuo nuevo" if es_nuevo else top[0]["individuo"],
            "distancia": top[0]["distancia_coseno"], "top_k": top}


def benchmark_busqueda_galeria(tamanos=(100, 1000, 10000, 100000), dim=128, n_consultas=50):
    """R5 (Propuesta v4): mide tiempo de busqueda coseno y memoria RAM al crecer la galeria."""
    import time
    rng = np.random.default_rng(0)
    resultados = []
    for n in tamanos:
        gal = rng.normal(size=(n, dim)).astype(np.float32)
        gal /= np.linalg.norm(gal, axis=1, keepdims=True)
        q = rng.normal(size=(n_consultas, dim)).astype(np.float32)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        _ = 1.0 - q[0:1] @ gal.T                                # calentamiento
        tiempos = []
        for i in range(n_consultas):
            t0 = time.perf_counter()
            d = 1.0 - (q[i:i + 1] @ gal.T)[0]
            _ = int(np.argmin(d))
            tiempos.append((time.perf_counter() - t0) * 1000.0)
        resultados.append({
            "galeria_n": n,
            "mediana_ms": float(np.median(tiempos)),
            "p95_ms": float(np.percentile(tiempos, 95)),
            "memoria_mb": float(gal.nbytes / (1024 ** 2)),
        })
    return resultados
