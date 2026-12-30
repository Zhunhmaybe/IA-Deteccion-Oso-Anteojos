"""Dataset de PyTorch, bucle de entrenamiento con AMP y checkpoints, e inferencia.

Pensado para Google Colab Pro (GPU T4 o L4). Los checkpoints van a Google Drive para que una
desconexion no haga perder el entrenamiento: al volver a ejecutar, continua desde la ultima epoca.
"""
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from . import cajas as C
from . import imagenes as I
from .dataset import leer_etiquetas
from .modelo import SqueezeDetOso, a_tensor
from .perdidas import perdida_deteccion


def fijar_semilla(semilla):
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    torch.cuda.manual_seed_all(semilla)


class DatasetOsos(Dataset):
    """Devuelve (imagen normalizada, etiquetas por ancla, desplazamientos objetivo, indice)."""

    def __init__(self, registros, cfg, anclas_rejilla, entrenar=True):
        self.r = registros
        self.cfg = cfg
        self.anclas = anclas_rejilla           # (A,4) cxcywh
        self.entrenar = entrenar
        self.usar_mosaic = entrenar
        self.cache = None
        if getattr(cfg, "cachear_imagenes", False):
            # Leer y redimensionar cada foto una sola vez acelera mucho las epocas (Mosaic lee 4 fotos
            # por ejemplo) y asi se gastan menos unidades de computo de Colab.
            self.cache = [self._leer_disco(i) for i in range(len(registros))]

    def __len__(self):
        return len(self.r)

    def _leer_disco(self, i):
        img = I.leer_imagen(self.r[i]["imagen"])
        h, w = img.shape[:2]
        etq_raw = leer_etiquetas(self.r[i]["etiquetas"])
        cajas = I.yolo_a_xyxy(etq_raw, w, h)
        clases = etq_raw[:, 0].astype(np.int64) if len(etq_raw) else np.zeros((0,), np.int64)
        img, escala, pad = I.letterbox(img, self.cfg.tam_entrada)
        return img, I.cajas_a_letterbox(cajas, escala, pad), clases

    def _cargar(self, i):
        if self.cache is not None:
            img, cajas, clases = self.cache[i]
            return img, cajas.copy(), clases.copy()
        return self._leer_disco(i)

    def __getitem__(self, i):
        cfg, tam = self.cfg, self.cfg.tam_entrada
        rng = np.random
        if self.entrenar and self.usar_mosaic and cfg.num_clases == 1 and rng.rand() < cfg.prob_mosaic:
            idx = [i] + list(rng.randint(0, len(self.r), 3))
            lote_m = [self._cargar(j) for j in idx]
            img, cajas = I.mosaic([(im, cj) for im, cj, _ in lote_m], tam, rng)
            clases = np.zeros((len(cajas),), np.int64)
        else:
            img, cajas, clases = self._cargar(i)
        if self.entrenar:
            if cfg.num_clases == 1:
                img, cajas = I.escala_traslacion(img, cajas, cfg.escala, cfg.traslacion, tam, rng)
                clases = np.zeros((len(cajas),), np.int64)
            else:
                img, cajas, ok = I.escala_traslacion(img, cajas, cfg.escala, cfg.traslacion, tam, rng,
                                                     devolver_mascara=True)
                clases = clases[ok] if len(ok) else np.zeros((0,), np.int64)
            if not I.es_gris(img):
                if rng.rand() < cfg.prob_grises:
                    img = I.a_grises(img)
                else:
                    img = I.aumento_hsv(img, cfg.hsv_h, cfg.hsv_s, cfg.hsv_v, rng)
            if rng.rand() < cfg.prob_volteo:
                img, cajas = I.volteo_horizontal(img, cajas)
        etiqueta, idx_gt = C.asignar_anclas(cajas, self.anclas, cfg.iou_positivo, cfg.iou_negativo)
        objetivos = np.zeros((len(self.anclas), 4), np.float32)
        pos = etiqueta == 1
        if pos.any():
            objetivos[pos] = C.codificar(C.xyxy_a_cxcywh(cajas[idx_gt[pos]]), self.anclas[pos])
            if cfg.num_clases > 1 and len(clases):
                etiqueta[pos] = clases[idx_gt[pos]] + 1
        return a_tensor(img), torch.from_numpy(etiqueta), torch.from_numpy(objetivos), i


def semilla_trabajador(worker_id):
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def tasa_coseno(epoca, cfg):
    """Calentamiento lineal y luego descenso coseno hasta 1 % de la tasa inicial."""
    if epoca < cfg.epocas_calentamiento:
        return (epoca + 1) / cfg.epocas_calentamiento
    t = (epoca - cfg.epocas_calentamiento) / max(1, cfg.epocas - cfg.epocas_calentamiento)
    return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * t))


@torch.no_grad()
def predecir(modelo, registros, cfg, anclas_rejilla, dispositivo, lote=32, umbral=None,
             devolver_clases=False):
    """Detecciones en pixeles de la foto original:
    - devolver_clases=False: dict nombre -> (cajas xyxy, puntajes)
    - devolver_clases=True:  dict nombre -> (cajas xyxy, puntajes, clases_id)
    """
    from torchvision.ops import nms
    umbral = cfg.umbral_conf_eval if umbral is None else umbral
    modelo.eval()
    anclas_t = torch.from_numpy(anclas_rejilla).to(dispositivo)
    salida = {}
    for ini in range(0, len(registros), lote):
        grupo = registros[ini:ini + lote]
        tensores, metas = [], []
        for r in grupo:
            img = I.leer_imagen(r["imagen"])
            h, w = img.shape[:2]
            lb, escala, pad = I.letterbox(img, cfg.tam_entrada)
            tensores.append(a_tensor(lb))
            metas.append((r["nombre"], escala, pad, w, h))
        x = torch.stack(tensores).to(dispositivo)
        with torch.autocast(device_type=dispositivo.type, enabled=cfg.usar_amp and dispositivo.type == "cuda"):
            deltas, logits = modelo(x)
        deltas, puntajes = deltas.float(), torch.sigmoid(logits.float())
        for b, (nombre, escala, pad, w, h) in enumerate(metas):
            if puntajes.ndim == 2:
                s = puntajes[b]
                cls_id = torch.zeros_like(s, dtype=torch.long)
            else:
                s, cls_id = puntajes[b].max(dim=-1)
            keep = s >= umbral
            d, a, s, c_id = deltas[b][keep], anclas_t[keep], s[keep], cls_id[keep]
            dw = d[:, 2].clamp(max=4.0)
            dh = d[:, 3].clamp(max=4.0)
            cx, cy = a[:, 0] + d[:, 0] * a[:, 2], a[:, 1] + d[:, 1] * a[:, 3]
            bw, bh = a[:, 2] * torch.exp(dw), a[:, 3] * torch.exp(dh)
            cajas = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
            k = nms(cajas, s, cfg.iou_nms)[:cfg.max_detecciones]
            c = I.cajas_desde_letterbox(cajas[k].cpu().numpy(), escala, pad, w, h)
            if devolver_clases:
                salida[nombre] = (c, s[k].cpu().numpy(), c_id[k].cpu().numpy())
            else:
                salida[nombre] = (c, s[k].cpu().numpy())
    return salida


def entrenar(cfg, registros_train, registros_val, anclas, evaluar_fn=None, cada_eval=5,
             registro=print):
    """Entrena SqueezeDet-Oso. Guarda en cfg.carpeta_salida/<nombre_corrida>/:
       ultimo.pt (para continuar), mejor.pt (mejor mAP50-95 en validacion), historial.json.
    evaluar_fn(preds_val) -> dict con "mAP50-95" y "mAP50" (ver evaluacion.py).
    """
    fijar_semilla(cfg.semilla)
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    carpeta = Path(cfg.carpeta_salida) / cfg.nombre_corrida()
    carpeta.mkdir(parents=True, exist_ok=True)

    modelo = SqueezeDetOso(cfg.num_anclas, cfg.variante, True, cfg.prob_dropout,
                           num_clases=cfg.num_clases).to(dispositivo)
    rejilla = modelo.tam_rejilla(cfg.tam_entrada)
    anclas_rejilla = C.rejilla_anclas(rejilla, cfg.tam_entrada, anclas)
    registro(f"Rejilla {rejilla}, {len(anclas_rejilla)} anclas, dispositivo {dispositivo}")

    ds = DatasetOsos(registros_train, cfg, anclas_rejilla, entrenar=True)
    gen = torch.Generator().manual_seed(cfg.semilla)
    cargador = DataLoader(ds, batch_size=cfg.lote, shuffle=True, num_workers=cfg.trabajadores,
                          pin_memory=True, drop_last=True, worker_init_fn=semilla_trabajador,
                          generator=gen, persistent_workers=False)

    # Sin decaimiento de pesos en sesgos y BatchNorm (practica habitual)
    con_dec = [p for n, p in modelo.named_parameters() if p.ndim > 1]
    sin_dec = [p for n, p in modelo.named_parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": con_dec, "weight_decay": cfg.decaimiento_pesos},
                             {"params": sin_dec, "weight_decay": 0.0}], lr=cfg.tasa_aprendizaje)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: tasa_coseno(e, cfg))
    escalador = torch.amp.GradScaler("cuda", enabled=cfg.usar_amp and dispositivo.type == "cuda")

    historial, inicio, mejor = [], 0, -1.0
    ultimo = carpeta / "ultimo.pt"
    if ultimo.exists():                                     # continuar si Colab se desconecto
        ck = torch.load(ultimo, map_location=dispositivo, weights_only=False)
        modelo.load_state_dict(ck["modelo"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); escalador.load_state_dict(ck["escalador"])
        inicio, mejor, historial = ck["epoca"] + 1, ck["mejor"], ck["historial"]
        torch.set_rng_state(ck["rng_cpu"].detach().cpu().to(torch.uint8))
        registro(f"Continuando desde la epoca {inicio}")

    for epoca in range(inicio, cfg.epocas):
        ds.usar_mosaic = epoca < cfg.epocas - cfg.epocas_sin_mosaic
        modelo.train()
        t0, suma, n = time.time(), 0.0, 0
        for x, etq, obj, _ in cargador:
            x, etq, obj = x.to(dispositivo, non_blocking=True), etq.to(dispositivo), obj.to(dispositivo)
            with torch.autocast(device_type=dispositivo.type,
                                enabled=cfg.usar_amp and dispositivo.type == "cuda"):
                deltas, logits = modelo(x)
            perdida, partes = perdida_deteccion(deltas, logits, etq, obj, cfg.focal_alfa,
                                                cfg.focal_gamma, cfg.peso_cajas)
            opt.zero_grad(set_to_none=True)
            escalador.scale(perdida).backward()
            escalador.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 10.0)
            escalador.step(opt)
            escalador.update()
            suma += perdida.item(); n += 1
        sched.step()
        fila = {"epoca": epoca, "perdida": suma / max(n, 1), "lr": opt.param_groups[0]["lr"],
                "segundos": time.time() - t0}
        if evaluar_fn and ((epoca + 1) % cada_eval == 0 or epoca == cfg.epocas - 1):
            preds = predecir(modelo, registros_val, cfg, anclas_rejilla, dispositivo)
            fila.update(evaluar_fn(preds))
            if fila["mAP50-95"] > mejor:
                mejor = fila["mAP50-95"]
                torch.save({"modelo": modelo.state_dict(), "anclas": np.asarray(anclas),
                            "cfg": cfg.como_dict(), "epoca": epoca}, carpeta / "mejor.pt")
        historial.append(fila)
        registro(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in fila.items()}))
        torch.save({"modelo": modelo.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "escalador": escalador.state_dict(), "epoca": epoca, "mejor": mejor,
                    "historial": historial, "rng_cpu": torch.get_rng_state()}, ultimo)
        with open(carpeta / "historial.json", "w") as f:
            json.dump(historial, f, indent=1)
    return modelo, anclas_rejilla, historial


def cargar_mejor(ruta_pt, dispositivo="cpu"):
    """Carga mejor.pt y devuelve (modelo, cfg_dict, anclas)."""
    ck = torch.load(ruta_pt, map_location=dispositivo, weights_only=False)
    cfg = ck["cfg"]
    modelo = SqueezeDetOso(cfg["num_anclas"], cfg["variante"], preentrenado=False,
                           num_clases=cfg.get("num_clases", 1))
    modelo.load_state_dict(ck["modelo"])
    return modelo.to(dispositivo).eval(), cfg, ck["anclas"]
