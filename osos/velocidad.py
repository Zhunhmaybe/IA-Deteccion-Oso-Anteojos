"""Medicion de eficiencia con el protocolo de la tesis.

- Sin GPU, foto por foto, sobre 100 fotos de validacion a la resolucion de entrada.
- El tiempo por foto incluye leerla del disco (y prepararla); se reporta mediana y p95.
- Fotos por segundo = 1000 / mediana en ms.
- Tambien se mide solo la red, la RAM pico del proceso, parametros, GFLOPs y tamano del archivo.
YOLO26n y SqueezeDet-Oso deben medirse en la MISMA computadora con esta misma funcion (E4).
"""
import os
import platform
import time

import numpy as np
import psutil
import torch

from . import imagenes as I
from .modelo import a_tensor, contar_parametros


def info_equipo():
    cpu = platform.processor() or platform.machine()
    try:
        for linea in open("/proc/cpuinfo"):
            if "model name" in linea:
                cpu = linea.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {"cpu": cpu, "hilos": torch.get_num_threads(), "torch": torch.__version__,
            "ram_total_gb": round(psutil.virtual_memory().total / 1e9, 1)}


def gflops(modelo, tam=640):
    """GFLOPs con thop. thop cuenta MACs; se multiplica por 2 para reportar FLOPs
    con la misma convencion que Ultralytics (la de la tesis)."""
    from thop import profile
    import copy
    m = copy.deepcopy(modelo).cpu().eval()
    macs, _ = profile(m, inputs=(torch.zeros(1, 3, tam, tam),), verbose=False)
    return 2 * macs / 1e9


def tamano_archivo_mb(modelo, ruta="/tmp/_pesos.pt"):
    torch.save(modelo.state_dict(), ruta)
    mb = os.path.getsize(ruta) / 1e6
    os.remove(ruta)
    return mb


def medir_funcion(fn_por_foto, rutas, calentamiento=10):
    """fn_por_foto(ruta) hace TODO el trabajo de una foto. Devuelve tiempos en ms y RAM pico."""
    proc = psutil.Process()
    for r in rutas[:calentamiento]:
        fn_por_foto(r)
    tiempos, ram_pico = [], proc.memory_info().rss
    for r in rutas:
        t0 = time.perf_counter()
        fn_por_foto(r)
        tiempos.append((time.perf_counter() - t0) * 1000)
        ram_pico = max(ram_pico, proc.memory_info().rss)
    t = np.array(tiempos)
    return {"mediana_ms": float(np.median(t)), "p95_ms": float(np.percentile(t, 95)),
            "fotos_por_s": float(1000 / np.median(t)), "ram_pico_mb": ram_pico / 1e6}


def medir_squeezedet(modelo, rutas, anclas_rejilla, tam=640, umbral=0.25, iou_nms=0.5, hilos=None):
    """Mide SqueezeDet-Oso en CPU haciendo el trabajo completo de cada foto: leer, letterbox,
    red, decodificar cajas, NMS y regresar a pixeles de la foto. Tambien mide solo la red."""
    from torchvision.ops import nms
    if hilos:
        torch.set_num_threads(hilos)
    modelo = modelo.cpu().eval()
    a = torch.from_numpy(np.asarray(anclas_rejilla, np.float32))

    @torch.no_grad()
    def foto_completa(ruta):
        img = I.leer_imagen(ruta)
        h, w = img.shape[:2]
        lb, escala, pad = I.letterbox(img, tam)
        deltas, logits = modelo(a_tensor(lb)[None])
        s = torch.sigmoid(logits[0])
        k = s >= umbral
        d, ak, s = deltas[0][k], a[k], s[k]
        cx, cy = ak[:, 0] + d[:, 0] * ak[:, 2], ak[:, 1] + d[:, 1] * ak[:, 3]
        bw = ak[:, 2] * torch.exp(d[:, 2].clamp(max=4.0))
        bh = ak[:, 3] * torch.exp(d[:, 3].clamp(max=4.0))
        cajas = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
        keep = nms(cajas, s, iou_nms)
        return I.cajas_desde_letterbox(cajas[keep].numpy(), escala, pad, w, h), s[keep].numpy()

    x = a_tensor(I.letterbox(I.leer_imagen(rutas[0]), tam)[0])[None]

    @torch.no_grad()
    def solo_red(_):
        modelo(x)

    total = medir_funcion(foto_completa, rutas)
    red = medir_funcion(solo_red, rutas)
    return {**total, "solo_red_mediana_ms": red["mediana_ms"],
            "parametros": contar_parametros(modelo), "gflops": gflops(modelo, tam),
            "tamano_mb": tamano_archivo_mb(modelo), **info_equipo()}


def medir_yolo(ruta_pesos, rutas, tam=640):
    """Mide YOLO26n (pesos publicados por Vallejos) con Ultralytics, en la misma CPU."""
    from ultralytics import YOLO
    modelo = YOLO(ruta_pesos)

    def foto_completa(ruta):
        modelo.predict(ruta, imgsz=tam, device="cpu", verbose=False)

    total = medir_funcion(foto_completa, rutas)
    info = modelo.info(verbose=False)              # (capas, parametros, gradientes, GFLOPs)
    return {**total, "parametros": int(info[1]) if info else None,
            "gflops": float(info[3]) if info else None,
            "tamano_mb": os.path.getsize(ruta_pesos) / 1e6, **info_equipo()}
