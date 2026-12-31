"""Genera los notebooks .ipynb del proyecto (formato nbformat 4, sin depender de nbformat)."""
import json
import sys
from pathlib import Path

SALIDA = Path(sys.argv[1] if len(sys.argv) > 1 else "notebooks")
SALIDA.mkdir(parents=True, exist_ok=True)


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)}


def code(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": t.strip("\n").splitlines(True)}


def guardar(nombre, celdas, gpu=True):
    nb = {"nbformat": 4, "nbformat_minor": 5, "cells": celdas,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                       "language_info": {"name": "python"},
                       "colab": {"provenance": []},
                       **({"accelerator": "GPU"} if gpu else {})}}
    (SALIDA / nombre).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")


PREPARAR = '''
# --- Preparacion comun (Google Colab Pro) ---
from google.colab import drive
drive.mount("/content/drive")

import os, sys, subprocess
REPO_URL = "https://github.com/Zhunhmaybe/IA-Deteccion-Oso-Anteojos.git"   # repositorio de GitHub del grupo
CODIGO_EN_DRIVE = "/content/drive/MyDrive/osos_squeezenet/codigo"   # alternativa: carpeta copiada a Drive
if REPO_URL:
    if not os.path.exists("/content/osos_squeezenet"):
        subprocess.run(["git", "clone", REPO_URL, "/content/osos_squeezenet"], check=True)
    RAIZ_CODIGO = "/content/osos_squeezenet"
else:
    RAIZ_CODIGO = CODIGO_EN_DRIVE
sys.path.insert(0, RAIZ_CODIGO)
!pip -q install pycocotools thop "kagglehub>=0.4.1"

SALIDA = "/content/drive/MyDrive/osos_squeezenet"
os.makedirs(SALIDA, exist_ok=True)
'''

DESCARGA = '''
# Dataset de la tesis de M. Vallejos desde Kaggle (solo descarga; todo se entrena en Google Colab Pro).
# Lee automaticamente los secretos de Colab (icono de la llave a la izquierda):
#   - Recomendado (Generate New Token): secreto KAGGLE_API_TOKEN
#   - Clasico (Legacy kaggle.json):     secretos KAGGLE_USERNAME y KAGGLE_KEY
import os
try:
    from google.colab import userdata
    for nombre_sec in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
        try:
            val = userdata.get(nombre_sec)
            if val:
                os.environ[nombre_sec] = val
        except Exception:
            pass
except ImportError:
    pass

import kagglehub
from osos.dataset import encontrar_raiz
ruta_kaggle = kagglehub.dataset_download("josemartinvallejos/deteccionoso")
RAIZ = str(encontrar_raiz(ruta_kaggle))
print("Dataset en:", RAIZ)
'''

# ------------------------------------------------------------------ Notebook 1
guardar("01_datos_y_anclas.ipynb", [
    md("""
# Notebook 1. Comprension de los datos y calculo de anclas
**Proyecto de aula Big Data (UTN) - Deteccion de osos de anteojos con SqueezeNet**
Integrantes: Oskar Jurado, Anahi Lopez, David Ramos. Docente: Ivan Garcia PhD.

Objetivo: descargar el dataset `deteccionoso` (tesis de Martin Vallejos), verificar que coincide con lo
publicado en la tesis, estudiar el tamano de las cajas y calcular las 9 anclas con k-means (distancia 1 - IoU).
Este notebook no necesita GPU.
"""),
    code(PREPARAR),
    md("## 0. Verificacion rapida de pruebas unitarias\nComprueba que todos los modulos de cajas, aumentos, dataset y metricas pasen sus 9 pruebas antes de descargar el dataset."),
    code('''
!python "{RAIZ_CODIGO}/pruebas/test_sin_torch.py"
'''),
    code(DESCARGA),
    md("## 1. Conteos por particion\nDeben coincidir con la tabla de la tesis: 2 656 / 598 / 578 imagenes, 2 207 cajas, 1 368 nocturnas."),
    code('''
import pandas as pd
from osos import dataset as D
registros = {p: D.listar_particion(RAIZ, p) for p in D.PARTICIONES}
tabla = pd.DataFrame({p: D.resumen(r, detectar_nocturnas=True) for p, r in registros.items()}).T
tabla.loc["total"] = tabla.sum()
tesis = pd.DataFrame({"imagenes": [2656, 598, 578, 3832], "con_oso": [1382, 326, 313, 2021],
                      "sin_oso": [1274, 272, 265, 1811], "cajas": [1507, 351, 349, 2207],
                      "nocturnas": [947, 224, 197, 1368]}, index=["train", "val", "test", "total"])
display(tabla)
print("Diferencias con la tesis (0 = coincide):")
display(tabla[tesis.columns] - tesis)
'''),
    md("""
La columna `nocturnas` se calcula detectando fotos en blanco y negro (los tres canales casi iguales); puede
diferir un poco del conteo de la tesis si alguna foto diurna es casi gris. Las demas columnas deben coincidir exactamente.
"""),
    md("## 2. Tamano de las cajas\nLa tesis reporta una mediana del area de la caja de 6.8 % de la foto en iNaturalist y 12.6 % en ENA24."),
    code('''
import numpy as np, matplotlib.pyplot as plt
for fuente in ("inat", "ena24"):
    r = [x for x in registros["train"] + registros["val"] + registros["test"] if x["fuente"] == fuente]
    _, area = D.tamanos_cajas(r)
    print(f"{fuente}: {len(area)} cajas, mediana del area = {100*np.median(area):.1f} % de la foto")
wh640, _ = D.tamanos_cajas(registros["train"], 640)
plt.figure(figsize=(5, 5)); plt.scatter(wh640[:, 0], wh640[:, 1], s=4, alpha=.4)
plt.xlabel("ancho (px a 640)"); plt.ylabel("alto (px a 640)"); plt.title("Cajas de entrenamiento"); plt.show()
'''),
    md("## 3. Anclas con k-means\nSolo con las cajas de **entrenamiento** (validacion y prueba no se tocan). Se calculan para 640 px y 416 px (E3)."),
    code('''
import json
from osos.cajas import kmeans_anclas
anclas = {}
for tam in (640, 416):
    wh, _ = D.tamanos_cajas(registros["train"], tam)
    a, iou_medio = kmeans_anclas(wh, k=9, semilla=0)
    anclas[tam] = a.round(1).tolist()
    print(f"{tam} px -> IoU medio caja-ancla = {iou_medio:.3f}")
    print(np.array(anclas[tam]))
with open(f"{SALIDA}/anclas.json", "w") as f:
    json.dump(anclas, f, indent=1)
print("Guardado en", f"{SALIDA}/anclas.json")
'''),
    md("## 4. Ejemplos y aumento de datos\nSe muestran fotos con su caja y como quedan despues del aumento (Mosaic, escala, traslacion, color, gris, volteo)."),
    code('''
import cv2, torch
from osos.config import ConfigDeteccion
from osos.entrenamiento import DatasetOsos
from osos.cajas import rejilla_anclas
cfg = ConfigDeteccion(raiz_dataset=RAIZ, cachear_imagenes=False)
ds = DatasetOsos(registros["train"][:200], cfg, rejilla_anclas((39, 39), 640, anclas[640]))
fig, ejes = plt.subplots(2, 4, figsize=(16, 8))
for eje, i in zip(ejes.ravel(), np.random.default_rng(1).choice(len(ds), 8, replace=False)):
    x, etq, obj, _ = ds[i]
    img = (x.permute(1, 2, 0).numpy() * [0.229, 0.224, 0.225] + [0.485, 0.456, 0.406]).clip(0, 1)
    img = np.ascontiguousarray(img)
    pos = (etq == 1).numpy()
    from osos.cajas import decodificar, cxcywh_a_xyxy
    for c in cxcywh_a_xyxy(decodificar(obj.numpy()[pos], ds.anclas[pos])):   # cajas reales reconstruidas desde las anclas
        cv2.rectangle(img, (int(c[0]), int(c[1])), (int(c[2]), int(c[3])), (0, 1, 0), 2)
    eje.imshow(img); eje.set_title(f"{pos.sum()} anclas positivas"); eje.axis("off")
plt.tight_layout(); plt.show()
'''),
], gpu=False)

# ------------------------------------------------------------------ Notebook 2
guardar("02_modelo_y_entrenamiento.ipynb", [
    md("""
# Notebook 2. Modelo SqueezeDet-Oso, costo y entrenamiento (E1, E2 y E3)
Requiere GPU (Entorno de ejecucion > Cambiar tipo > T4 o L4). Usa precision mixta (AMP FP16) y guarda un
checkpoint por epoca en Google Drive: si Colab se desconecta, al volver a ejecutar la celda continua donde quedo.

| Experimento | Variante | Entrada | Semillas |
|---|---|---|---|
| E1 | completo (con Fire10/Fire11) | 640 px | 0 y 1 |
| E2 | lite (sin Fire10/Fire11) | 640 px | 0 y 1 |
| E3 | completo y lite | 416 px | 0 y 1 |
"""),
    code(PREPARAR), code(DESCARGA),
    md("## 1. Medir el modelo: parametros, GFLOPs y tamano (thop)\nGFLOPs = 2 x MACs, la misma convencion de Ultralytics que usa la tesis para YOLO26n (5.3 GFLOPs)."),
    code('''
import json, torch, pandas as pd
from osos.modelo import SqueezeDetOso, contar_parametros
from osos.velocidad import gflops, tamano_archivo_mb
filas = []
for variante in ("completo", "lite"):
    m = SqueezeDetOso(9, variante, preentrenado=True)
    for tam in (640, 416):
        filas.append({"variante": variante, "entrada": tam, "rejilla": m.tam_rejilla(tam),
                      "parametros": contar_parametros(m), "GFLOPs": round(gflops(m, tam), 2),
                      "MB": round(tamano_archivo_mb(m), 2)})
costo = pd.DataFrame(filas); display(costo)
costo.to_csv(f"{SALIDA}/costo_modelos.csv", index=False)
# Estimado en la propuesta: completo 1.90 M / 8.1 GFLOPs (640) / 7.6 MB ; lite 0.93 M / 5.2 GFLOPs / 3.7 MB
'''),
    md("## 2. Elegir el experimento\nCambiar solo esta celda. Cada corrida guarda en Drive `ultimo.pt`, `mejor.pt`, `historial.json` y `resultados.json`."),
    code('''
EXPERIMENTO = "E1"          # "E1", "E2" o "E3"
SEMILLAS = [0, 1]
LOTE = 64                   # tesis: 64. Si sale "CUDA out of memory", usar 32.
CACHEAR = False             # False para T4 estandar (12.7 GB RAM). True solo con High-RAM y TRABAJADORES = 0.
TRABAJADORES = 2
PLAN = {"E1": [("completo", 640)], "E2": [("lite", 640)], "E3": [("completo", 416), ("lite", 416)]}[EXPERIMENTO]
'''),
    md("## 3. Entrenar, elegir umbral en validacion y evaluar en prueba"),
    code('''
from osos import dataset as D
from osos.config import ConfigDeteccion
from osos.entrenamiento import entrenar, predecir, cargar_mejor
from osos.evaluacion import EvaluadorCOCO, nombres_por_fuente, reporte_completo
from osos import metricas as M

anclas_json = json.load(open(f"{SALIDA}/anclas.json"))      # sale del Notebook 1
reg = {p: D.listar_particion(RAIZ, p) for p in D.PARTICIONES}
ev_val, ev_test = EvaluadorCOCO(reg["val"]), EvaluadorCOCO(reg["test"])
fuentes_test = nombres_por_fuente(RAIZ, "test", reg["test"])

def correr(variante, tam, semilla, fraccion=1.0):
    cfg = ConfigDeteccion(raiz_dataset=RAIZ, carpeta_salida=SALIDA, variante=variante, tam_entrada=tam,
                          semilla=semilla, lote=LOTE, cachear_imagenes=CACHEAR, trabajadores=TRABAJADORES,
                          anclas=[tuple(a) for a in anclas_json[str(tam)]],
                          fraccion_entrenamiento=fraccion)
    train = D.subconjunto_estratificado(reg["train"], fraccion, semilla=0)
    print(f"== {cfg.nombre_corrida()}: {len(train)} fotos de entrenamiento")
    entrenar(cfg, train, reg["val"], cfg.anclas, evaluar_fn=ev_val.map, cada_eval=5)
    carpeta = f"{SALIDA}/{cfg.nombre_corrida()}"
    modelo, _, _ = cargar_mejor(f"{carpeta}/mejor.pt", "cuda")
    from osos.cajas import rejilla_anclas
    anc = rejilla_anclas(modelo.tam_rejilla(tam), tam, cfg.anclas)
    preds_val = predecir(modelo, reg["val"], cfg, anc, torch.device("cuda"))
    umbral, info = M.elegir_umbral(preds_val, ev_val.verdad_xyxy())      # umbral SOLO con validacion
    preds_test = predecir(modelo, reg["test"], cfg, anc, torch.device("cuda"))
    rep = {"corrida": cfg.nombre_corrida(), "experimento": EXPERIMENTO, "variante": variante,
           "entrada": tam, "semilla": semilla, "fraccion": fraccion, **reporte_completo(preds_test, ev_test, umbral, fuentes_test)}
    json.dump(rep, open(f"{carpeta}/resultados.json", "w"), indent=1)
    return rep

resultados = [correr(v, t, s) for v, t in PLAN for s in SEMILLAS]
display(pd.DataFrame(resultados).round(4).T)
'''),
    md("## 4. Curvas de entrenamiento"),
    code('''
import matplotlib.pyplot as plt
for v, t in PLAN:
    for s in SEMILLAS:
        h = pd.DataFrame(json.load(open(f"{SALIDA}/squeezedet_{v}_{t}_s{s}/historial.json")))
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
        ax[0].plot(h.epoca, h.perdida); ax[0].set_title(f"{v} {t}px semilla {s}: perdida")
        if "mAP50" in h:
            hv = h.dropna(subset=["mAP50"])
            ax[1].plot(hv.epoca, hv["mAP50"], label="mAP50"); ax[1].plot(hv.epoca, hv["mAP50-95"], label="mAP50-95")
            ax[1].legend(); ax[1].set_title("validacion")
        plt.show()
'''),
    md("## 5. Ver detecciones en fotos de prueba"),
    code('''
import cv2, numpy as np
from osos.imagenes import leer_imagen
v, t = PLAN[0]
carpeta = f"{SALIDA}/squeezedet_{v}_{t}_s0"
rep = json.load(open(f"{carpeta}/resultados.json"))
modelo, cfgd, anc_k = cargar_mejor(f"{carpeta}/mejor.pt", "cuda")
cfg = ConfigDeteccion(**{k: v_ for k, v_ in cfgd.items()})
from osos.cajas import rejilla_anclas
anc = rejilla_anclas(modelo.tam_rejilla(t), t, cfg.anclas)
muestra = [reg["test"][i] for i in np.random.default_rng(0).choice(len(reg["test"]), 8, replace=False)]
preds = predecir(modelo, muestra, cfg, anc, torch.device("cuda"), umbral=rep["umbral"])
fig, ejes = plt.subplots(2, 4, figsize=(18, 8))
for eje, r in zip(ejes.ravel(), muestra):
    img = leer_imagen(r["imagen"])[..., ::-1].copy()
    for c, s in zip(*preds[r["nombre"]]):
        cv2.rectangle(img, (int(c[0]), int(c[1])), (int(c[2]), int(c[3])), (255, 140, 0), 4)
        cv2.putText(img, f"oso {s:.2f}", (int(c[0]), max(30, int(c[1]) - 10)), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 140, 0), 3)
    eje.imshow(img); eje.axis("off"); eje.set_title(r["nombre"][:30])
plt.tight_layout(); plt.show()
'''),
    md("## 6. (Opcional) E6: Detector de 2 clases (oso + rostro)\nCuando anoten las cajas de rostro (clase `0 = oso`, `1 = rostro`) en un dataset en formato YOLO dentro de Drive, ejecuten esta celda para entrenar `SqueezeDet-Oso` de 2 clases."),
    code('''
# RAIZ_2CLASES = "/content/drive/MyDrive/osos_squeezenet/datos_2clases"   # images/{train,val}/ y labels/{train,val}/
# if os.path.exists(RAIZ_2CLASES):
#     reg2 = {p: D.listar_particion(RAIZ_2CLASES, p) for p in ("train", "val")}
#     cfg2 = ConfigDeteccion(raiz_dataset=RAIZ_2CLASES, carpeta_salida=SALIDA, variante="completo",
#                            tam_entrada=640, num_clases=2, nombres_clases=("oso", "rostro"),
#                            semilla=0, lote=LOTE, anclas=[tuple(a) for a in anclas_json["640"]])
#     entrenar(cfg2, reg2["train"], reg2["val"], cfg2.anclas, cada_eval=5)
'''),
])

# ------------------------------------------------------------------ Notebook 3
guardar("03_comparacion_yolo26n_cpu.ipynb", [
    md("""
# Notebook 3. E4: comparacion con YOLO26n en la misma CPU
La tesis midio YOLO26n en un AMD Ryzen 5 3600 (52 ms por foto). Para comparar de forma justa, los dos modelos se
miden aqui en la **misma computadora y con el mismo codigo**: sin GPU, 100 fotos de validacion a 640 px, una por una,
incluyendo la lectura de la foto. Se reporta mediana, p95, fotos por segundo y RAM pico.

Se puede ejecutar en Colab **sin GPU** (Entorno de ejecucion > CPU) o, mejor, en la laptop de un integrante con Jupyter
(asi se mide en un procesador comun, como pide el enfoque de equipos de bajo costo). Anotar siempre el procesador.
"""),
    code(PREPARAR), code(DESCARGA),
    code('''
!pip -q install ultralytics==8.4.138
import json, glob, torch, pandas as pd, numpy as np
# Pesos de YOLO26n publicados por Vallejos (no hay que entrenarlo de nuevo)
ruta_yolo = kagglehub.dataset_download("josemartinvallejos/yolodeteccionoso")
todos_pt = sorted(glob.glob(f"{ruta_yolo}/**/*.pt", recursive=True))
candidatos = [p for p in todos_pt if "26n" in p.lower() or "yolo26n" in p.lower()]
if not candidatos:
    print("No hay archivos con '26n' en el nombre. Todos los .pt encontrados:")
    print("\\n".join(todos_pt) if todos_pt else "(ningun .pt; archivos encontrados:)")
    if not todos_pt:
        print("\\n".join(sorted(glob.glob(f"{ruta_yolo}/**/*", recursive=True))[:40]))
    candidatos = todos_pt
print("Candidatos:\\n" + "\\n".join(candidatos))
PESOS_YOLO = candidatos[0] if candidatos else None      # revisar que sea la semilla 0 (el modelo elegido en la tesis)
'''),
    code('''
from osos import dataset as D
from osos.velocidad import medir_squeezedet, medir_yolo, info_equipo
from osos.entrenamiento import cargar_mejor
from osos.cajas import rejilla_anclas
# la medicion siempre se hace en CPU (los modelos se pasan a CPU dentro de las funciones)
val = D.listar_particion(RAIZ, "val")
rutas = [r["imagen"] for r in val[:100]]       # las mismas 100 fotos para los dos modelos
print(info_equipo())
filas = []
for corrida in ["squeezedet_completo_640_s0", "squeezedet_lite_640_s0",
                "squeezedet_completo_416_s0", "squeezedet_lite_416_s0"]:
    ruta = f"{SALIDA}/{corrida}/mejor.pt"
    if not os.path.exists(ruta):
        print("falta", corrida); continue
    m, cfgd, _ = cargar_mejor(ruta, "cpu")
    tam = cfgd["tam_entrada"]
    anc = rejilla_anclas(m.tam_rejilla(tam), tam, cfgd["anclas"])
    filas.append({"modelo": corrida, **medir_squeezedet(m, rutas, anc, tam)})
filas.append({"modelo": "YOLO26n (Vallejos)", **medir_yolo(PESOS_YOLO, rutas, 640)})
velocidad = pd.DataFrame(filas)
display(velocidad[["modelo", "parametros", "gflops", "tamano_mb", "mediana_ms", "p95_ms", "fotos_por_s", "ram_pico_mb", "cpu"]].round(2))
velocidad.to_csv(f"{SALIDA}/E4_velocidad_cpu.csv", index=False)
'''),
    md("## Precision de YOLO26n con nuestro mismo evaluador\nPara confirmar que el evaluador da lo mismo que la tesis (mAP50 0.9283 en prueba), se evalua YOLO26n con el codigo del proyecto."),
    code('''
from ultralytics import YOLO
from osos.evaluacion import EvaluadorCOCO, nombres_por_fuente, reporte_completo
from osos import metricas as M
y = YOLO(PESOS_YOLO)
def preds_yolo(registros):
    out = {}
    for r in registros:
        res = y.predict(r["imagen"], imgsz=640, conf=0.001, iou=0.7, device=0 if torch.cuda.is_available() else "cpu", verbose=False)[0]
        out[r["nombre"]] = (res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy())
    return out
reg_val, reg_test = D.listar_particion(RAIZ, "val"), D.listar_particion(RAIZ, "test")
ev_val, ev_test = EvaluadorCOCO(reg_val), EvaluadorCOCO(reg_test)
umbral, _ = M.elegir_umbral(preds_yolo(reg_val), ev_val.verdad_xyxy())
rep = reporte_completo(preds_yolo(reg_test), ev_test, umbral, nombres_por_fuente(RAIZ, "test", reg_test))
json.dump(rep, open(f"{SALIDA}/E4_yolo26n_mismo_evaluador.json", "w"), indent=1)
pd.Series(rep).round(4)
'''),
], gpu=False)

# ------------------------------------------------------------------ Notebook 4
guardar("04_escalabilidad_y_resultados.ipynb", [
    md("""
# Notebook 4. E5: escalabilidad y tabla final de resultados
Se entrena SqueezeDet-Oso completo a 640 px (semilla 0) con el 25 % y el 50 % de las fotos de entrenamiento
(manteniendo la proporcion por fuente y con/sin oso). El 100 % es la corrida de E1. Requiere GPU.
"""),
    code(PREPARAR), code(DESCARGA),
    code('''
import json, torch, pandas as pd, numpy as np
from osos import dataset as D, metricas as M
from osos.config import ConfigDeteccion
from osos.entrenamiento import entrenar, predecir, cargar_mejor
from osos.evaluacion import EvaluadorCOCO, nombres_por_fuente, reporte_completo
from osos.cajas import rejilla_anclas
LOTE = 64
anclas_json = json.load(open(f"{SALIDA}/anclas.json"))
reg = {p: D.listar_particion(RAIZ, p) for p in D.PARTICIONES}
ev_val, ev_test = EvaluadorCOCO(reg["val"]), EvaluadorCOCO(reg["test"])
fuentes_test = nombres_por_fuente(RAIZ, "test", reg["test"])
for fraccion in (0.25, 0.5):
    cfg = ConfigDeteccion(raiz_dataset=RAIZ, carpeta_salida=SALIDA, variante="completo", tam_entrada=640,
                          semilla=0, lote=LOTE, anclas=[tuple(a) for a in anclas_json["640"]], fraccion_entrenamiento=fraccion)
    train = D.subconjunto_estratificado(reg["train"], fraccion, semilla=0)
    print(cfg.nombre_corrida(), len(train), "fotos")
    _, _, hist = entrenar(cfg, train, reg["val"], cfg.anclas, evaluar_fn=ev_val.map, cada_eval=5)
    carpeta = f"{SALIDA}/{cfg.nombre_corrida()}"
    m, _, _ = cargar_mejor(f"{carpeta}/mejor.pt", "cuda")
    anc = rejilla_anclas(m.tam_rejilla(640), 640, cfg.anclas)
    umbral, _ = M.elegir_umbral(predecir(m, reg["val"], cfg, anc, torch.device("cuda")), ev_val.verdad_xyxy())
    rep = {"corrida": cfg.nombre_corrida(), "experimento": "E5", "variante": "completo", "entrada": 640, "semilla": 0,
           "fraccion": fraccion, "min_por_epoca": float(np.mean([h["segundos"] for h in hist])) / 60,
           **reporte_completo(predecir(m, reg["test"], cfg, anc, torch.device("cuda")), ev_test, umbral, fuentes_test)}
    json.dump(rep, open(f"{carpeta}/resultados.json", "w"), indent=1)
'''),
    md("## Tabla final de todos los experimentos"),
    code('''
import glob, matplotlib.pyplot as plt
filas = [json.load(open(p)) for p in sorted(glob.glob(f"{SALIDA}/squeezedet_*/resultados.json"))]
tabla = pd.DataFrame(filas)
cols = ["corrida", "umbral", "mAP50", "mAP50-95", "mAP50-95_ena24", "mAP50-95_inat",
        "fotos_con_oso_detectadas_ena24", "fotos_con_oso_detectadas_inat", "falsas_alarmas_ena24", "falsas_alarmas_inat",
        "caja_precision", "caja_recall", "caja_f1"]
display(tabla[cols].round(4))
tabla.to_csv(f"{SALIDA}/tabla_final.csv", index=False)
print("Referencia tesis YOLO26n semilla 0: mAP50 0.9283, mAP50-95 0.7387 (ENA24 0.7722 / iNat 0.7155), "
      "fotos con oso 0.93/0.93, falsas alarmas 0.03/0.01")
# Curva de escalabilidad (E5): mAP vs fraccion de datos
e5 = tabla[(tabla.variante == "completo") & (tabla.entrada == 640) & (tabla.semilla == 0)].sort_values("fraccion")
plt.plot(e5.fraccion * 100, e5["mAP50"], "o-", label="mAP50"); plt.plot(e5.fraccion * 100, e5["mAP50-95"], "o-", label="mAP50-95")
plt.xlabel("% de fotos de entrenamiento"); plt.ylabel("prueba"); plt.legend(); plt.title("E5: escalabilidad"); plt.show()
'''),
    md("""
## Metas de la propuesta
| Meta | Valor |
|---|---|
| mAP50 en prueba | >= 0.85 |
| Fotos con oso detectadas | >= 90 % |
| Falsas alarmas | < 5 % |
| Tamano del archivo | < 5.4 MB (YOLO26n) |
"""),
    code('''
mejor = tabla[tabla.corrida.str.contains("_640_s0") & (tabla.fraccion == 1.0)]
costo = pd.read_csv(f"{SALIDA}/costo_modelos.csv")
for _, f in mejor.iterrows():
    mb = costo[(costo.variante == f.variante) & (costo.entrada == 640)].MB.iloc[0]
    print(f.corrida, {"mAP50>=0.85": f["mAP50"] >= 0.85,
          "fotos>=0.90": min(f.fotos_con_oso_detectadas_ena24, f.fotos_con_oso_detectadas_inat) >= 0.90,
          "falsas<0.05": max(f.falsas_alarmas_ena24, f.falsas_alarmas_inat) < 0.05, "MB<5.4": mb < 5.4})
'''),
])

# ------------------------------------------------------------------ Notebook 5
guardar("05_reidentificacion_triplet.ipynb", [
    md("""
# Notebook 5. Reidentificacion de individuos con red Triplet sobre SqueezeNet
Despues de detectar y recortar al oso, SqueezeNet 1.1 convierte cada recorte en un vector de 128 numeros
(embedding). La perdida triplet batch-hard acerca las fotos del mismo oso y aleja las de osos distintos.

* **Estrategia A (supervisada):** fotos de individuos conocidos, una carpeta por individuo (p. ej. Andean BearID,
  32 individuos y 609 fotos). Se separan individuos para entrenar y para probar. Metricas: Rank-1, Rank-5, mAP.
* **Estrategia B (sin etiquetas):** fotos de camaras trampa con camara y fecha. Las fotos de una misma secuencia
  se toman como el mismo oso; luego se agrupan los embeddings con HDBSCAN. Metricas: Silhouette (y ARI/NMI si se conocen los individuos).

El dataset de deteccion no trae la identidad de cada oso, por eso este notebook necesita datos adicionales.
"""),
    code(PREPARAR),
    md("## 0. Recortes con el detector\nFuncion que pasa una carpeta de fotos por SqueezeDet-Oso y guarda un recorte por oso detectado."),
    code('''
import os, json, glob, cv2, torch, numpy as np, pandas as pd
from pathlib import Path
from osos.config import ConfigDeteccion, ConfigReID
from osos.entrenamiento import cargar_mejor, predecir
from osos.cajas import rejilla_anclas
from osos.imagenes import leer_imagen
from osos.reid import recortar
DISP = torch.device("cuda" if torch.cuda.is_available() else "cpu")
det, cfgd, _ = cargar_mejor(f"{SALIDA}/squeezedet_completo_640_s0/mejor.pt", DISP)
cfg_det = ConfigDeteccion(**cfgd)
umbral_det = json.load(open(f"{SALIDA}/squeezedet_completo_640_s0/resultados.json"))["umbral"]
anc = rejilla_anclas(det.tam_rejilla(cfg_det.tam_entrada), cfg_det.tam_entrada, cfg_det.anclas)

def recortar_carpeta(carpeta_fotos, carpeta_recortes):
    """Detecta osos en todas las fotos (subcarpetas incluidas) y guarda los recortes con la misma estructura."""
    fotos = [p for p in Path(carpeta_fotos).rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    regs = [{"imagen": str(p), "nombre": str(p.relative_to(carpeta_fotos))} for p in fotos]
    preds = predecir(det, regs, cfg_det, anc, DISP, umbral=umbral_det)
    n = 0
    for r in regs:
        cajas, s = preds[r["nombre"]]
        img = leer_imagen(r["imagen"])
        for k, c in enumerate(cajas):
            destino = Path(carpeta_recortes) / Path(r["nombre"]).with_suffix("")
            destino.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(f"{destino}_oso{k}.jpg", recortar(img, c)); n += 1
    print(f"{len(regs)} fotos, {n} recortes en {carpeta_recortes}")
'''),
    md("## Estrategia A: individuos conocidos\nSubir a Drive la carpeta del dataset de individuos con una subcarpeta por oso. Si las fotos no estan recortadas, usar `recortar_carpeta` primero."),
    code('''
from osos.reid import listar_individuos, separar_individuos, entrenar_reid, RedEmbedding, extraer_embeddings
from osos import metricas as M
cfg = ConfigReID(raiz_individuos="/content/drive/MyDrive/osos_squeezenet/datos_reid/andean_bearid",
                 carpeta_salida=f"{SALIDA}/reid")
# Si hay que recortar: recortar_carpeta(cfg.raiz_individuos, cfg.raiz_individuos + "_recortes"); cfg.raiz_individuos += "_recortes"
items = listar_individuos(cfg.raiz_individuos)
train, prueba = separar_individuos(items, cfg.fraccion_individuos_prueba, cfg.semilla)
print(f"{len(items)} fotos de {len({i for _, i in items})} individuos | entrenamiento {len(train)} | prueba {len(prueba)} "
      f"({len({i for _, i in prueba})} individuos que el modelo no ve al entrenar)")
'''),
    code('''
# Linea base: SqueezeNet con pesos de ImageNet, SIN entrenar con triplet (para ver cuanto aporta el aprendizaje metrico)
base = RedEmbedding(cfg.dim_embedding).to(DISP).eval()
emb0 = extraer_embeddings(base, [r for r, _ in prueba], cfg.tam_entrada)
ids_prueba = np.array([i for _, i in prueba])
print("Sin entrenar:", M.rank_k_y_map(emb0, ids_prueba))
red, hist = entrenar_reid(cfg, train, nombre="estrategiaA")
emb = extraer_embeddings(red, [r for r, _ in prueba], cfg.tam_entrada)
resA = M.rank_k_y_map(emb, ids_prueba)
grupos = M.agrupar_hdbscan(emb, cfg.hdbscan_min_cluster)
resA.update(M.metricas_agrupamiento(emb, grupos, ids_prueba))
print("Con triplet:", resA)
json.dump(resA, open(f"{SALIDA}/reid/resultados_estrategiaA.json", "w"), indent=1)
'''),
    code('''
# Mapa 2D de los embeddings de prueba (t-SNE): cada color es un oso
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
xy = TSNE(2, random_state=0, perplexity=min(30, len(emb) - 1)).fit_transform(emb)
codigos = pd.factorize(ids_prueba)[0]
plt.figure(figsize=(7, 6)); plt.scatter(xy[:, 0], xy[:, 1], c=codigos, cmap="tab20", s=18)
plt.title("Embeddings de prueba (un color por individuo)"); plt.axis("off"); plt.show()
'''),
    md("## Estrategia B: secuencias de camara trampa (sin etiquetas)\nEstructura esperada: `carpeta/<camara>/*.jpg` con fecha en el EXIF. Usa **minado semi-dificil** (`semi_hard`) y permite secuencias de 1 foto generando vistas aumentadas distintas (Propuesta v4)."),
    code('''
from osos.reid import fecha_exif, pseudo_ids_por_secuencia
CARPETA_CT = "/content/drive/MyDrive/osos_squeezenet/datos_reid/camaras_trampa"
CARPETA_REC = CARPETA_CT + "_recortes"
recortar_carpeta(CARPETA_CT, CARPETA_REC)
items_b = []
for p in Path(CARPETA_REC).rglob("*.jpg"):
    camara = p.relative_to(CARPETA_REC).parts[0]
    original = next(Path(CARPETA_CT, *p.relative_to(CARPETA_REC).parts[:-1]).glob(p.stem.rsplit("_oso", 1)[0] + ".*"), None)
    fecha = fecha_exif(original) if original else None
    if fecha:
        items_b.append((str(p), camara, fecha))
pseudo = pseudo_ids_por_secuencia(items_b, ConfigReID().hueco_secuencia_s)
print(len(items_b), "recortes con fecha,", len({i for _, i in pseudo}), "secuencias")
cfgB = ConfigReID(carpeta_salida=f"{SALIDA}/reid", minado="semi_hard", prob_volteo=0.0)
redB, _ = entrenar_reid(cfgB, pseudo, nombre="estrategiaB", permitir_una_foto=True)
embB = extraer_embeddings(redB, [r for r, _ in pseudo], cfgB.tam_entrada)
gruposB = M.agrupar_hdbscan(embB, cfgB.hdbscan_min_cluster)
resB = M.metricas_agrupamiento(embB, gruposB)
print(resB)
pd.DataFrame({"recorte": [r for r, _ in pseudo], "grupo": gruposB}).to_csv(f"{SALIDA}/reid/grupos_estrategiaB.csv", index=False)
'''),
    md("## R4: Fusion de regiones (rostro + cuerpo)\nCuando tengan los embeddings de rostro (`emb_rostro`) y cuerpo (`emb_cuerpo`) para las mismas fotos de prueba, esta celda busca el mejor peso `alpha` en `d = alpha*d_rostro + (1-alpha)*d_cuerpo`."),
    code('''
from osos.reid import fusionar_distancias, evaluar_matriz_distancias
# Ejemplo de uso cuando existan ambos conjuntos de recortes (rostro y cuerpo):
# d_rostro = M.distancias(emb_rostro, emb_rostro)
# d_cuerpo = M.distancias(emb_cuerpo, emb_cuerpo)
# for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
#     d_fus = fusionar_distancias(d_rostro, d_cuerpo, alpha=alpha)
#     print(f"alpha={alpha:.2f} ->", evaluar_matriz_distancias(d_fus, ids_prueba))
'''),
    md("## R5: Escalabilidad de busqueda en galeria (10^2 a 10^5 embeddings en CPU)\nVerifica la meta de la Propuesta v4: busqueda en una galeria de 10 000 embeddings en menos de 50 ms en CPU."),
    code('''
from osos.reid import benchmark_busqueda_galeria
r5 = pd.DataFrame(benchmark_busqueda_galeria(tamanos=(100, 1000, 10000, 100000), dim=128))
display(r5.round(3))
os.makedirs(f"{SALIDA}/reid", exist_ok=True)
r5.to_csv(f"{SALIDA}/reid/R5_escalabilidad_galeria.csv", index=False)
'''),
])

# ------------------------------------------------------------------ Notebook 6: Prototipo Gradio
guardar("06_prototipo_gradio.ipynb", [
    md("""
# Notebook 6. Prototipo Funcional (Gradio): Deteccion + Reidentificacion de Osos
Interfaz interactiva para la defensa grupal:
1. Sube una foto de camara trampa (RGB o infrarroja).
2. `SqueezeDet-Oso` detecta los osos, dibuja las cajas y recorta cada individuo.
3. `RedEmbedding` (SqueezeNet 1.1) extrae el vector de 128 valores y busca en la galeria por distancia coseno.
4. Indica si coincide con un individuo registrado (Top-3) o si corresponde a un **posible individuo nuevo**.
"""),
    code(PREPARAR),
    code('''
!pip -q install gradio
import os, json, cv2, torch, numpy as np, gradio as gr
from pathlib import Path
from osos.config import ConfigDeteccion, ConfigReID
from osos.entrenamiento import cargar_mejor, predecir
from osos.cajas import rejilla_anclas
from osos.imagenes import letterbox
from osos.modelo import a_tensor
from osos.reid import RedEmbedding, recortar, buscar_en_galeria, listar_individuos, extraer_embeddings

DISP = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RUTA_DET = f"{SALIDA}/squeezedet_completo_640_s0/mejor.pt"
RUTA_RES = f"{SALIDA}/squeezedet_completo_640_s0/resultados.json"
RUTA_REID = f"{SALIDA}/reid/estrategiaA_s0/final.pt"
GALERIA_DIR = f"{SALIDA}/datos_reid/andean_bearid"

det, cfgd, _ = cargar_mejor(RUTA_DET, DISP)
cfg_det = ConfigDeteccion(**cfgd)
umbral_det = json.load(open(RUTA_RES))["umbral"] if os.path.exists(RUTA_RES) else 0.35
anc = rejilla_anclas(det.tam_rejilla(cfg_det.tam_entrada), cfg_det.tam_entrada, cfg_det.anclas)

red_reid = RedEmbedding(128, preentrenado=True).to(DISP).eval()
if os.path.exists(RUTA_REID):
    red_reid.load_state_dict(torch.load(RUTA_REID, map_location=DISP, weights_only=False)["red"])
    print("Re-ID cargado desde:", RUTA_REID)
else:
    print("Aviso: usando SqueezeNet preentrenada en ImageNet (ejecutar Notebook 5 para pesos fine-tuned).")

emb_gal, ids_gal = np.zeros((0, 128), np.float32), np.array([])
if os.path.exists(GALERIA_DIR):
    items_g = listar_individuos(GALERIA_DIR)
    if items_g:
        emb_gal = extraer_embeddings(red_reid, [r for r, _ in items_g], 224)
        ids_gal = np.array([i for _, i in items_g])
        print(f"Galeria cargada: {len(items_g)} fotos de {len(set(ids_gal))} individuos.")

@torch.no_grad()
def analizar_foto(imagen_rgb, umbral_conf, umbral_reid):
    if imagen_rgb is None:
        return None, "Sube una imagen para analizar."
    tmp = "/tmp/_consulta_oso.jpg"
    img_bgr = cv2.cvtColor(imagen_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(tmp, img_bgr)
    preds = predecir(det, [{"imagen": tmp, "nombre": "consulta"}], cfg_det, anc, DISP, umbral=umbral_conf)
    cajas, scores = preds["consulta"]
    dibujo = imagen_rgb.copy()
    if len(cajas) == 0:
        return dibujo, "No se detectaron osos en la imagen (foto vacia)."
    lineas = [f"Se detectaron {len(cajas)} oso(s):"]
    for idx, (c, sc) in enumerate(zip(cajas, scores), start=1):
        x1, y1, x2, y2 = [int(v) for v in c]
        cv2.rectangle(dibujo, (x1, y1), (x2, y2), (159, 122, 175), 4)
        rec = recortar(img_bgr, c, margen=0.1)
        if rec.size > 0 and len(emb_gal) > 0:
            lb, _, _ = letterbox(rec, 224)
            q_emb = red_reid(a_tensor(lb)[None].to(DISP)).float().cpu().numpy()[0]
            res = buscar_en_galeria(q_emb, emb_gal, ids_gal, umbral=umbral_reid, top_k=3)
            etq = f"Oso #{idx}: {res['mejor_id']} ({sc:.2f})"
            top_txt = ", ".join(f"{t['individuo']} (dist={t['distancia_coseno']:.3f})" for t in res["top_k"])
            lineas.append(f"- Oso #{idx} | Confianza det: {sc:.2f} | Resultado: {res['mejor_id']} | Top-3: {top_txt}")
        else:
            etq = f"Oso #{idx} ({sc:.2f})"
            lineas.append(f"- Oso #{idx} | Confianza det: {sc:.2f} | (Sin galeria Re-ID cargada)")
        cv2.putText(dibujo, etq, (x1, max(28, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (159, 122, 175), 2)
    return dibujo, "\\n".join(lineas)

demo = gr.Interface(
    fn=analizar_foto,
    inputs=[
        gr.Image(type="numpy", label="Foto de camara trampa (RGB o infrarroja)"),
        gr.Slider(0.1, 0.9, value=float(umbral_det), step=0.05, label="Umbral de confianza (Deteccion)"),
        gr.Slider(0.1, 1.0, value=0.45, step=0.05, label="Umbral distancia coseno (Individuo conocido vs nuevo)"),
    ],
    outputs=[
        gr.Image(type="numpy", label="Detecciones"),
        gr.Textbox(lines=6, label="Resultado de Deteccion y Reidentificacion"),
    ],
    title="IODA - Deteccion y Reidentificacion de Osos de Anteojos (SqueezeNet 1.1)",
    description="Sube una foto de camara trampa para detectar osos y consultar la galeria de individuos."
)
demo.launch(share=True)
'''),
])
print("notebooks en", SALIDA)
