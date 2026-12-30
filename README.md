# Deteccion y reidentificacion de osos de anteojos con SqueezeNet

Proyecto de aula de Big Data (UTN, oct. 2026 - feb. 2027). Docente: Ivan Garcia PhD.
Integrantes: Oskar Jurado, Anahi Lopez, David Ramos.

Un solo modelo base, **SqueezeNet 1.1**, para las dos etapas:

1. **Deteccion** con SqueezeDet-Oso: SqueezeNet + Fire10/Fire11 + ConvDet (9 anclas, rejilla 39x39 a 640 px).
2. **Reidentificacion** con aprendizaje metrico: SqueezeNet -> embedding de 128 numeros, perdida triplet batch-hard.

Linea base: YOLO26n de la tesis de Martin Vallejos (dataset `deteccionoso` en Kaggle).

## Estructura

```
osos/                 codigo del proyecto
  config.py           todos los valores de los experimentos
  cajas.py            IoU, anclas k-means, codificacion, asignacion, NMS (numpy)
  imagenes.py         lectura, letterbox y aumento de datos (OpenCV)
  dataset.py          lectura del dataset de la tesis, YOLO -> COCO, subconjuntos E5
  metricas.py         umbral, metricas por caja y por foto, Rank-k, mAP, ARI, NMI, Silhouette
  modelo.py           SqueezeDet-Oso (completo y lite)
  perdidas.py         focal + Smooth L1; triplet batch-hard
  entrenamiento.py    Dataset, bucle con AMP y checkpoints, inferencia
  evaluacion.py       pycocotools y reporte por fuente
  velocidad.py        medicion en CPU con el protocolo de la tesis
  reid.py             red de embeddings, muestreo PK, entrenamiento y extraccion
notebooks/
  01_datos_y_anclas.ipynb              verificar datos, calcular anclas (sin GPU)
  02_modelo_y_entrenamiento.ipynb      costo del modelo (thop) y E1, E2, E3 (GPU)
  03_comparacion_yolo26n_cpu.ipynb     E4: misma CPU para los dos modelos
  04_escalabilidad_y_resultados.ipynb  E5 y tabla final (GPU)
  05_reidentificacion_triplet.ipynb    estrategias A y B, fusion R4 y escalabilidad R5 (GPU)
  06_prototipo_gradio.ipynb            prototipo interactivo Gradio: foto -> caja -> individuo o nuevo
pruebas/test_sin_torch.py              pruebas con un dataset sintetico
```

## Como ejecutar (Google Colab Pro)

1. Subir esta carpeta a GitHub (o copiarla a `MyDrive/osos_squeezenet/codigo`).
2. En Colab: agregar los secretos `KAGGLE_USERNAME` y `KAGGLE_KEY` (para descargar el dataset).
3. Ejecutar los notebooks en orden: 01 -> 02 (E1, luego E2, luego E3) -> 03 -> 04 -> 05 -> 06.
   En cada uno, poner la URL del repositorio en `REPO_URL` (o dejarla vacia si copiaste la carpeta a Drive).
4. Todo se guarda en `MyDrive/osos_squeezenet/`. Si Colab se desconecta, volver a ejecutar la celda:
   el entrenamiento continua desde el ultimo checkpoint.

Pruebas locales (no necesitan PyTorch): `python pruebas/test_sin_torch.py`
