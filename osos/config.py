"""Configuracion central del proyecto.

Todos los valores que se usan en los experimentos estan aqui, para que los
notebooks solo cambien lo necesario (variante, tamano de entrada, semilla).
Los valores que vienen de la tesis de M. Vallejos se marcan con [tesis].
"""
from dataclasses import dataclass, field, asdict
from typing import List, Tuple


@dataclass
class ConfigDeteccion:
    # Datos
    raiz_dataset: str = "/content/deteccionoso"   # carpeta con images/, labels/, dataset.yaml
    carpeta_salida: str = "/content/drive/MyDrive/osos_squeezenet"  # checkpoints y resultados

    # Modelo
    variante: str = "completo"          # "completo" (con Fire10/Fire11) o "lite"
    tam_entrada: int = 640              # [tesis] 640 px; E3 usa 416
    num_clases: int = 1                 # 1 = solo "oso" (E1-E5); 2 = "oso" y "rostro" (E6)
    nombres_clases: Tuple[str, ...] = ("oso",)
    num_anclas: int = 9
    anclas: List[Tuple[float, float]] = field(default_factory=list)  # (ancho, alto) en px a tam_entrada
    prob_dropout: float = 0.5

    # Entrenamiento
    epocas: int = 100                   # [tesis]
    lote: int = 64                      # [tesis] 64; si no cabe en la GPU usar 32
    tasa_aprendizaje: float = 0.002     # [tesis] AdamW 0.002
    decaimiento_pesos: float = 5e-4
    epocas_calentamiento: int = 3
    semilla: int = 0                    # [tesis] semillas 0 y 1
    usar_amp: bool = True               # precision mixta FP16 (ahorra unidades de computo)
    trabajadores: int = 2
    fraccion_entrenamiento: float = 1.0 # E5: 0.25, 0.5, 1.0
    cachear_imagenes: bool = False      # en False evita que fork duplique ~3.3 GB por worker en Colab T4 (12.7 GB RAM)

    # Asignacion de anclas y perdida
    iou_positivo: float = 0.5
    iou_negativo: float = 0.4
    focal_alfa: float = 0.25
    focal_gamma: float = 2.0
    peso_cajas: float = 5.0

    # Aumento de datos [tesis]: brillo, saturacion, tono, Mosaic, volteo, escala y traslacion, sin rotacion
    prob_mosaic: float = 0.5
    prob_volteo: float = 0.5
    escala: float = 0.5                 # factor aleatorio en [1-escala, 1+escala]
    traslacion: float = 0.1
    hsv_h: float = 0.015
    hsv_s: float = 0.7
    hsv_v: float = 0.4
    prob_grises: float = 0.3            # fotos diurnas pasadas a gris (riesgo: pocas nocturnas de oso andino)
    epocas_sin_mosaic: int = 10         # se apaga Mosaic al final, como hace Ultralytics

    # Post-proceso
    umbral_conf_eval: float = 0.001     # umbral bajo para calcular mAP
    iou_nms: float = 0.5
    max_detecciones: int = 100

    def nombre_corrida(self) -> str:
        frac = "" if self.fraccion_entrenamiento >= 1 else f"_f{int(self.fraccion_entrenamiento*100)}"
        cls = "" if self.num_clases == 1 else f"_{self.num_clases}c"
        return f"squeezedet_{self.variante}_{self.tam_entrada}{cls}_s{self.semilla}{frac}"

    def como_dict(self):
        return asdict(self)


@dataclass
class ConfigReID:
    raiz_individuos: str = "/content/andean_bearid"  # una carpeta por individuo
    carpeta_salida: str = "/content/drive/MyDrive/osos_squeezenet/reid"
    tam_entrada: int = 224
    dim_embedding: int = 128
    p_individuos: int = 8               # muestreo PK: P individuos x K fotos por lote
    k_fotos: int = 4
    margen: float = 0.3
    epocas: int = 60
    tasa_aprendizaje: float = 3e-4
    decaimiento_pesos: float = 5e-4
    fraccion_individuos_prueba: float = 0.3
    semilla: int = 0
    usar_amp: bool = True
    prob_volteo: float = 0.0            # 0.0 por Propuesta v4: marcas faciales/pecho son asimetricas
    minado: str = "hard"                # "hard" (Estrategia A) o "semi_hard" (Estrategia B)
    alpha_fusion: float = 0.5           # peso del rostro en d = alpha*d_rostro + (1-alpha)*d_cuerpo
    # Estrategia B (sin etiquetas)
    hueco_secuencia_s: int = 60         # fotos de la misma camara a menos de 60 s = misma secuencia
    hdbscan_min_cluster: int = 3
