"""Evaluacion con pycocotools (mAP50 y mAP50-95) y reporte completo como el de la tesis."""
import contextlib
import io


from . import metricas as M
from .dataset import leer_etiquetas, leer_lista_fuente, yolo_a_coco
from .imagenes import yolo_a_xyxy


class EvaluadorCOCO:
    """Prepara una vez la verdad en formato COCO de una particion y evalua predicciones."""

    def __init__(self, registros):
        from pycocotools.coco import COCO
        self.registros = registros
        datos = yolo_a_coco(registros)
        self.id_por_nombre = {im["file_name"]: im["id"] for im in datos["images"]}
        self.tam_por_nombre = {im["file_name"]: (im["width"], im["height"]) for im in datos["images"]}
        with contextlib.redirect_stdout(io.StringIO()):
            self.coco_gt = COCO()
            self.coco_gt.dataset = datos
            self.coco_gt.createIndex()

    def verdad_xyxy(self):
        """dict nombre -> cajas xyxy en pixeles (para las metricas por foto y el umbral)."""
        out = {}
        for r in self.registros:
            w, h = self.tam_por_nombre[r["nombre"]]
            out[r["nombre"]] = yolo_a_xyxy(leer_etiquetas(r["etiquetas"]), w, h)
        return out

    def map(self, preds, nombres=None):
        """mAP50-95 y mAP50 (todas las fotos o solo las de 'nombres')."""
        from pycocotools.cocoeval import COCOeval
        resultados = []
        for nombre, (cajas, puntajes) in preds.items():
            if nombre not in self.id_por_nombre or (nombres is not None and nombre not in nombres):
                continue
            for c, s in zip(cajas, puntajes):
                resultados.append({"image_id": self.id_por_nombre[nombre], "category_id": 1,
                                   "bbox": [float(c[0]), float(c[1]), float(c[2] - c[0]),
                                            float(c[3] - c[1])], "score": float(s)})
        if not resultados:
            return {"mAP50-95": 0.0, "mAP50": 0.0}
        with contextlib.redirect_stdout(io.StringIO()):
            coco_dt = self.coco_gt.loadRes(resultados)
            ev = COCOeval(self.coco_gt, coco_dt, "bbox")
            if nombres is not None:
                ev.params.imgIds = [self.id_por_nombre[n] for n in nombres if n in self.id_por_nombre]
            ev.params.maxDets = [1, 10, 100]
            ev.evaluate(); ev.accumulate(); ev.summarize()
        return {"mAP50-95": float(ev.stats[0]), "mAP50": float(ev.stats[1])}


def nombres_por_fuente(raiz, particion, registros):
    """Usa las listas de la tesis (val_inat.txt, ...). Si no estan, separa por el prefijo ena24_."""
    out = {}
    for fuente in ("inat", "ena24"):
        lista = leer_lista_fuente(raiz, f"{particion}_{fuente}.txt")
        if lista is None:
            lista = {r["nombre"] for r in registros if r["fuente"] == fuente}
        out[fuente] = lista
    return out


def reporte_completo(preds_prueba, eval_prueba, umbral, fuentes):
    """Tabla de la tesis: mAP global y por fuente, fotos con oso detectadas y falsas alarmas."""
    gts = eval_prueba.verdad_xyxy()
    rep = {"umbral": umbral}
    rep.update({f"{k}": v for k, v in eval_prueba.map(preds_prueba).items()})
    rep.update({f"caja_{k}": v for k, v in M.metricas_caja(preds_prueba, gts, umbral).items()})
    for fuente, nombres in fuentes.items():
        m = eval_prueba.map(preds_prueba, nombres)
        rep[f"mAP50-95_{fuente}"] = m["mAP50-95"]
        rep[f"mAP50_{fuente}"] = m["mAP50"]
        pf = M.metricas_por_foto(M.filtrar(preds_prueba, nombres), M.filtrar(gts, nombres), umbral)
        rep[f"fotos_con_oso_detectadas_{fuente}"] = pf["fotos_con_oso_detectadas"]
        rep[f"falsas_alarmas_{fuente}"] = pf["falsas_alarmas"]
    return rep
