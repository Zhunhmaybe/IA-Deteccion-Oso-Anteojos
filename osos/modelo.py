"""SqueezeDet-Oso: detector de una sola etapa sobre SqueezeNet 1.1 (estilo SqueezeDet, Wu et al. 2017).

  foto 640x640 -> SqueezeNet 1.1 (features, pesos ImageNet) -> 512 x 39 x 39
              -> [Fire10, Fire11]  (solo variante "completo")  -> 768 x 39 x 39
              -> Dropout -> ConvDet 3x3 -> 9 anclas x (4 desplazamientos + 1 confianza) = 45 canales

A 416 px la rejilla queda de 25 x 25.
"""
import math

import torch
import torch.nn as nn
from torchvision.models import squeezenet1_1, SqueezeNet1_1_Weights
from torchvision.models.squeezenet import Fire


class SqueezeDetOso(nn.Module):
    def __init__(self, num_anclas=9, variante="completo", preentrenado=True, prob_dropout=0.5,
                 num_clases=1):
        super().__init__()
        pesos = SqueezeNet1_1_Weights.IMAGENET1K_V1 if preentrenado else None
        self.backbone = squeezenet1_1(weights=pesos).features      # 13 capas, salida 512 canales
        if variante == "completo":
            self.extra = nn.Sequential(Fire(512, 96, 384, 384), Fire(768, 96, 384, 384))
            canales = 768
        elif variante == "lite":
            self.extra = nn.Identity()
            canales = 512
        else:
            raise ValueError("variante debe ser 'completo' o 'lite'")
        self.dropout = nn.Dropout2d(prob_dropout)
        self.num_anclas = num_anclas
        self.num_clases = num_clases
        self.sal_por_ancla = 4 + num_clases
        self.convdet = nn.Conv2d(canales, num_anclas * self.sal_por_ancla, kernel_size=3, padding=1)
        self._iniciar_cabeza()

    def _iniciar_cabeza(self):
        nn.init.normal_(self.convdet.weight, std=0.001)
        nn.init.zeros_(self.convdet.bias)
        # Sesgo inicial de la confianza para que empiece prediciendo "casi todo es fondo"
        # (truco de RetinaNet: evita que la perdida focal explote al inicio).
        prior = 0.01
        b = self.convdet.bias.view(self.num_anclas, self.sal_por_ancla)
        with torch.no_grad():
            b[:, 4:].fill_(-math.log((1 - prior) / prior))

    def forward(self, x):
        """x: (B,3,H,W) normalizada con media/desv. de ImageNet.

        Devuelve deltas (B, A, 4) y logits de confianza:
          - si num_clases == 1: (B, A)
          - si num_clases > 1:  (B, A, num_clases)
        con A = Gh*Gw*K en el mismo orden que cajas.rejilla_anclas (fila, columna, ancla).
        """
        f = self.extra(self.backbone(x))
        f = self.dropout(f)
        y = self.convdet(f)                                        # (B, K*(4+C), Gh, Gw)
        b, _, gh, gw = y.shape
        y = y.view(b, self.num_anclas, self.sal_por_ancla, gh, gw).permute(0, 3, 4, 1, 2)
        y = y.reshape(b, -1, self.sal_por_ancla)
        logits = y[..., 4] if self.num_clases == 1 else y[..., 4:]
        return y[..., :4], logits

    @torch.no_grad()
    def tam_rejilla(self, tam_entrada):
        x = torch.zeros(1, 3, tam_entrada, tam_entrada, device=next(self.parameters()).device)
        f = self.extra(self.backbone(x))
        return tuple(f.shape[-2:])


def contar_parametros(modelo):
    return sum(p.numel() for p in modelo.parameters())


MEDIA_IMAGENET = (0.485, 0.456, 0.406)
DESV_IMAGENET = (0.229, 0.224, 0.225)


def a_tensor(img_bgr_letterbox):
    """Imagen BGR uint8 (H,W,3) -> tensor (3,H,W) RGB normalizado como ImageNet."""
    t = torch.from_numpy(img_bgr_letterbox[..., ::-1].copy()).permute(2, 0, 1).float() / 255.0
    media = torch.tensor(MEDIA_IMAGENET).view(3, 1, 1)
    desv = torch.tensor(DESV_IMAGENET).view(3, 1, 1)
    return (t - media) / desv
