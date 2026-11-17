"""Arquitectura: EEGNet por modalidad, clasificador unimodal y fusión tardía (decision layers)."""
from .config import *

# =======================================================
# ARQUITECTURA EEGNET (convolución temporal + depthwise espacial + separable)
# (EMB_POOL y HIDDEN_UNITS son argumentos del constructor, de modo que un modelo
#  guardado se reconstruye con SU configuración y no con la del notebook actual)
# =======================================================
class EEGNetBackbone(nn.Module):
    """EEGNet (Lawhern et al., 2018). Entrada: (B, 1, canales, tiempo). Salida: embedding (B, EEGNET_F2)
    en [0, 1]. Los hiperparámetros salen de EEGNET_* (ver celda de configuración)."""
    def __init__(self, emb_pool=None):
        super(EEGNetBackbone, self).__init__()
        emb_pool = tuple(EMB_POOL if emb_pool is None else emb_pool)
        assert len(eeg_channels) == len(emg_channels), 'EEG y EMG deben tener el mismo nº de canales'
        n_ch = len(eeg_channels)
        F1, D, F2 = EEGNET_F1, EEGNET_D, EEGNET_F2
        k, ks = EEGNET_KERN, EEGNET_SEP_KERN

        # --- Bloque 1: convolución temporal (filtros de frecuencia) ---
        # padding 'same' explícito (como Keras: izquierda (k-1)//2, derecha k//2) para núcleos pares
        self.pad_t  = nn.ZeroPad2d(((k - 1) // 2, k // 2, 0, 0))
        self.conv_t = nn.Conv2d(1, F1, (1, k), bias=False)
        self.bn1    = nn.BatchNorm2d(F1)
        # --- convolución espacial depthwise: D filtros espaciales por cada filtro temporal ---
        self.conv_s = nn.Conv2d(F1, F1 * D, (n_ch, 1), groups=F1, bias=False)
        self.bn2    = nn.BatchNorm2d(F1 * D)
        self.pool1  = nn.AvgPool2d((1, EEGNET_POOL1))
        self.drop1  = nn.Dropout(EEGNET_DROPOUT)
        # --- Bloque 2: convolución separable = depthwise temporal + pointwise 1x1 ---
        self.pad_dw  = nn.ZeroPad2d(((ks - 1) // 2, ks // 2, 0, 0))
        self.conv_dw = nn.Conv2d(F1 * D, F1 * D, (1, ks), groups=F1 * D, bias=False)
        self.conv_pw = nn.Conv2d(F1 * D, F2, (1, 1), bias=False)
        self.bn3     = nn.BatchNorm2d(F2)
        self.pool2   = nn.AvgPool2d((1, EEGNET_POOL2))
        self.drop2   = nn.Dropout(EEGNET_DROPOUT)
        self.avgpool = nn.AdaptiveAvgPool2d(emb_pool)

    def forward(self, x):
        x = self.bn1(self.conv_t(self.pad_t(x)))          # (B, F1, C, T)
        x = F.elu(self.bn2(self.conv_s(x)))               # (B, F1*D, 1, T)
        x = self.drop1(self.pool1(x))                     # (B, F1*D, 1, T/4)
        x = self.conv_pw(self.conv_dw(self.pad_dw(x)))    # (B, F2, 1, T/4)
        x = self.drop2(self.pool2(F.elu(self.bn3(x))))    # (B, F2, 1, T/32)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return torch.sigmoid(x)


def get_embedding_size(emb_pool=None):
    dummy = torch.zeros(1, 1, 8, 1024)
    backbone = EEGNetBackbone(emb_pool)
    backbone.eval()
    with torch.no_grad():
        out = backbone(dummy)
    return out.shape[1]

EMBEDDING_SIZE = get_embedding_size()
print(f'Embedding size: {EMBEDDING_SIZE}')


class UnimodalClassifier(nn.Module):
    """Backbone + cabeza de clasificación para UNA sola modalidad.
    Se usa para pre-entrenar cada extractor de características de forma
    independiente antes de construir la red de fusión."""
    def __init__(self, emb_pool=None):
        super(UnimodalClassifier, self).__init__()
        self.backbone = EEGNetBackbone(emb_pool)
        self.fc = nn.Linear(get_embedding_size(emb_pool), 1)

    def forward(self, x):
        return self.fc(self.backbone(x))


class LateFusionModel(nn.Module):
    def __init__(self, pretrained_eeg_backbone=None, pretrained_emg_backbone=None,
                 freeze_backbones=False, hidden_units=None, emb_pool=None):
        super(LateFusionModel, self).__init__()
        hidden_units = HIDDEN_UNITS if hidden_units is None else hidden_units
        emb_size = get_embedding_size(emb_pool)
        self.backbone_eeg = EEGNetBackbone(emb_pool)
        self.backbone_emg = EEGNetBackbone(emb_pool)

        if pretrained_eeg_backbone is not None:
            self.backbone_eeg.load_state_dict(pretrained_eeg_backbone)
        if pretrained_emg_backbone is not None:
            self.backbone_emg.load_state_dict(pretrained_emg_backbone)

        self.freeze_backbones = freeze_backbones
        if freeze_backbones:
            for p in self.backbone_eeg.parameters():
                p.requires_grad = False
            for p in self.backbone_emg.parameters():
                p.requires_grad = False

        self.decision = nn.Sequential(
            nn.Linear(emb_size * 2, hidden_units),
            nn.ReLU(),
            nn.Linear(hidden_units, 1),
        )

    def train(self, mode=True):
        # Mantiene los backbones congelados en modo eval (sin dropout,
        # BatchNorm con estadísticas fijas) incluso cuando se llama
        # model.train() sobre la red de fusión completa.
        super(LateFusionModel, self).train(mode)
        if self.freeze_backbones:
            self.backbone_eeg.eval()
            self.backbone_emg.eval()
        return self

    def forward(self, x_eeg, x_emg):
        fused = torch.cat([self.backbone_eeg(x_eeg), self.backbone_emg(x_emg)], dim=1)
        return self.decision(fused)


def extraer_backbone(unimodal_state):
    """state_dict de UnimodalClassifier -> state_dict solo del backbone."""
    p = 'backbone.'
    return {k[len(p):]: v for k, v in unimodal_state.items() if k.startswith(p)}

__all__ = [n for n in dir() if not n.startswith('__')]
