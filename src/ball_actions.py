"""Offline ball-action spotting compatible with the SoccerTrack v2 BAS notebook.

The upstream baseline is distributed under the MIT license:
https://github.com/AtomScott/SoccerTrack-v2/blob/a752d294df2a0e816e827b70f284980698f5a50e/baselines/bas/train.py
"""

from dataclasses import dataclass
from pathlib import Path
from importlib.resources import as_file, files
import math


ROTULOS_BAS = (
    "Pass", "Drive", "Header", "High Pass", "Out", "Cross", "Throw In",
    "Shot", "Ball Player Block", "Player Successful Tackle", "Free Kick", "Goal",
)
REVISAO_BAS = "a752d294df2a0e816e827b70f284980698f5a50e"


@dataclass(frozen=True)
class AcaoBola:
    """Predicted class, confidence and seconds from the start of the input video."""
    instante: float
    rotulo: str
    confianca: float


def _dispositivo_torch(dispositivo):
    import torch
    if dispositivo is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if isinstance(dispositivo, int) or (isinstance(dispositivo, str) and dispositivo.isdigit()):
        dispositivo = f"cuda:{dispositivo}"
    return torch.device(dispositivo)


class ModeloTemporalBAS:
    """Load and apply the notebook's compact T-DEED-style temporal network."""

    def __init__(self, caminho_pesos, dispositivo=None):
        import torch
        from torch import nn

        self.dispositivo = _dispositivo_torch(dispositivo)
        checkpoint = torch.load(Path(caminho_pesos), map_location="cpu", weights_only=True)
        if checkpoint.get("revision") != REVISAO_BAS or tuple(checkpoint.get("labels", ())) != ROTULOS_BAS:
            raise ValueError("Checkpoint BAS incompatível com a arquitetura ou ordem de classes suportada.")
        self.features = checkpoint["feature_cfg"]
        self.config = checkpoint["spotter_cfg"]
        if self.features.get("name") != "mvit_b_16x4" or self.features.get("embed_dim") != 768:
            raise ValueError("Configuração de extrator BAS não suportada.")
        hidden = int(self.config["hidden"])

        class Spotter(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = nn.Linear(768, hidden)
                self.act = nn.GELU()
                self.blocks = nn.ModuleList([
                    nn.Sequential(nn.Conv1d(hidden, hidden, 3, padding=1), nn.GELU(),
                                  nn.Conv1d(hidden, hidden, 3, padding=1)) for _ in range(2)
                ])
                self.norm = nn.LayerNorm(hidden)
                self.head = nn.Linear(hidden, len(ROTULOS_BAS) + 1)

            def forward(self, x):
                h = self.act(self.proj(x)).transpose(1, 2)
                for block in self.blocks:
                    h = h + block(h)
                return self.head(self.norm(h.transpose(1, 2)))

        self.rede = Spotter()
        self.rede.load_state_dict(checkpoint["state_dict"], strict=True)
        self.rede.to(self.dispositivo).eval()

    def prever(self, features):
        import numpy as np
        import torch

        features = np.asarray(features, dtype=np.float32)
        if features.ndim != 2 or features.shape[1] != 768:
            raise ValueError("Features devem ter formato (clipes, 768).")
        if not len(features):
            return np.empty((0, len(ROTULOS_BAS) + 1), dtype=np.float32)
        with torch.inference_mode():
            x = torch.as_tensor(features, device=self.dispositivo).unsqueeze(0)
            return torch.softmax(self.rede(x), dim=-1)[0].cpu().numpy()


class ExtratorFeaturesBAS:
    """Generate MViT features from a video in sequential, bounded batches."""

    def __init__(self, config, dispositivo=None, tamanho_lote=4):
        import torch
        from torchvision.models.video import MViT_V1_B_Weights, mvit_v1_b

        if tamanho_lote < 1:
            raise ValueError("O tamanho do lote deve ser positivo.")
        self.config = config
        self.dispositivo = _dispositivo_torch(dispositivo)
        self.tamanho_lote = tamanho_lote
        weights = MViT_V1_B_Weights.KINETICS400_V1
        self.transformacao = weights.transforms()
        self.rede = mvit_v1_b(weights=weights)
        self.rede.head = torch.nn.Identity()
        self.rede.to(self.dispositivo).eval()

    def extrair(self, caminho_video):
        import cv2
        import numpy as np
        import torch

        cap = cv2.VideoCapture(str(caminho_video))
        if not cap.isOpened():
            cap.release()
            raise ValueError(f"Não foi possível abrir o vídeo: {caminho_video}")
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            raw_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            count = int(raw_count) if math.isfinite(raw_count) and raw_count > 0 else 0
            clip_s = float(self.config["clip_s"])
            stride_s = float(self.config["stride_s"])
            nframes = int(self.config["num_frames"])
            if not math.isfinite(fps) or fps <= 0:
                raise ValueError("O vídeo não informa uma taxa de quadros válida para o BAS.")
            if not math.isfinite(clip_s) or not math.isfinite(stride_s) or clip_s <= 0 or stride_s <= 0 or nframes <= 0:
                raise ValueError("Configuração de clipe BAS inválida.")
            if not count:
                # MediaRecorder WebM commonly omits duration and frame count. Count
                # sequentially, then reopen; do not rely on seeking being supported.
                while cap.grab():
                    count += 1
                cap.release()
                if not count:
                    raise ValueError("O vídeo não contém quadros legíveis para o BAS.")
                cap = cv2.VideoCapture(str(caminho_video))
                if not cap.isOpened():
                    raise ValueError(f"Não foi possível reabrir o vídeo: {caminho_video}")
            num = max(0, math.floor((count / fps - clip_s) / stride_s) + 1)
            if not num:
                raise ValueError("O vídeo é menor que um clipe BAS completo.")
            span = round(clip_s * fps)
            if span < 1:
                raise ValueError("Clipe menor que um quadro.")
            starts = np.rint(np.arange(num) * stride_s * fps).astype(int)
            indices = [np.linspace(s, s + span - 1, nframes).round().astype(int) for s in starts]
            requested = {}
            for clip_id, frame_ids in enumerate(indices):
                for frame in set(map(int, frame_ids)):
                    requested.setdefault(frame, []).append(clip_id)
            active, batch, output = {}, [], []
            next_clip = 0
            with torch.inference_mode():
                for frame_idx in range(int(indices[-1][-1]) + 1):
                    ok, frame = cap.read()
                    if not ok:
                        raise RuntimeError(f"Falha ao ler o quadro {frame_idx} de {caminho_video}.")
                    if frame_idx not in requested:
                        continue
                    rgb = torch.from_numpy(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)
                    for clip_id in requested[frame_idx]:
                        active.setdefault(clip_id, {})[frame_idx] = rgb
                    while next_clip < num and frame_idx == indices[next_clip][-1]:
                        frames = active.pop(next_clip)
                        clip = torch.stack([frames[int(i)] for i in indices[next_clip]])
                        batch.append(self.transformacao(clip))
                        next_clip += 1
                        if len(batch) == self.tamanho_lote or next_clip == num:
                            output.append(self.rede(torch.stack(batch).to(self.dispositivo)).cpu().numpy())
                            batch.clear()
            if next_clip != num:
                raise RuntimeError("A extração de clipes foi interrompida.")
            centers = (np.arange(num) * stride_s + clip_s / 2).astype(np.float64)
            return np.concatenate(output).astype(np.float32), centers
        finally:
            cap.release()


class DecodificadorAcoesBAS:
    """Convert per-class probabilities to events using upstream peak picking and NMS."""

    def __init__(self, config):
        self.config = config

    def decodificar(self, probabilidades, instantes):
        import numpy as np

        probs = np.asarray(probabilidades)
        times = np.asarray(instantes, dtype=float)
        if probs.ndim != 2 or probs.shape != (len(times), len(ROTULOS_BAS) + 1):
            raise ValueError("Probabilidades e instantes têm formatos incompatíveis.")
        if not np.isfinite(probs).all() or not np.isfinite(times).all():
            raise ValueError("Probabilidades e instantes devem ser finitos.")
        if len(times) > 1 and np.any(np.diff(times) <= 0):
            raise ValueError("Os instantes devem estar em ordem crescente.")
        janela = float(self.config.get("nms_window_s", 1.0))
        limiar = float(self.config.get("min_confidence", 0.3))
        acima_fundo = bool(self.config.get("require_above_background", True))
        maximo = int(self.config.get("max_peaks_per_class", 0))
        acoes = []
        for classe, rotulo in enumerate(ROTULOS_BAS, 1):
            track = probs[:, classe]
            peaks = []
            for i, valor in enumerate(track):
                left = track[i - 1] if i else -1.0
                right = track[i + 1] if i + 1 < len(track) else -1.0
                if valor < left or valor < right or valor < limiar or (acima_fundo and valor <= probs[i, 0]):
                    continue
                peaks.append((float(valor), i))
            peaks.sort(key=lambda item: item[0], reverse=True)
            kept = []
            for confidence, index in peaks:
                if maximo and len(kept) >= maximo:
                    break
                if all(abs(times[index] - t) > janela for t in kept):
                    kept.append(times[index])
                    acoes.append(AcaoBola(float(times[index]), rotulo, confidence))
        return sorted(acoes, key=lambda acao: acao.instante)


class DetectorAcoesBola:
    """Run the trained BAS checkpoint on a video, returning timestamped events."""

    def __init__(self, caminho_pesos=None, dispositivo=None, tamanho_lote=4):
        if caminho_pesos is None:
            recurso = files(__package__).joinpath("data", "bas_spotter.pt")
            with as_file(recurso) as pesos:
                self.modelo = ModeloTemporalBAS(pesos, dispositivo)
        else:
            self.modelo = ModeloTemporalBAS(caminho_pesos, dispositivo)
        self.extrator = ExtratorFeaturesBAS(self.modelo.features, self.modelo.dispositivo, tamanho_lote)
        self.decodificador = DecodificadorAcoesBAS(self.modelo.config)

    def processar(self, caminho_video):
        features, instantes = self.extrator.extrair(caminho_video)
        probabilidades = self.modelo.prever(features)
        return self.decodificador.decodificar(probabilidades, instantes)
