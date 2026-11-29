"""Separate tracked players into two teams using shirt colors."""

import cv2
import numpy as np


class ClassificadorTimes:
    """Cluster per-track mean shirt colors; labels are arbitrary per video.

    Uses deterministic two-center K-means in Lab space. A running average
    gives each track one vote regardless of its duration.
    """

    def __init__(self, distancia_minima=20.0, min_amostras=2):
        if distancia_minima <= 0 or min_amostras < 1:
            raise ValueError("Invalid team classifier parameters.")
        self.distancia_minima = distancia_minima
        self.min_amostras = min_amostras
        self._cores = {}
        self._centros = None
        self._times = {}

    @staticmethod
    def extrair_cor(quadro, caixa):
        if quadro.ndim != 3 or quadro.shape[2] != 3 or not np.isfinite(caixa).all():
            return None
        x1, y1, x2, y2 = caixa
        if x2 <= x1 or y2 <= y1:
            return None
        altura, largura = quadro.shape[:2]
        esquerda = max(0, int(x1 + .35 * (x2 - x1)))
        direita = min(largura, int(x1 + .65 * (x2 - x1)))
        topo = max(0, int(y1 + .2375 * (y2 - y1)))
        base = min(altura, int(y1 + .4125 * (y2 - y1)))
        if direita - esquerda < 4 or base - topo < 4:
            return None
        regiao = quadro[topo:base, esquerda:direita]
        lab = cv2.cvtColor(regiao, cv2.COLOR_BGR2LAB)
        return np.median(lab.reshape(-1, 3), axis=0).astype(float)

    def atualizar(self, quadro, rastreamentos):
        for rastreamento in rastreamentos:
            cor = self.extrair_cor(quadro, rastreamento.deteccao.caixa)
            if cor is None:
                continue
            media, quantidade = self._cores.get(rastreamento.id, (np.zeros(3), 0))
            quantidade += 1
            self._cores[rastreamento.id] = (media + (cor - media) / quantidade, quantidade)
        self._agrupar()
        return {r.id: self._times.get(r.id) for r in rastreamentos}

    def _agrupar(self):
        ids = sorted(i for i, (_, n) in self._cores.items() if n >= self.min_amostras)
        if len(ids) < 2:
            return
        cores = np.array([self._cores[i][0] for i in ids])
        if self._centros is None:
            distancias = np.linalg.norm(cores[:, None] - cores[None, :], axis=2)
            a, b = np.unravel_index(np.argmax(distancias), distancias.shape)
            if distancias[a, b] < self.distancia_minima:
                return
            centros = cores[[a, b]].copy()
        else:
            centros = self._centros.copy()
        for _ in range(30):
            distancias = np.linalg.norm(cores[:, None] - centros[None, :], axis=2)
            grupos = distancias.argmin(axis=1)
            if len(set(grupos)) < 2:
                return
            novos = np.array([cores[grupos == i].mean(axis=0) for i in range(2)])
            if np.allclose(centros, novos):
                break
            centros = novos
        if np.linalg.norm(centros[0] - centros[1]) < self.distancia_minima:
            return
        self._centros = centros
        self._times = {id_: int(grupo) for id_, grupo in zip(ids, grupos)}

    def time(self, id_rastreamento):
        return self._times.get(id_rastreamento)

    def centros_rgb(self):
        """Return representative team colors as RGB triples, or an empty mapping.

        Select the track color nearest to the coordinate-wise median for each
        team. Unlike a K-means centroid, this is a color observed on one track
        (averaged over time), rather than a mixture of different players.
        The keys match the team IDs returned by ``time``.
        """
        if self._centros is None:
            return {}
        representantes = []
        for time in range(2):
            cores = np.array([self._cores[id_][0] for id_, grupo in sorted(self._times.items()) if grupo == time])
            mediana = np.median(cores, axis=0)
            representantes.append(cores[np.linalg.norm(cores - mediana, axis=1).argmin()])
        lab = np.clip(np.rint(representantes), 0, 255).astype(np.uint8).reshape(1, 2, 3)
        rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).reshape(2, 3)
        return {i: tuple(int(c) for c in cor) for i, cor in enumerate(rgb)}
