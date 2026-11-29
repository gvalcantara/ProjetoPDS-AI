import numpy as np
import cv2

from src import ClassificadorTimes, Deteccao, Rastreamento


def track(id_, box):
    return Rastreamento(id_, Deteccao(box, .9, 0, 0))


def test_two_teams_and_temporal_consensus():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    frame[:, :50] = (0, 0, 255)
    frame[:, 50:] = (255, 0, 0)
    tracks = [track(1, (0, 0, 50, 100)), track(2, (50, 0, 100, 100))]
    classifier = ClassificadorTimes()
    assert classifier.centros_rgb() == {}
    assert classifier.atualizar(frame, tracks) == {1: None, 2: None}
    teams = classifier.atualizar(frame, tracks)
    assert set(teams.values()) == {0, 1}
    cores = classifier.centros_rgb()
    assert set(cores) == {0, 1}
    assert cores[teams[1]][0] > 240 and cores[teams[1]][2] < 20
    assert cores[teams[2]][2] > 240 and cores[teams[2]][0] < 20
    noisy = frame.copy()
    noisy[:, :50] = (255, 0, 0)
    assert classifier.atualizar(noisy, tracks) == teams
    assert classifier.time(99) is None


def test_invalid_crops_and_indistinguishable_colors():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    classifier = ClassificadorTimes(min_amostras=1)
    tracks = [track(1, (0, 0, 50, 100)), track(2, (50, 0, 100, 100)),
              track(3, (-20, -20, -10, -10))]
    assert classifier.atualizar(frame, tracks) == {1: None, 2: None, 3: None}
    assert classifier.extrair_cor(frame, (float('nan'), 0, 10, 10)) is None


def test_representative_color_resists_outlier_without_changing_clusters():
    frame = np.zeros((100, 250, 3), dtype=np.uint8)
    for index, bgr in enumerate([(0, 0, 255), (0, 0, 255), (0, 80, 160),
                                 (255, 0, 0), (255, 0, 0)]):
        frame[:, index * 50:(index + 1) * 50] = bgr
    tracks = [track(i, (i * 50, 0, (i + 1) * 50, 100)) for i in range(5)]
    classifier = ClassificadorTimes(min_amostras=1)
    teams = classifier.atualizar(frame, tracks)
    assert teams[0] == teams[1] == teams[2]
    assert teams[3] == teams[4] != teams[0]
    red = classifier.centros_rgb()[teams[0]]
    assert red[0] > 240 and red[1] < 20 and red[2] < 20


def test_shirt_crop_uses_central_half_of_previous_dimensions():
    frame = np.zeros((200, 100, 3), dtype=np.uint8)
    frame[47:82, 35:65] = (0, 0, 255)
    expected = cv2.cvtColor(np.array([[[0, 0, 255]]], dtype=np.uint8), cv2.COLOR_BGR2LAB)[0, 0]
    np.testing.assert_array_equal(ClassificadorTimes.extrair_cor(frame, (0, 0, 100, 200)), expected)
