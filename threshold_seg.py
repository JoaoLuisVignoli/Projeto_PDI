import cv2
import numpy as np

from color_space import para_lab
from gaussian_filter import filtro_gaussiano
from load_images import carregar_rgb
from salvar_imagens import salvar_etapa
from segmentacao_celular import estimar_celula, ajustar_contorno


def limites_lab(grupos):
    # O notebook usa os máximos do lote inteiro, incluindo todas as classes.
    max_a = max_b = 0
    for arquivos in grupos.values():
        for arquivo in arquivos:
            lab = para_lab(filtro_gaussiano(carregar_rgb(arquivo)))
            max_a = max(max_a, int(lab[:, :, 1].max()))
            max_b = max(max_b, int(lab[:, :, 2].max()))
    inferior = np.array([0, 0.9 * max_a, 0], dtype=np.uint8)
    superior = np.array([255, max_a, max_b], dtype=np.uint8)
    return inferior, superior


def segmentar_por_cor(rgb, limites=None):
    filtrada = filtro_gaussiano(rgb)
    inicial = estimar_celula(filtrada) if limites is None else cv2.inRange(para_lab(filtrada), *limites)
    mascara = ajustar_contorno(filtrada, inicial)
    return filtrada, mascara, cv2.bitwise_and(filtrada, filtrada, mask=mascara)


if __name__ == "__main__":
    salvar_etapa("Threshold", segmentar_por_cor, ("Gaussiano", "Mascara", "Segmentada"))
