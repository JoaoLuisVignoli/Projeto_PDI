import cv2

from color_space import para_lab
from gaussian_filter import filtro_gaussiano
from glcm_seg import mapa_glcm, segmentar_mapa
from salvar_imagens import salvar_etapa


def segmentar_textura_media(rgb):
    filtrada = filtro_gaussiano(rgb)
    canal_a = para_lab(filtrada)[:, :, 1] // 16
    direcoes = ((1, 0), (1, 1), (0, 1), (-1, 1))
    media = mapa_glcm(canal_a, 9, direcoes, "mean")
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    return segmentar_mapa(filtrada, media, kernel)


if __name__ == "__main__":
    salvar_etapa("GLCM_Media", segmentar_textura_media,
                 ("Gaussiano", "Mapa_de_textura", "Segmentada"))
