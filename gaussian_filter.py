import cv2

from bilateral_filter import filtro_bilateral
from salvar_imagens import salvar_etapa


def filtro_gaussiano(rgb):
    return cv2.GaussianBlur(filtro_bilateral(rgb), (3, 3), 1)


if __name__ == "__main__":
    salvar_etapa("Gaussiano", filtro_gaussiano)
