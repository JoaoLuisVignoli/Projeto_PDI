import cv2

from gaussian_filter import filtro_gaussiano
from salvar_imagens import salvar_etapa


def para_lab(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab)


def comparar_espacos(rgb):
    filtrada = filtro_gaussiano(rgb)
    return filtrada, cv2.cvtColor(filtrada, cv2.COLOR_RGB2HSV), para_lab(filtrada)


if __name__ == "__main__":
    salvar_etapa("Espacos_de_Cor", comparar_espacos, ("RGB", "HSV", "Lab"))
