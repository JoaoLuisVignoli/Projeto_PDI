import cv2

from median_filter import filtro_mediana
from salvar_imagens import salvar_etapa


def filtro_bilateral(rgb):
    return cv2.bilateralFilter(filtro_mediana(rgb), 5, 10, 10)


if __name__ == "__main__":
    salvar_etapa("Bilateral", filtro_bilateral)
