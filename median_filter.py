import cv2

from salvar_imagens import salvar_etapa


def filtro_mediana(rgb):
    return cv2.medianBlur(rgb, 3)


if __name__ == "__main__":
    salvar_etapa("Mediana", filtro_mediana)
