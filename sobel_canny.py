import cv2
import numpy as np

from gaussian_filter import filtro_gaussiano
from salvar_imagens import salvar_etapa


def detectar_bordas(rgb):
    cinza = cv2.cvtColor(filtro_gaussiano(rgb), cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(cinza, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(cinza, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.sqrt(gx**2 + gy**2)
    sobel = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return sobel, cv2.Canny(cinza, 10, 60)


if __name__ == "__main__":
    salvar_etapa("Sobel_Canny", detectar_bordas, ("Sobel", "Canny"))
