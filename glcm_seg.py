import cv2
import numpy as np

from gaussian_filter import filtro_gaussiano
from salvar_imagens import salvar_etapa
from segmentacao_celular import estimar_celula, ajustar_contorno


def mapa_glcm(canal, janela, deslocamentos, propriedade):
    """Calcula a propriedade da GLCM simétrica a partir dos pares da janela."""
    raio = janela // 2
    borda = cv2.copyMakeBorder(canal, raio, raio, raio, raio, cv2.BORDER_REFLECT)
    borda = borda.astype(np.float64)
    altura, largura = canal.shape
    mapa = np.zeros((altura, largura), dtype=np.float64)

    for dx, dy in deslocamentos:
        # Os dois recortes alinham os pixels que formam um par nessa direção.
        h = borda.shape[0] - dy
        w = borda.shape[1] - abs(dx)
        x1, x2 = max(-dx, 0), max(dx, 0)
        primeiro = borda[:h, x1:x1 + w]
        segundo = borda[dy:dy + h, x2:x2 + w]
        if propriedade == "homogeneity":
            valores = 1 / (1 + (primeiro - segundo)**2)
        elif propriedade == "mean":
            valores = (primeiro + segundo) / 2
        else:
            raise ValueError(f"Propriedade GLCM desconhecida: {propriedade}")

        # A média dos pesos dos pares equivale à soma ponderada da GLCM
        # normalizada. Cada janela usa apenas pares inteiramente contidos nela.
        medias = cv2.boxFilter(valores, -1, (janela - abs(dx), janela - dy),
                               anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)
        mapa += medias[:altura, :largura]
    return mapa / len(deslocamentos)


def segmentar_mapa(filtrada, mapa, kernel=None):
    visual = cv2.normalize(mapa.astype(np.float32), None, 0, 255,
                           cv2.NORM_MINMAX).astype(np.uint8)
    mascara = estimar_celula(filtrada, textura=visual)
    if kernel is not None:
        mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, kernel)
    mascara = ajustar_contorno(filtrada, mascara)
    return filtrada, visual, cv2.bitwise_and(filtrada, filtrada, mask=mascara)


def segmentar_textura(rgb):
    filtrada = filtro_gaussiano(rgb)
    cinza = cv2.cvtColor(filtrada, cv2.COLOR_RGB2GRAY) // 4
    # Distância 4 nos ângulos 0°, 45°, 90° e 135°, arredondada na grade.
    direcoes = ((4, 0), (3, 3), (0, 4), (-3, 3))
    homogeneidade = mapa_glcm(cinza, 15, direcoes, "homogeneity")
    return segmentar_mapa(filtrada, 1 - homogeneidade)


if __name__ == "__main__":
    salvar_etapa("GLCM", segmentar_textura, ("Gaussiano", "Mapa_de_textura", "Segmentada"))
