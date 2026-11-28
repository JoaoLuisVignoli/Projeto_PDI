import cv2
import numpy as np

from color_space import para_lab
from gaussian_filter import filtro_gaussiano
from segmentacao_celular import ajustar_contorno
from salvar_imagens import salvar_etapa


def crescer_regiao(filtrada, nucleo, fator_crescimento=0.55):
    altura, largura = nucleo.shape
    semente = np.zeros_like(nucleo)
    celula = np.zeros_like(nucleo)
    quantidade, rotulos = cv2.connectedComponents(nucleo, connectivity=8)

    if quantidade > 1:
        # A soma dos pesos favorece núcleos maiores e mais próximos do centro.
        y, x = np.ogrid[:altura, :largura]
        dist2 = (y - (altura - 1) / 2)**2 + (x - (largura - 1) / 2)**2
        sigma = 0.16 * min(altura, largura)
        pesos = np.exp(-dist2 / (2 * sigma**2))
        soma = np.bincount(rotulos.ravel(), weights=pesos.ravel())
        semente[rotulos == 1 + np.argmax(soma[1:])] = 255

        # O deslocamento preserva as diferenças negativas para o Otsu em uint16.
        vermelho = filtrada[:, :, 0].astype(np.int16)
        rg = (vermelho - filtrada[:, :, 1] + 255).astype(np.uint16)
        otsu, _ = cv2.threshold(rg, 0, 65535, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        base = np.median(rg)
        candidatos = np.where(rg > base + fator_crescimento * (otsu - base),
                              255, 0).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        candidatos = cv2.morphologyEx(candidatos, cv2.MORPH_CLOSE, kernel)
        candidatos = cv2.bitwise_or(candidatos, semente)

        _, regioes = cv2.connectedComponents(candidatos, connectivity=8)
        y0, x0 = np.argwhere(semente)[0]
        celula[regioes == regioes[y0, x0]] = 255
        contornos, _ = cv2.findContours(celula, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(celula, contornos, -1, 255, cv2.FILLED)

    celula = ajustar_contorno(filtrada, celula)
    semente = cv2.bitwise_and(semente, celula)
    citoplasma = cv2.bitwise_and(celula, cv2.bitwise_not(nucleo))
    segmentada = cv2.bitwise_and(filtrada, filtrada, mask=celula)
    return semente, celula, citoplasma, segmentada


def resultados_regiao(rgb, limites=None):
    filtrada = filtro_gaussiano(rgb)
    lab = para_lab(filtrada)
    if limites is None:
        _, nucleo = cv2.threshold(lab[:, :, 1], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        nucleo = cv2.inRange(lab, *limites)
    semente, celula, citoplasma, segmentada = crescer_regiao(filtrada, nucleo)
    contornos, _ = cv2.findContours(celula, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contorno_rgb = cv2.drawContours(filtrada.copy(), contornos, -1, (0, 255, 0), 1)
    return semente, celula, citoplasma, contorno_rgb, segmentada


def comparar_regiao(rgb, limites=None):
    semente, _, _, contorno_rgb, segmentada = resultados_regiao(rgb, limites)
    return semente, contorno_rgb, segmentada


if __name__ == "__main__":
    salvar_etapa("Crescimento_de_Regiao", resultados_regiao,
                 ("Semente", "Mascara_celula", "Mascara_citoplasma", "Contorno", "Segmentada"))
