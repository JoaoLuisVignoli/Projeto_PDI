import cv2
import numpy as np


def ajustar_contorno(rgb, mascara, suavidade=6, raio_relativo=0.29):
    """Procura a borda externa contínua ao redor do leucócito central."""
    h, w = mascara.shape
    if not np.any(mascara):
        return mascara.copy()
    lado = min(h, w)
    # O centro do recorte é uma estimativa mais estável que o núcleo excêntrico.
    y, x = np.nonzero(mascara)
    cx, cy = (w - 1) / 2, (h - 1) / 2
    if len(x):
        cx += np.clip(x.mean() - cx, -0.07 * lado, 0.07 * lado)
        cy += np.clip(y.mean() - cy, -0.07 * lado, 0.07 * lado)
    ang = np.arange(120) * (2 * np.pi / 120)
    raios = np.linspace(0.045, 0.49, 90) * lado
    xx = (cx + np.cos(ang)[:, None] * raios).astype(np.float32)
    yy = (cy + np.sin(ang)[:, None] * raios).astype(np.float32)
    polar = cv2.remap(rgb, xx, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    polar = cv2.GaussianBlur(polar.astype(np.float32), (5, 3), 1)
    dentro = cv2.remap(mascara, xx, yy, cv2.INTER_NEAREST).astype(np.float32) / 255
    diferenca = polar[:, 4:] - polar[:, :-4]
    borda = np.minimum(np.linalg.norm(diferenca, axis=2), 50)
    # Evidência de citoplasma além da borda indica um recorte no interior da célula.
    excesso = polar[:, :, 2] - polar[:, :, 1]
    fundo = np.median(excesso[:, -8:])
    fora = np.minimum(np.arange(4, excesso.shape[1]) + 3, excesso.shape[1] - 1)
    borda -= 1.5 * np.maximum(excesso[:, fora] - fundo - 8, 0)
    borda += 8 * (dentro[:, :-4] - dentro[:, 4:])
    borda -= 11 * ((raios[2:-2] / lado - raio_relativo) / 0.12)**2
    # Programação dinâmica penaliza saltos de raio entre ângulos vizinhos.
    indices = np.arange(borda.shape[1])
    vizinhos = np.clip(indices[:, None] + np.arange(-5, 6), 0, len(indices) - 1)
    custo = suavidade * np.abs(vizinhos - indices[:, None])
    anterior = np.zeros_like(borda, dtype=np.int32)
    pontos = borda[0]
    for i in range(1, len(ang) * 2):
        opcoes = pontos[vizinhos] - custo
        anterior[i % len(ang)] = vizinhos[indices, opcoes.argmax(axis=1)]
        pontos = borda[i % len(ang)] + opcoes.max(axis=1)
    j = pontos.argmax()
    caminho = np.empty(len(ang), dtype=int)
    for i in reversed(range(len(ang))):
        caminho[i] = j + 2
        j = anterior[i, j]
    pos = np.arange(len(ang)), caminho
    vertices = np.column_stack((xx[pos], yy[pos])).round().astype(np.int32)
    return cv2.fillPoly(np.zeros_like(mascara), [vertices], 255)


def disco(raio):
    tamanho = 2 * raio + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tamanho, tamanho))


def componente_central(mascara):
    """Seleciona uma célula pela área e proximidade ao centro do recorte."""
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    saida = np.zeros_like(mascara)
    melhor = 0
    h, w = mascara.shape
    for contorno in contornos:
        m = cv2.moments(contorno)
        if m["m00"] == 0:
            continue
        dx = m["m10"] / m["m00"] - w / 2
        dy = m["m01"] / m["m00"] - h / 2
        peso = m["m00"] * np.exp(-(dx**2 + dy**2) / (2 * (0.14 * min(h, w))**2))
        if peso > melhor:
            melhor, escolhido = peso, contorno
    if melhor:
        cv2.drawContours(saida, [escolhido], -1, 255, cv2.FILLED)
    return saida


def estimar_celula(rgb, limiar=24, textura=None, peso_textura=10.0):
    """Estima o excesso de azul sobre verde em relação ao fundo de cada recorte."""
    h, w = rgb.shape[:2]
    pequena = cv2.resize(rgb, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
    azul = pequena[:, :, 2].astype(np.float32)
    sinal = azul - pequena[:, :, 1]
    fundo = np.median(np.concatenate((sinal[0], sinal[-1], sinal[:, 0], sinal[:, -1])))
    sinal -= fundo
    if textura is not None:
        sinal += peso_textura * cv2.resize(textura, (pequena.shape[1], pequena.shape[0])) / 255.0
    raio = max(1, round(min(pequena.shape[:2]) * 0.012))
    candidatos = (sinal > limiar).astype(np.uint8) * 255
    candidatos = cv2.morphologyEx(candidatos, cv2.MORPH_OPEN, disco(1))
    candidatos = cv2.morphologyEx(candidatos, cv2.MORPH_CLOSE, disco(raio))
    celula = componente_central(candidatos)
    return cv2.resize(celula, (w, h), interpolation=cv2.INTER_NEAREST)
