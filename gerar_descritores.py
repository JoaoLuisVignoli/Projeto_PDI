"""Gera um CSV por método, com uma linha por imagem. Veja python gerar_descritores.py --help.

No treino, use como X apenas as colunas forma_*, cor_* e textura_*. Para o
experimento apenas nuclear, selecione forma_nucleo_*, cor_nucleo_* e
textura_nucleo_*. Compare métodos com a mesma divisão das imagens.
"""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from skimage.feature import local_binary_pattern, peak_local_max
from skimage.measure import regionprops
from skimage.segmentation import watershed

from load_images import carregar_rgb, grupos_de_arquivos, input_path
from salvar_imagens import PASTA_SAIDA


FORMA = ("celula_area", "citoplasma_area", "razao_nc", "nucleo_area",
         "nucleo_perimetro", "nucleo_excentricidade", "nucleo_circularidade",
         "nucleo_solidez", "nucleo_lobulos")
CANAIS = ("L", "a", "b")
PROPRIEDADES = ("contraste", "homogeneidade", "energia", "correlacao")
DISTANCIAS = (1, 3)
REGIOES = ("nucleo", "citoplasma")


def colunas():
    nomes = ["imagem", "classe", "metodo", "status"]
    nomes.extend("forma_" + f for f in FORMA)
    for regiao in REGIOES:
        nomes.extend(f"cor_{regiao}_{c}_{s}" for c in CANAIS for s in ("media", "dp"))
        nomes.extend(f"cor_{regiao}_{c}_hist{i}" for c in ("a", "b") for i in range(8))
        nomes.extend(f"textura_{regiao}_glcm_{p}_d{d}" for d in DISTANCIAS for p in PROPRIEDADES)
        nomes.extend(f"textura_{regiao}_lbp{i}" for i in range(10))
    return nomes


def lobulos(mask):
    # O relevo da distância separa regiões unidas por pontes estreitas.
    binaria = np.pad(mask.astype(np.uint8), 1)
    distancia = cv2.distanceTransform(binaria, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    raio = np.sqrt(mask.sum() / np.pi)
    picos = peak_local_max(distancia, min_distance=max(2, round(0.23 * raio)),
                           threshold_abs=max(0.0, 0.10 * distancia.max()),
                           labels=binaria, exclude_border=False)
    marcas = np.zeros(binaria.shape, np.int32)
    marcas[tuple(picos.T)] = np.arange(1, len(picos) + 1)
    partes = watershed(-distancia, marcas, mask=binaria)
    areas = np.bincount(partes.ravel())[1:]
    return int(np.count_nonzero(areas >= max(1, 0.04 * mask.sum())))


def forma(nucleo, citoplasma):
    an, ac = int(nucleo.sum()), int(citoplasma.sum())
    dados = {"celula_area": an + ac, "nucleo_area": an, "citoplasma_area": ac,
             "razao_nc": an / ac if an and ac else None}
    if an:
        binaria = nucleo.astype(np.uint8)
        contornos, _ = cv2.findContours(binaria, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        perimetro = sum(cv2.arcLength(c, True) for c in contornos)
        # O mesmo rótulo reúne todos os componentes nucleares em uma região.
        regiao = regionprops(binaria)[0]
        dados.update(nucleo_perimetro=perimetro, nucleo_excentricidade=regiao.eccentricity,
                     nucleo_circularidade=4 * np.pi * an / perimetro**2 if perimetro else None,
                     nucleo_solidez=regiao.solidity, nucleo_lobulos=lobulos(nucleo))
    return {"forma_" + k: v for k, v in dados.items()}


def glcm_regional(quantizada, regiao, distancia):
    """GLCM simétrica normalizada. Cada direção tem o mesmo peso na média."""
    diag = round(distancia / np.sqrt(2))
    desvios = ((0, distancia), (diag, diag), (distancia, 0), (diag, -diag))
    h, w = regiao.shape
    niveis = np.arange(32)
    delta2 = (niveis[:, None] - niveis)**2
    medidas = []
    for dy, dx in desvios:
        if h <= dy or w <= abs(dx):
            continue
        origem = np.s_[:h-dy, max(0, -dx):w-max(0, dx)]
        vizinho = np.s_[dy:, max(0, dx):w-max(0, -dx)]
        pares = regiao[origem] & regiao[vizinho]
        if not pares.any():
            continue
        indices = 32 * quantizada[origem][pares] + quantizada[vizinho][pares]
        contagem = np.bincount(indices, minlength=1024).reshape(32, 32)
        p = (contagem + contagem.T) / (2 * indices.size)
        marginal = p.sum(axis=0)
        centrado = niveis - marginal @ niveis
        variancia = marginal @ (centrado**2)
        corr = centrado @ p @ centrado / variancia if variancia > 1e-12 else 1.0
        medidas.append(((p * delta2).sum(), (p / (1 + delta2)).sum(),
                        np.sqrt(np.square(p).sum()), corr))
    return np.mean(medidas, axis=0) if medidas else (None,) * 4


def atributos_regionais(lab, quantizada, lbp, regiao, nome):
    if not regiao.any():
        return {}
    pixels = lab[regiao]
    dados = {}
    for i, canal in enumerate(CANAIS):
        valores = pixels[:, i]
        dados[f"cor_{nome}_{canal}_media"] = valores.mean()
        dados[f"cor_{nome}_{canal}_dp"] = valores.std()
        if canal != "L":
            hist = np.histogram(valores, bins=8, range=(-128, 128))[0] / len(valores)
            dados.update({f"cor_{nome}_{canal}_hist{j}": v for j, v in enumerate(hist)})
    for d in DISTANCIAS:
        medidas = glcm_regional(quantizada, regiao, d)
        for chave, valor in zip(PROPRIEDADES, medidas):
            dados[f"textura_{nome}_glcm_{chave}_d{d}"] = valor
    interior = cv2.erode(regiao.astype(np.uint8), np.ones((3, 3), np.uint8),
                         borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    if interior.any():
        hist = np.bincount(lbp[interior], minlength=10) / interior.sum()
        dados.update({f"textura_{nome}_lbp{i}": v for i, v in enumerate(hist)})
    return dados


def ler_mascara(pasta, nome, tamanho):
    caminho = pasta / nome
    if not caminho.is_file():
        raise ValueError(f"máscara ausente: {caminho}")
    imagem = cv2.imread(str(caminho), cv2.IMREAD_GRAYSCALE)
    if imagem is None or imagem.shape != tamanho:
        raise ValueError(f"máscara inválida: {caminho}")
    return imagem > 0


def nucleo_kmeans(lab, celula):
    """Dois grupos em Lab dentro da célula. O grupo mais escuro estima o núcleo."""
    pixels = lab[celula]
    mask = np.zeros_like(celula)
    if len(pixels) < 2 or np.all(pixels == pixels[0]):
        return mask
    cv2.setRNGSeed(42)
    criterio = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 40, 0.1)
    _, rotulos, centros = cv2.kmeans(pixels, 2, None, criterio, 3, cv2.KMEANS_PP_CENTERS)
    mask[celula] = rotulos.ravel() == centros[:, 0].argmin()
    return mask


def extrair(tarefa, pasta_mascaras, metodo, contraste, ganho_azul, referencias=None):
    arquivo, classe, nome = tarefa
    linha = dict(imagem=arquivo.name, classe=classe, metodo=metodo, status="ok")
    try:
        rgb = carregar_rgb(arquivo)
        tamanho_original = rgb.shape[:2]
        pasta = pasta_mascaras / classe
        celula = ler_mascara(pasta / "Mascara_celula", nome, rgb.shape[:2])
        if not celula.any():
            linha["status"] = "celula_vazia"
            if referencias is not None and (referencias / classe / nome).is_file():
                ref = ler_mascara(referencias / classe, nome, tamanho_original)
                linha["avaliacao_dice_nucleo"] = linha["avaliacao_iou_nucleo"] = float(not ref.any())
            return linha
        # Recortar reduz o custo sem redimensionar o leucócito.
        x, y, w, h = cv2.boundingRect(celula.astype(np.uint8))
        roi = np.s_[y:y+h, x:x+w]
        if metodo == "otsu":
            cito = ler_mascara(pasta / "Mascara_citoplasma", nome, rgb.shape[:2])[roi]
        celula = celula[roi]
        rgb = rgb[roi].astype(np.float32) / 255
        rgb = (rgb - 0.5) * contraste + 0.5
        rgb[:, :, 2] *= ganho_azul
        lab = cv2.cvtColor(np.clip(rgb, 0, 1), cv2.COLOR_RGB2Lab)
        nucleo = celula & ~cito if metodo == "otsu" else nucleo_kmeans(lab, celula)
        citoplasma = celula & ~nucleo
        if referencias is not None and (referencias / classe / nome).is_file():
            # Conta também o núcleo de referência que caiu fora do recorte estimado.
            ref = ler_mascara(referencias / classe, nome, tamanho_original)
            comum = np.count_nonzero(nucleo & ref[roi])
            soma = np.count_nonzero(nucleo) + np.count_nonzero(ref)
            linha["avaliacao_dice_nucleo"] = 2 * comum / soma if soma else 1.0
            linha["avaliacao_iou_nucleo"] = comum / (soma - comum) if soma else 1.0
        luminosidade = np.rint(lab[:, :, 0] * 2.55).clip(0, 255).astype(np.uint8)
        quantizada = (luminosidade // 8).astype(np.int32)
        lbp = local_binary_pattern(luminosidade, 8, 1, method="uniform").astype(np.uint8)
        linha.update(forma(nucleo, citoplasma))
        for nome_regiao, mask in zip(REGIOES, (nucleo, citoplasma)):
            linha.update(atributos_regionais(lab, quantizada, lbp, mask, nome_regiao))
            if not mask.any():
                linha["status"] = nome_regiao + "_vazio"
    except (ValueError, OSError, cv2.error) as erro:
        linha["status"] = str(erro)
    return linha


def tarefas(entrada):
    for classe, arquivos in grupos_de_arquivos(entrada).items():
        colisoes = len({p.stem.casefold() for p in arquivos}) < len(arquivos)
        for p in arquivos:
            yield p, classe, (p.name if colisoes else p.stem) + ".png"


def gerar(args, metodo):
    destino = args.saida / f"descritores_{metodo}.csv"
    funcao = partial(extrair, pasta_mascaras=args.mascaras, metodo=metodo,
                     contraste=args.contraste, ganho_azul=args.ganho_azul,
                     referencias=args.referencias_nucleares)
    total = avisos = 0
    temp = NamedTemporaryFile(dir=args.saida, mode="w", encoding="utf-8-sig",
                              newline="", delete=False)
    caminho = Path(temp.name)
    try:
        with temp, ProcessPoolExecutor(args.processos, initializer=cv2.setNumThreads,
                                       initargs=(1,)) as pool:
            campos = colunas()
            if args.referencias_nucleares is not None:
                campos.extend(("avaliacao_dice_nucleo", "avaliacao_iou_nucleo"))
            escritor = csv.DictWriter(temp, fieldnames=campos)
            escritor.writeheader()
            for linha in pool.map(funcao, tarefas(args.entrada), chunksize=12):
                escritor.writerow(linha)
                total += 1
                avisos += linha["status"] != "ok"
        if not total:
            raise ValueError("Nenhuma imagem encontrada na pasta de entrada.")
        caminho.replace(destino)
    finally:
        caminho.unlink(missing_ok=True)
    print(f"{destino}: {total} imagens, {avisos} com aviso.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entrada", type=Path, default=input_path)
    parser.add_argument("--mascaras", type=Path, default=PASTA_SAIDA / "Crescimento_de_Regiao")
    parser.add_argument("--saida", type=Path, help="Diretório para os CSVs.")
    parser.add_argument("--referencias-nucleares", type=Path,
                        help="Pasta opcional classe/nome.png com máscaras binárias do núcleo.")
    parser.add_argument("--metodo", choices=("otsu", "kmeans", "ambos"), default="ambos")
    parser.add_argument("--processos", type=int, default=4)
    parser.add_argument("--contraste", type=float, default=1.0)
    parser.add_argument("--ganho-azul", type=float, default=1.0,
                        help="Simula variação de coloração. 1 preserva a imagem.")
    args = parser.parse_args()
    if args.processos < 1 or not all(np.isfinite(v) and v > 0 for v in (args.contraste, args.ganho_azul)):
        parser.error("Processos, contraste e ganho devem ser positivos e finitos.")
    if args.saida is None:
        args.saida = Path(__file__).resolve().parent / "Descritores"
        if (args.contraste, args.ganho_azul) != (1, 1):
            args.saida /= f"contraste_{args.contraste}_azul_{args.ganho_azul}"
    args.saida.mkdir(parents=True, exist_ok=True)
    for metodo in (("otsu", "kmeans") if args.metodo == "ambos" else (args.metodo,)):
        gerar(args, metodo)
