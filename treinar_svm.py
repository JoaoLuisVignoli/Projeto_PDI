"""Treina e avalia uma SVM por tabela de descritores. Execute com --help para opções."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np


RAIZ = Path(__file__).resolve().parent


def carregar(tabela):
    with tabela.open(encoding="utf-8-sig", newline="") as arquivo:
        leitor = csv.DictReader(arquivo)
        atributos = [k for k in leitor.fieldnames if k.startswith(("forma_", "cor_", "textura_"))]
        linhas = sorted(leitor, key=lambda r: (r["classe"], r["imagem"]))
    if not atributos or not linhas:
        raise ValueError(f"Tabela sem descritores ou amostras: {tabela}")
    chaves = [(r["classe"], r["imagem"]) for r in linhas]
    if len(set(chaves)) != len(chaves):
        raise ValueError("A tabela contém imagens repetidas.")
    x = np.array([[float(r[k]) for k in atributos] for r in linhas], dtype=np.float64)
    if not np.isfinite(x).all() or any(r["status"] != "ok" for r in linhas):
        raise ValueError("Revise as linhas com falha ou atributos ausentes antes de treinar.")
    classes, y = np.unique([c for c, _ in chaves], return_inverse=True)
    # No conjunto local, o último sufixo numérico identifica o recorte do campo.
    grupos = []
    for _, nome in chaves:
        base = Path(nome).stem
        campo, _, recorte = base.rpartition("_")
        grupos.append(campo if campo and recorte.isdigit() else base)
    return chaves, atributos, x, classes, y.astype(np.int32), np.array(grupos)


def dividir_grupos(y, grupos, proporcoes, rng):
    """Escolhe uma partição por contagens de classe, sem consultar atributos."""
    unicos, ids = np.unique(grupos, return_inverse=True)
    n_classes = int(y.max()) + 1
    contagens = np.zeros((len(unicos), n_classes), int)
    np.add.at(contagens, (ids, y), 1)
    alvo = proporcoes[:, None] * contagens.sum(axis=0)
    limites = np.rint(np.cumsum(proporcoes)[:-1] * len(unicos)).astype(int)
    melhor_erro = np.inf
    melhor = None
    for _ in range(300):
        partes = np.split(rng.permutation(len(unicos)), limites)
        observado = np.array([contagens[p].sum(axis=0) for p in partes])
        if (observado == 0).any():
            continue
        erro = np.square((observado - alvo) / alvo).sum()
        if erro < melhor_erro:
            melhor_erro = erro
            melhor = partes
    if melhor is None:
        raise ValueError("Grupos insuficientes para representar todas as classes em cada divisão.")
    return [np.flatnonzero(np.isin(ids, parte)) for parte in melhor]


def balancear(indices, y, rng):
    por_classe = [indices[y[indices] == classe] for classe in np.unique(y)]
    n = min(map(len, por_classe))
    if n == 0:
        raise ValueError("Uma classe ficou sem amostras de treino.")
    amostras = np.concatenate([rng.choice(parte, n, replace=False) for parte in por_classe])
    return rng.permutation(amostras)


def ajustar(x, y, c, gamma):
    media, escala = x.mean(axis=0), x.std(axis=0)
    escala[escala < 1e-12] = 1
    svm = cv2.ml.SVM_create()
    svm.setType(cv2.ml.SVM_C_SVC)
    svm.setKernel(cv2.ml.SVM_RBF)
    svm.setC(c)
    svm.setGamma(gamma)
    ok = svm.train(((x - media) / escala).astype(np.float32), cv2.ml.ROW_SAMPLE, y)
    if not ok:
        raise RuntimeError("OpenCV não conseguiu ajustar a SVM.")
    return svm, media, escala


def prever(modelo, x):
    svm, media, escala = modelo
    return svm.predict(((x - media) / escala).astype(np.float32))[1].ravel().astype(int)


def avaliar(y, pred, classes):
    matriz = np.zeros((len(classes), len(classes)), int)
    np.add.at(matriz, (y, pred), 1)
    acertos = matriz.diagonal()
    recall = acertos / matriz.sum(axis=1)
    f1 = 2 * acertos / (matriz.sum(axis=1) + matriz.sum(axis=0))
    return {"acuracia": float(acertos.sum() / len(y)), "f1_macro": float(f1.mean()),
            "recall_por_classe": dict(zip(classes, recall.tolist())),
            "matriz_real_por_predita": matriz.tolist()}


def treinar(tabela, saida, fracao_teste, semente):
    chaves, atributos, x, classes, y, grupos = carregar(tabela)
    rng = np.random.default_rng(semente)
    disponiveis, teste = dividir_grupos(y, grupos, np.array([1-fracao_teste, fracao_teste]), rng)
    treino = balancear(disponiveis, y, rng)

    # Validação interna apenas no treino. Cada ajuste aprende sua própria escala.
    partes = dividir_grupos(y[treino], grupos[treino], np.full(3, 1/3), rng)
    dobras = []
    for parte in partes:
        validacao = treino[parte]
        ajuste = balancear(np.setdiff1d(treino, validacao), y, rng)
        dobras.append((ajuste, validacao))
    melhor_f1 = -1
    for c in (0.1, 1.0, 10.0, 100.0):
        for gamma in (0.1 / len(atributos), 1 / len(atributos), 10 / len(atributos)):
            resultados = []
            for ajuste, validacao in dobras:
                modelo = ajustar(x[ajuste], y[ajuste], c, gamma)
                pred = prever(modelo, x[validacao])
                resultados.append(avaliar(y[validacao], pred, classes)["f1_macro"])
            f1 = float(np.mean(resultados))
            if f1 > melhor_f1:
                melhor_f1, parametros = f1, (c, gamma)

    modelo = ajustar(x[treino], y[treino], *parametros)
    predicoes = prever(modelo, x[teste])
    metricas = avaliar(y[teste], predicoes, classes)
    pasta = saida / tabela.stem
    pasta.mkdir(parents=True, exist_ok=True)
    modelo[0].save(str(pasta / "svm.xml"))
    info = dict(tabela=tabela.name, semente=semente, fracao_teste_alvo=fracao_teste,
                classes=classes.tolist(), atributos=atributos,
                media=modelo[1].tolist(), escala=modelo[2].tolist(),
                C=parametros[0], gamma=parametros[1], f1_macro_validacao=melhor_f1,
                treino_por_classe=np.bincount(y[treino]).tolist(),
                teste_por_classe=np.bincount(y[teste]).tolist(), **metricas)
    (pasta / "resultado.json").write_text(json.dumps(info, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
    usos = ["reserva"] * len(y)
    previsoes = [""] * len(y)
    for i in treino:
        usos[i] = "treino"
    for i, pred in zip(teste, predicoes):
        usos[i], previsoes[i] = "teste", classes[pred]
    with (pasta / "divisao_e_previsoes.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["classe_real", "imagem", "grupo", "uso", "classe_predita"])
        writer.writerows((c, nome, grupos[i], usos[i], previsoes[i])
                         for i, (c, nome) in enumerate(chaves))
    print(f"{tabela.name}: treino={len(treino)}, teste={len(teste)}, "
          f"F1 macro={metricas['f1_macro']:.4f}, acurácia={metricas['acuracia']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tabelas", nargs="+", type=Path,
                        default=[RAIZ / "Descritores" / f"descritores_{m}.csv"
                                 for m in ("otsu", "kmeans")])
    parser.add_argument("--teste", type=float, default=0.2, help="Fração aproximada para teste.")
    parser.add_argument("--semente", type=int, default=42)
    parser.add_argument("--saida", type=Path, default=RAIZ / "Resultados_SVM")
    args = parser.parse_args()
    if not 0 < args.teste < 1:
        parser.error("--teste deve estar entre 0 e 1.")
    for arquivo in args.tabelas:
        treinar(arquivo, args.saida, args.teste, args.semente)
