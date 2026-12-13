"""Validação cruzada aninhada (5 externas, 3 internas), agrupada por campo,
comparando SVM com pesos, sem pesos
e com subamostragem. Coloque na mesma pasta de treinar_svm.py."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from treinar_svm import RAIZ, avaliar, carregar, dividir_grupos, prever


MODOS = ("com_pesos", "sem_pesos", "subamostragem")


def subamostrar(y, semente=42):
    """Sorteia, de cada classe, a mesma quantidade da classe menos frequente."""
    rng = np.random.default_rng(semente)
    menor = np.bincount(y).min()
    escolhidos = [rng.choice(np.flatnonzero(y == c), menor, replace=False)
                  for c in np.unique(y)]
    return np.sort(np.concatenate(escolhidos))


def ajustar(x, y, c, gamma, modo):
    # Só as amostras de ajuste são cortadas. Validação e teste ficam completos.
    if modo == "subamostragem":
        manter = subamostrar(y)
        x, y = x[manter], y[manter]
    # Padronização calculada apenas com as amostras de ajuste.
    media, escala = x.mean(axis=0), x.std(axis=0)
    escala[escala < 1e-12] = 1
    svm = cv2.ml.SVM_create()
    svm.setType(cv2.ml.SVM_C_SVC)
    svm.setKernel(cv2.ml.SVM_RBF)
    svm.setC(c)
    svm.setGamma(gamma)
    if modo == "com_pesos":
        contagens = np.bincount(y)
        svm.setClassWeights((len(y) / (len(contagens) * contagens)).astype(np.float32))
    if not svm.train(((x - media) / escala).astype(np.float32), cv2.ml.ROW_SAMPLE, y):
        raise RuntimeError("OpenCV não conseguiu ajustar a SVM.")
    return svm, media, escala


def criar_dobras(indices, y, grupos, k, rng):
    """Lista de (treino, teste), sem repetir campo entre os dois."""
    partes = dividir_grupos(y[indices], grupos[indices], np.full(k, 1 / k), rng)
    return [(np.setdiff1d(indices, indices[p]), indices[p]) for p in partes]


def escolher_parametros(x, y, dobras, classes, modo):
    melhor_f1, melhor = -1, None
    n = x.shape[1]
    for c in (0.1, 1.0, 10.0, 100.0):
        for gamma in (0.1 / n, 1 / n, 10 / n):
            notas = []
            for treino, validacao in dobras:
                modelo = ajustar(x[treino], y[treino], c, gamma, modo)
                pred = prever(modelo, x[validacao])
                notas.append(avaliar(y[validacao], pred, classes)["f1_macro"])
            if np.mean(notas) > melhor_f1:
                melhor_f1, melhor = np.mean(notas), (c, gamma)
    return melhor


def resumo(valores):
    return {"media": float(np.mean(valores)), "desvio": float(np.std(valores, ddof=1))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tabelas", nargs="+", type=Path,
                        default=[RAIZ / "Descritores" / f"descritores_{m}.csv"
                                 for m in ("otsu", "kmeans")])
    parser.add_argument("--saida", type=Path, default=RAIZ / "Resultados_CV_3")
    parser.add_argument("--semente", type=int, default=42)
    args = parser.parse_args()
    args.saida.mkdir(parents=True, exist_ok=True)

    referencia = externas = internas = None
    linhas, final = [], {}
    for tabela in args.tabelas:
        chaves, _, x, classes, y, grupos = carregar(tabela)
        if referencia is None:
            referencia = chaves
            rng = np.random.default_rng(args.semente)
            externas = criar_dobras(np.arange(len(y)), y, grupos, 5, rng)
            # As dobras são criadas uma vez e usadas em todas as combinações.
            internas = [criar_dobras(treino, y, grupos, 3, rng) for treino, _ in externas]
        elif chaves != referencia:
            raise ValueError("As tabelas precisam conter exatamente as mesmas imagens.")

        for modo in MODOS:
            nome = f"{tabela.stem}_{modo}"
            metricas, preditas = [], np.full(len(y), -1)
            for i, ((treino, teste), dobras) in enumerate(zip(externas, internas), 1):
                c, gamma = escolher_parametros(x, y, dobras, classes, modo)
                modelo = ajustar(x[treino], y[treino], c, gamma, modo)
                preditas[teste] = prever(modelo, x[teste])
                m = avaliar(y[teste], preditas[teste], classes)
                metricas.append(m)
                linhas.append(dict(experimento=nome, dobra=i, C=c, gamma=gamma,
                                   f1_macro=m["f1_macro"], acuracia=m["acuracia"],
                                   **{f"recall_{k}": v for k, v in m["recall_por_classe"].items()}))
                print(f"{nome} dobra {i}/5: F1 macro={m['f1_macro']:.4f}", flush=True)

            final[nome] = {
                "f1_macro": resumo([m["f1_macro"] for m in metricas]),
                "acuracia": resumo([m["acuracia"] for m in metricas]),
                "recall_por_classe": {str(k): resumo([m["recall_por_classe"][k] for m in metricas])
                                      for k in classes},
                "classes": [str(k) for k in classes],
                # Soma das cinco dobras: cada imagem aparece uma única vez.
                "matriz_real_por_predita": avaliar(y, preditas, classes)["matriz_real_por_predita"],
            }

    with (args.saida / "por_dobra.csv").open("w", encoding="utf-8-sig", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=list(linhas[0]))
        escritor.writeheader()
        escritor.writerows(linhas)
    (args.saida / "resumo.json").write_text(json.dumps(final, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
    print()
    for nome, r in final.items():
        f1 = r["f1_macro"]
        print(f"{nome}: F1 macro = {100 * f1['media']:.2f} ± {100 * f1['desvio']:.2f}%")


if __name__ == "__main__":
    main()