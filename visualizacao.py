import math

import matplotlib.pyplot as plt

from load_images import carregar_rgb, grupos_de_arquivos


def exibir_etapa(titulo, processar, colunas=(), grupos=None):
    """Processa uma página por vez. Comparações ocupam uma linha por imagem."""
    if grupos is None:
        grupos = grupos_de_arquivos()
    por_pagina = 3 if colunas else 9
    largura = len(colunas) or 3
    for classe, arquivos in grupos.items():
        for inicio in range(0, len(arquivos), por_pagina):
            pagina = arquivos[inicio:inicio + por_pagina]
            linhas = len(pagina) if colunas else math.ceil(len(pagina) / largura)
            fig, eixos = plt.subplots(linhas, largura, figsize=(3.5 * largura, 3 * linhas),
                                      squeeze=False)
            fig.suptitle(f"{titulo} — {classe} ({inicio + 1}–{inicio + len(pagina)} de {len(arquivos)})")
            for eixo in eixos.flat:
                eixo.axis("off")
            for eixo, nome in zip(eixos[0], colunas):
                eixo.set_title(nome)
            try:
                for i, arquivo in enumerate(pagina):
                    resultado = processar(carregar_rgb(arquivo))
                    imagens = resultado if colunas else (resultado,)
                    destinos = eixos[i] if colunas else (eixos.flat[i],)
                    for eixo, imagem in zip(destinos, imagens, strict=True):
                        eixo.imshow(imagem, cmap="gray", vmin=0, vmax=255)
                fig.tight_layout(rect=(0, 0, 1, 0.95))
                plt.show(block=True)
            finally:
                plt.close(fig)
