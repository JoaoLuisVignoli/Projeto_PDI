from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2

from load_images import carregar_rgb, grupos_de_arquivos


PASTA_SAIDA = Path(__file__).resolve().parent / "OutputImages"


def salvar_png(destino, imagem):
    # Ao abrir em RGB, o PNG reproduz os três canais na ordem do resultado
    # (inclusive H/S/V ou L/a/b). Máscaras continuam com um único canal.
    if imagem.ndim == 3:
        imagem = cv2.cvtColor(imagem, cv2.COLOR_RGB2BGR)
    ok, dados = cv2.imencode(".png", imagem)
    if not ok:
        raise OSError(f"Falha ao codificar {destino}")

    # Só substitui a saída anterior depois que o PNG terminou de ser escrito.
    temporario = NamedTemporaryFile(dir=destino.parent, delete=False)
    caminho = Path(temporario.name)
    try:
        with temporario:
            temporario.write(dados)
        caminho.replace(destino)
    finally:
        caminho.unlink(missing_ok=True)


def salvar_etapa(etapa, processar, variantes=(), grupos=None):
    """Salva cada imagem em etapa/classe, com subpastas para saídas múltiplas."""
    if grupos is None:
        grupos = grupos_de_arquivos()
    for classe, arquivos in grupos.items():
        pasta = PASTA_SAIDA / etapa / classe
        destinos = [pasta / nome for nome in variantes] or [pasta]
        for destino in destinos:
            destino.mkdir(parents=True, exist_ok=True)

        # Se dois arquivos têm o mesmo nome-base, preserva também as extensões.
        bases = {arquivo.stem.casefold() for arquivo in arquivos}
        manter_extensoes = len(bases) < len(arquivos)
        for arquivo in arquivos:
            nome = (arquivo.name if manter_extensoes else arquivo.stem) + ".png"
            resultado = processar(carregar_rgb(arquivo))
            imagens = resultado if variantes else (resultado,)
            for destino, imagem in zip(destinos, imagens, strict=True):
                salvar_png(destino / nome, imagem)
        print(f"{etapa} / {classe} — {len(arquivos)} imagens processadas")
