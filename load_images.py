from pathlib import Path

import cv2


input_path = Path(__file__).resolve().parent / "InputImages"


def grupos_de_arquivos(pasta=input_path):
    """Cada subpasta representa um tipo de leucócito."""
    grupos = {}
    for classe in sorted(pasta.iterdir()):
        if classe.is_dir():
            grupos[classe.name] = [
                arquivo for arquivo in sorted(classe.iterdir())
                if arquivo.is_file() and cv2.haveImageReader(str(arquivo))
            ]
    return grupos


def carregar_rgb(arquivo):
    imagem = cv2.imread(str(arquivo), cv2.IMREAD_COLOR)
    if imagem is None:
        raise ValueError(f"Falha ao ler a imagem {arquivo}")
    return cv2.cvtColor(imagem, cv2.COLOR_BGR2RGB)


def __getattr__(nome):
    # Mantém o acesso ao vetor de vetores usado nos primeiros scripts.
    if nome == "loadedImages":
        grupos = grupos_de_arquivos()
        imagens = [[carregar_rgb(arquivo) for arquivo in grupo] for grupo in grupos.values()]
        globals()[nome] = imagens
        return imagens
    if nome == "num_subpastas":
        return sum(item.is_dir() for item in input_path.iterdir())
    raise AttributeError(nome)
