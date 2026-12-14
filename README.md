<div align="center">

# 🔬 Projeto PDI

### Segmentação e classificação de leucócitos

Como a escolha entre Otsu e k-means na segmentação do núcleo afeta a classificação de cinco tipos de leucócitos?

![Python 3.10 ou superior](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.12-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![scikit-image](https://img.shields.io/badge/scikit--image-F7931E?style=for-the-badge)

[Sobre](#sobre) · [Funcionamento](#funcionamento) · [Resultados](#resultados) · [Execução](#execucao) · [Estrutura](#estrutura)

</div>

---

<a id="sobre"></a>

## 🎯 Sobre o projeto

Este repositório implementa o **Projeto 3** da disciplina de Processamento Digital de Imagens. A partir de um recorte de microscopia com um leucócito próximo ao centro, o programa delimita a célula, estima quais pixels pertencem ao núcleo e ao citoplasma e mede a forma, a cor e a textura dessas regiões. Uma máquina de vetores de suporte (SVM) usa essas medidas para classificar o leucócito em uma de cinco classes. [Enunciado, páginas 7–9](Docs/projetos_pdi_quatro_propostas.pdf)

| Imagens analisadas | Classes de leucócitos | Atributos por imagem | Estratégias de segmentação nuclear |
| :---: | :---: | :---: | :---: |
| **4.339** | **5** | **89** | **Otsu e k-means** |

<a id="funcionamento"></a>

## ⚙️ Como funciona

```mermaid
flowchart TD
    A["Recorte de microscopia"] --> B["Filtragem e crescimento de região"]
    B --> C["Máscara da célula"]
    C --> D["Núcleo por Otsu"]
    C --> E["Núcleo por k-means"]
    D --> F["Descritores de forma, cor e textura"]
    E --> F
    F --> G["Uma SVM por método"]
    G --> H["Classe estimada do leucócito"]

    classDef entrada fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    classDef metodo fill:#f3e8ff,stroke:#9333ea,color:#581c87
    classDef saida fill:#dcfce7,stroke:#16a34a,color:#14532d
    class A entrada
    class D,E metodo
    class H saida
```

<details>
<summary><strong>Ver como cada etapa é implementada</strong></summary>

1. **Filtragem.** A imagem é carregada em RGB e passa, em sequência, pelos filtros de mediana, bilateral e gaussiano. A mediana reduz ruído pontual, o bilateral suaviza áreas de cor semelhante e o gaussiano atenua variações locais antes da segmentação.
2. **Contorno da célula.** O método de Otsu determina um limiar no canal *a* do espaço Lab. Entre as regiões nucleares candidatas, o programa escolhe uma semente pela área e proximidade ao centro. A região cresce pelos pixels conectados à semente que atendem a um critério de cor baseado na diferença vermelho–verde. O fechamento morfológico, o preenchimento do contorno e um ajuste radial produzem a máscara da célula. [Crescimento de região](region_growing_seg.py) · [Ajuste de contorno](segmentacao_celular.py)
3. **Duas estimativas do núcleo.** As duas variantes usam a mesma máscara celular. Na variante **Otsu**, o núcleo corresponde à parte da célula marcada pela limiarização nuclear. Na variante **k-means**, os pixels da imagem original dentro da célula são agrupados em dois grupos em Lab. O grupo com menor luminosidade média representa o núcleo. Em ambas, o citoplasma corresponde aos pixels restantes da célula.
4. **Extração de 89 atributos por imagem.** Os nove atributos de forma incluem áreas, razão entre áreas do núcleo e do citoplasma, perímetro, excentricidade, circularidade, solidez e estimativa do número de lóbulos nucleares. Para cada região, o programa calcula 22 atributos de cor (estatísticas e histogramas em Lab) e 18 de textura (matrizes de coocorrência, GLCM, e padrões binários locais, LBP). Cada método produz um CSV com uma linha por imagem, classe de origem e estado da extração. [Extração de descritores](gerar_descritores.py)
5. **Classificação.** Uma SVM com kernel RBF é avaliada por validação cruzada aninhada (*nested cross-validation*): 5 dobras externas medem o desempenho e, dentro de cada treino, 3 dobras internas escolhem C e gamma pelo F1 macro, entre 12 combinações. Recortes do mesmo campo ficam na mesma dobra. São comparadas três formas de lidar com o desbalanceamento: pesos por classe, sem pesos e subamostragem (cada classe reduzida ao tamanho da menor, somente no treino). [Validação cruzada](validar_cruzado.py) · [Funções compartilhadas e modelo com divisão única](treinar_svm.py)

</details>

<a id="resultados"></a>

## 📊 Resultados

Validação cruzada aninhada sobre as **4.339 imagens**, com semente 42. Cada imagem é testada uma vez. Os valores são média ± desvio padrão das 5 dobras externas, em %.

| Segmentação | Estratégia | F1 macro | Acurácia | Erros |
|---|---|---:|---:|---:|
| Otsu | Com pesos | 94,33 ± 0,60 | 96,72 ± 0,34 | 142 |
| Otsu | Sem pesos | 95,06 ± 0,64 | 97,19 ± 0,32 | 122 |
| Otsu | Subamostragem | 85,80 ± 1,99 | 89,44 ± 2,29 | 458 |
| k-means | Com pesos | 95,26 ± 1,15 | 97,39 ± 0,55 | 113 |
| **k-means** | **Sem pesos** | **95,60 ± 0,70** | **97,54 ± 0,27** | **107** |
| k-means | Subamostragem | 88,95 ± 2,35 | 92,48 ± 1,10 | 326 |

### Recall médio por classe com k-means (%)

| Classe | Imagens | Com pesos | Sem pesos | Subamostragem |
|---|---:|---:|---:|---:|
| Basófilo | 89 | 95,50 | 100,00 | 100,00 |
| Eosinófilo | 322 | 95,39 | 94,16 | 96,01 |
| Linfócito | 1.034 | 97,35 | 96,99 | 91,17 |
| Monócito | 234 | 91,82 | 88,15 | 93,31 |
| Neutrófilo | 2.660 | 98,20 | 98,91 | 92,26 |

A subamostragem teve F1 macro menor que as outras estratégias nas 5 dobras, nos dois métodos. Sem pesos, o F1 macro médio ficou um pouco acima de com pesos, mas o recall de monócitos caiu. A diferença entre Otsu e k-means sem pesos não se repete em todas as dobras. A qualidade das máscaras não foi avaliada, pois Dice e IoU exigem máscaras de referência.

<a id="execucao"></a>

## 🚀 Como executar

### Preparar o ambiente

Na raiz do repositório, crie um ambiente com Python 3.10 ou superior. Os comandos abaixo usam Bash.

```bash
python3 -m venv .venv-local
source .venv-local/bin/activate
python -m pip install numpy opencv-python-headless==4.12.0.88 scikit-image
```

### Reproduzir os resultados com os CSVs incluídos

Este caminho usa as duas tabelas em [Descritores/](Descritores/) e dispensa as imagens originais.

```bash
python validar_cruzado.py
```

A pasta `Resultados_CV_3/` recebe `resumo.json` (médias, desvios e matrizes de confusão) e `por_dobra.csv` (métricas, C e gamma de cada dobra).

O script não salva modelos. Para gerar um `svm.xml` com pesos e divisão única 80/20:

```bash
python treinar_svm.py --saida execucao/Resultados_SVM
```

Com Python 3.14, instale `"opencv-python-headless>=4.13,<5"` no lugar da versão 4.12.

### Executar desde as imagens

As pastas `InputImages/` e `OutputImages/` são ignoradas pelo Git. Em um clone novo, forneça recortes de leucócitos organizados por classe, com as imagens diretamente dentro de cada pasta. O enunciado sugere a base [Raabin-WBC](https://raabindata.com/free-data/).

```text
InputImages/
├── Basophil/
├── Eosinophil/
├── Lymphocyte/
├── Monocyte/
└── Neutrophil/
```

O nome da pasta é o rótulo. Preserve os nomes originais dos recortes para que o agrupamento por campo funcione. Para reproduzir os números publicados desde as imagens, use as amostras identificadas nos CSVs.

```bash
python region_growing_seg.py
python gerar_descritores.py --metodo ambos --saida execucao/Descritores
python treinar_svm.py --tabelas execucao/Descritores/descritores_otsu.csv execucao/Descritores/descritores_kmeans.csv --saida execucao/Resultados_SVM
```

A primeira etapa grava PNGs em `OutputImages/Crescimento_de_Regiao/<classe>/`. Abra `Contorno/` para conferir o limite sobre a imagem e `Segmentada/` para ver a célula isolada. A extração lê as imagens originais e as máscaras de `Mascara_celula/` e `Mascara_citoplasma/`. Confira a contagem de avisos impressa e a coluna `status` dos CSVs. O treino exige linhas com estado `ok` e atributos numéricos finitos.

Para experimentar com coloração e contraste, consulte `python gerar_descritores.py --help`. As opções `--ganho-azul` e `--contraste` atuam durante a extração, com a máscara celular já calculada. A opção `--referencias-nucleares` aceita máscaras binárias em `<pasta>/<classe>/<nome>.png` para calcular Dice e IoU.

<a id="estrutura"></a>

## 🗂️ Estrutura do repositório

```text
Projeto_PDI/
├── Docs/                    # Enunciado do Projeto 3
├── InputImages/             # Recortes por classe, fornecidos localmente
├── OutputImages/            # Máscaras, contornos e imagens processadas
├── Descritores/             # Tabelas de atributos de Otsu e k-means
├── Resultados_SVM/          # Modelos, previsões e métricas por método
├── region_growing_seg.py    # Gera as máscaras celulares
├── gerar_descritores.py     # Extrai os atributos de cada recorte
├── treinar_svm.py           # Funções da SVM e modelo com divisão única
├── validar_cruzado.py       # Nested CV das três estratégias
├── Resultados_CV_3/         # Métricas da validação cruzada
└── PDI.ipynb                # Experimentos visuais no Colab
```

### Explorar as etapas visuais

Os scripts abaixo podem ser executados individualmente com `python nome_do_script.py`. Cada um lê as imagens originais, aplica internamente os filtros necessários e salva os PNGs em `OutputImages/`, por etapa e classe.

| Scripts | O que observar |
|---|---|
| `median_filter.py`, `bilateral_filter.py`, `gaussian_filter.py` | Efeito acumulado dos três filtros sobre ruído e detalhes celulares. |
| `sobel_canny.py`, `color_space.py` | Bordas por Sobel e Canny e representações RGB, HSV e Lab. |
| `threshold_seg.py` | Máscara e célula segmentada a partir do contraste de cor com o fundo. |
| `glcm_seg.py`, `glcm_media_seg.py` | Segmentações auxiliadas por mapas locais de textura, usando homogeneidade em cinza ou média no canal *a*. |

`load_images.py`, `salvar_imagens.py` e `segmentacao_celular.py` são módulos usados pelos scripts. `visualizacao.py` oferece exibição paginada com Matplotlib (`python -m pip install matplotlib`). Para acompanhar os experimentos interativamente, abra o [notebook PDI](PDI.ipynb) no Google Colab, execute as células em ordem e envie os recortes quando a célula de upload solicitar.
