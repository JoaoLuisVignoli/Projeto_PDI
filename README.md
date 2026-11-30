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
5. **Classificação.** O script treina uma SVM com kernel RBF para cada CSV. Os recortes de um mesmo campo ficam juntos na divisão dos dados, usando o nome do arquivo sem o último sufixo numérico como identificador. A SVM usa todas as imagens destinadas ao treino e dá maior peso aos erros nas classes menos frequentes. Em cada ajuste, o peso de uma classe é o total de amostras daquele ajuste dividido pelo produto do número de classes pela quantidade de amostras da classe. A validação interna usa três dobras agrupadas e escolhe os parâmetros C e gamma pelo F1 macro. Cada ajuste padroniza os atributos com a média e o desvio calculados em suas amostras de treino. [Treinamento e avaliação](treinar_svm.py)

</details>

<a id="resultados"></a>

## 📊 Resultados

Com semente 42 e fração-alvo de teste de 20%, os dois métodos usam a mesma divisão das **4.339 imagens**. São **3.491 para treino** e **848 para teste**. O F1 macro dá o mesmo peso a cada classe.

| Segmentação nuclear | F1 macro na validação | F1 macro no teste | Acurácia no teste |
|---|---:|---:|---:|
| Otsu | 93,38% | 95,10% | 97,05% |
| **k-means** | **95,00%** | **95,28%** | **97,52%** |

### Recall por tipo de leucócito

| Classe real | Imagens no treino | Imagens no teste | Recall com Otsu | Recall com k-means |
|---|---:|---:|---:|---:|
| Basófilo | 71 | 18 | 100,00% | 94,44% |
| Eosinófilo | 260 | 62 | 91,94% | 91,94% |
| Linfócito | 828 | 206 | 97,57% | 97,57% |
| Monócito | 187 | 47 | 87,23% | 89,36% |
| Neutrófilo | 2.145 | 515 | 98,25% | 99,03% |

A SVM com k-means acertou **827 de 848 imagens**, contra **823 com Otsu**. Com k-means, houve quatro acertos a mais entre os neutrófilos e um a mais entre os monócitos. Otsu acertou os 18 basófilos do teste, enquanto k-means classificou um deles como linfócito. Esses valores medem o acerto da classe final. A avaliação da qualidade das máscaras por Dice ou IoU exige máscaras nucleares de referência. As matrizes de confusão completas usam linhas para as classes reais e colunas para as preditas. [Resultados de Otsu](Resultados_SVM/descritores_otsu/resultado.json) · [Resultados de k-means](Resultados_SVM/descritores_kmeans/resultado.json)

<a id="execucao"></a>

## 🚀 Como executar

### Preparar o ambiente

Na raiz do repositório, crie um ambiente com Python 3.10 ou superior. Os comandos abaixo usam Bash.

```bash
python3 -m venv .venv-local
source .venv-local/bin/activate
python -m pip install numpy opencv-python-headless==4.12.0.88 scikit-image
```

### Reproduzir a classificação com os CSVs incluídos

Este caminho começa pelas duas tabelas em [Descritores/](Descritores/) e dispensa as imagens originais. Para preservar os modelos e relatórios versionados, indique uma pasta de saída própria.

```bash
python treinar_svm.py --saida execucao/Resultados_SVM
```

Cada subpasta de método recebe o modelo treinado (`svm.xml`), os parâmetros de padronização e métricas (`resultado.json`) e a divisão por imagem com as previsões do teste (`divisao_e_previsoes.csv`). Para consultar as previsões do experimento atual, filtre as linhas com `uso=teste` em `divisao_e_previsoes.csv`. O arquivo histórico `previsoes_fora_do_treino.csv` inclui a reserva do experimento anterior com subamostragem. As pastas versionadas também contêm `svm.joblib`. O script atual grava o modelo OpenCV em `svm.xml`.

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
├── gerar_descritores.py    # Extrai os atributos de cada recorte
├── treinar_svm.py           # Treina e avalia os classificadores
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
