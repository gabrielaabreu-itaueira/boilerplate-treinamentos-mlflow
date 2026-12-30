# Boilerplate de Treino com MLflow (Local → GitHub → Colab → Drive)

Protótipo reutilizável para versionar código de treinamento localmente, executar em GPU no Google Colab e registrar parâmetros, métricas e artefatos no **MLflow** sem corromper o banco SQLite no Google Drive.

## Por que SQLite local + sync com o Drive?
O MLflow recomenda backend de banco de dados (`sqlite:///mlflow.db`) em vez do file store antigo (`mlruns/`). Gravar SQLite **diretamente** dentro do Drive montado (`/content/drive/...`) pode travar ou corromper o arquivo por causa do sistema de arquivos do Drive.

Aqui, o `src/mlflow_utils.py`:
1. Copia `mlflow.db` do Drive para `/content/mlflow_local/mlflow.db` no início da execução;
2. Executa o tracking no disco local rápido do Colab;
3. Copia `mlflow.db` de volta para o Drive via arquivo temporário (`*.tmp` + `os.replace`) dentro de um `finally:`, mesmo se o treino falhar.

## Estrutura
```text
boilerplate_treino_mlflow/
├── configs/
│   └── exemplo_yolo.yaml       # hiperparâmetros, dataset, seed e caminhos de tracking
├── dataset/                    # (no .gitignore) SQL de seleção no BQ, CSV e script de cópia
│   ├── selecao_imagens_v2.sql
│   └── copiar_selecionadas.py
├── pre_rotulagem/
│   └── pre_rotular_cvat.py     # pré-rotulagem no Colab → .zip YOLO 1.1 no Drive (CVAT local)
├── src/
│   ├── mlflow_utils.py         # genérico: sync seguro SQLite local ↔ Drive
│   ├── train.py                # CLI genérica de treino (despacha via src/backends/)
│   ├── eval.py                 # CLI genérica de avaliação (despacha via src/backends/)
│   └── backends/
│       ├── __init__.py         # registro BACKENDS_TREINO e AVALIADORES
│       └── libreyolo_deteccao.py  # treino (MLflowLogger) e eval (tiling + P/R/F1 + contagem)
├── notebooks/
│   └── colab_runner.ipynb      # notebook completo: Drive, repo, pré-rotulagem, treino e eval
├── requirements.txt
└── README.md
```

## Estrutura no Google Drive (por projeto e versão do dataset)
O notebook cria e reutiliza automaticamente essa árvore a partir de `PROJETO`, `DATASET_VERSION` e `RUN_NAME`:
```text
MyDrive/ml_projetos/<PROJETO>/
├── datasets/<DATASET_VERSION>/     # train/, val/, test/ (ou dataset.zip)
├── pre_rotulos/<DATASET_VERSION>/  # .zip YOLO 1.1 para baixar e importar no CVAT local
├── mlflow/
│   ├── mlflow.db                   # banco SQLite do projeto (sincronizado com /content/mlflow_local/)
│   └── artifacts/
└── eval_outputs/<DATASET_VERSION>/<RUN_NAME>/
```

## Fluxo de uso

### 1. Preparar a seleção de imagens (local)
A pasta `dataset/` está no `.gitignore` para não versionar dados nem consultas específicas no repositório:
1. Execute sua consulta de seleção (ex.: no seu banco/DW), exporte o resultado como CSV e coloque em `dataset/`.
2. Se quiser automatizar a cópia das imagens para uma pasta local organizada por `split`, use um script auxiliar dentro de `dataset/`.

### 2. Abrir o ambiente no Google Colab (GPU)
Abra `notebooks/colab_runner.ipynb` no Colab (runtime com **GPU**) e siga as células:
1. **Montar o Google Drive** (onde ficam `mlflow.db`, `artifacts/`, os `.pt` e os `.zip` do dataset):
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```
2. **Clonar o repositório e instalar dependências:**
   ```bash
   !git clone https://github.com/SEU_USUARIO/boilerplate_treino_mlflow.git /content/boilerplate_treino_mlflow
   %cd /content/boilerplate_treino_mlflow
   !pip install -q -r requirements.txt
   ```
   *(A cada nova sessão do Colab, `/content` é zerado e o `git clone` precisa rodar de novo. Na mesma sessão ativa, se atualizar o código no GitHub, basta `!git pull`.)*
3. **Descompactar o dataset no disco local rápido do Colab:**
   ```bash
   !mkdir -p /content/dataset
   !unzip -q /content/drive/MyDrive/datasets/dataset_v2.zip -d /content/dataset
   ```

### 3. Pré-rotular imagens para o CVAT local (Colab)
Use um modelo `.pt` anterior para gerar um `.zip` no formato **`YOLO 1.1`** direto no Google Drive:
```bash
!python pre_rotulagem/pre_rotular_cvat.py \
    --tarefa deteccao \
    --modelo /content/drive/MyDrive/caminho/model.pt \
    --imagens /content/dataset/train/images \
    --output-zip /content/drive/MyDrive/pre_rotulos/pre_rotulos_train.zip \
    --classes SUA_CLASSE \
    --conf 0.5
```
Depois, no **CVAT local**:
1. Baixe o `.zip` do Drive.
2. Na tarefa criada com as mesmas imagens, use **Actions → Upload annotations → YOLO 1.1**.
3. Revise os rótulos, exporte o dataset final e suba o `.zip` de volta para o Drive antes do treino.

*(Para adicionar outros tipos de tarefa no futuro, como segmentação ou OBB, basta registrar um novo formatador em `EXPORTADORES_TAREFA` dentro de `pre_rotulagem/pre_rotular_cvat.py`.)*

### 4. Treinar com MLflow (Colab)
Ajuste `configs/exemplo_yolo.yaml` (ou crie um novo YAML em `configs/`) e execute:
```bash
!python src/train.py --config configs/exemplo_yolo.yaml
```
Para sobrescrever o nome da run na hora:
```bash
!python src/train.py --config configs/exemplo_yolo.yaml --run-name teste_rapido
```
Cada execução roda **1 treino** usando o `MLflowLogger` nativo do LibreYOLO (que registra automaticamente parâmetros resolvidos, curvas época a época, `results.csv`, `train_config.yaml`, `summary.json` e `weights/best.pt`).

### 5. Avaliar o modelo (Colab)
Roda inferência com tiling uma única vez e calcula **Precisão, Revocação, F1** e **erro de contagem por imagem** (`MAE`, `RMSE`, `viés = prevista - real`) em vários limiares de `conf`, tanto **`GERAL`** quanto por projeto (`eval_resumo.csv` e `eval_por_imagem.csv`):
```bash
!python src/eval.py \
    --backend libreyolo \
    --tarefa deteccao \
    --modelo /content/drive/MyDrive/caminho/best.pt \
    --imagens /content/dataset/images/val \
    --labels /content/dataset/labels/val \
    --confs 0.3 0.4 0.5 0.6 0.7 \
    --output-dir /content/drive/MyDrive/eval_outputs/v2_base
```
Para registrar também os resultados e CSVs no MLflow (opcional), adicione `--experimento`, `--db-local` e `--db-drive` (e opcionalmente `--run-name` e `--artifacts-dir`).

### 6. Visualizar e comparar runs localmente
Baixe o `mlflow.db` (e, se quiser abrir os gráficos/pesos, a pasta `artifacts/`) do Google Drive para uma pasta local e execute:
```bash
mlflow ui --backend-store-uri sqlite:///caminho/para/mlflow.db
```
Depois acesse `http://localhost:5000` no navegador.

## Próximas evoluções sugeridas
- Adicionar novos formatadores de tarefa em `pre_rotulagem/pre_rotular_cvat.py` (`EXPORTADORES_TAREFA`, ex.: segmentação, OBB).
- Adicionar novos modelos/tarefas criando um arquivo em `src/backends/` e registrando em `src/backends/__init__.py`.
- Opcional: salvar `artifacts_dir` em um bucket GCS em vez do Google Drive.
