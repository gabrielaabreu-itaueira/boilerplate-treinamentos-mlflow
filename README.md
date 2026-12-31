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
│   ├── copiar_selecionadas.py  # copia imagens do CSV para <destino>/<split>/ (Colab ou Windows)
│   ├── recortar_tiles.py       # recorte de imagens originais em tiles (Pillow)
│   ├── pre_rotular_cvat.py     # pré-rotulagem no Colab → .zip YOLO 1.1 no Drive (CVAT local)
│   └── montar_dataset.py       # combina .zip de rótulos do CVAT + tiles → images/, labels/, dataset.yaml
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
├── mlflow/
│   ├── mlflow.db                   # banco SQLite do projeto (sync com /content/mlflow_local/)
│   └── artifacts/
└── <DATASET_VERSION>/
    ├── originais/<SPLIT>/          # imagens originais (opcional, antes do recorte)
    ├── tiles/<TILE_SIZE>x<TILE_SIZE>/<SPLIT>/  # recortes (gdal_retile.py)
    ├── pre_rotulos/                # .zip YOLO 1.1 para baixar e importar no CVAT local
    ├── dataset/                    # train/, val/, test/ revisados (ou dataset.zip)
    └── eval_outputs/<RUN_NAME>/
```

## Fluxo de uso

### 1. Preparar a seleção de imagens (local)
A pasta `dataset/` está no `.gitignore` para não versionar dados nem consultas específicas no repositório:
1. Execute sua consulta de seleção (ex.: no seu banco/DW), exporte o resultado como CSV e coloque em `dataset/`.
2. Se quiser automatizar a cópia das imagens para uma pasta local organizada por `split`, use um script auxiliar dentro de `dataset/`.

### 2. Abrir o ambiente no Google Colab (GPU)
1. Faça um **fork** deste repositório para a sua conta do GitHub (assim você pode personalizar e adicionar seus próprios backends).
2. No Google Colab, vá em **Arquivo → Abrir notebook → aba GitHub**, selecione o seu fork e abra `notebooks/colab_runner.ipynb` (runtime com **GPU**). *(Se o seu fork for privado, marque **Incluir repositórios privados** e configure um `GITHUB_TOKEN` com permissão de leitura nos **Secrets** do Colab para o `git clone`.)*
3. *(Opcional)* Clique em **Arquivo → Salvar uma cópia no Drive** para manter um atalho fixo do notebook.

Depois, siga as células do próprio `colab_runner.ipynb`:
1. **Montar o Google Drive** (`drive.mount('/content/drive')`).
2. **Configurar a sessão** (`PROJETO`, `DATASET_VERSION`, `RUN_NAME` e `DRIVE_BASE`): cria automaticamente a árvore do projeto no Drive e define as variáveis `PROJECT_DIR`, `DATASET_DRIVE_DIR`, `PRE_ROTULOS_DIR`, `DB_DRIVE`, `ARTIFACTS_DIR`, `EVAL_DIR` e `DB_LOCAL`. *(Ao voltar em outra sessão, rode novamente essa célula com o mesmo projeto/versão.)*
3. **Clonar o repositório e instalar dependências:** informe a `REPO_URL` do seu fork; a célula faz `git clone` (ou `git pull` dentro da mesma sessão) e roda `pip install -q -r requirements.txt`. *(A cada nova sessão do Colab, `/content` é zerado e o `git clone` roda de novo.)*

### 3. Pré-rotular imagens para o CVAT local (Etapas 1 a 4, opcionais)
No `colab_runner.ipynb`:
- **Etapa 1:** copia apenas as imagens selecionadas no CSV (`copiar_selecionadas.py`) de `ORIGEM_BRUTAS_DIR` para `ORIGINAIS_DRIVE_DIR/<split>/`.
- **Etapa 2:** recorta em tiles (`recortar_tiles.py`) com `--so-completos` e `--max-por-imagem` para `TILES_DRIVE_DIR/<split>/`.
- **Etapa 3:** compacta cada split em `<split>.zip` com as imagens direto na raiz do `.zip`.
- **Etapa 4:** roda `pre_rotular_cvat.py` e gera um `.zip` no formato **`YOLO 1.1`** direto em `PRE_ROTULOS_DIR` no Drive.

Depois, no **CVAT local**:
1. Baixe o `.zip` do Drive.
2. Na tarefa criada com as mesmas imagens, use **Actions → Upload annotations → YOLO 1.1**.
3. Revise os rótulos, exporte o dataset final e suba para `DATASET_DRIVE_DIR` antes do treino.

*(Para adicionar outros tipos de tarefa no futuro, como segmentação ou OBB, basta registrar um novo formatador em `EXPORTADORES_TAREFA` dentro de `pre_rotulagem/pre_rotular_cvat.py`.)*

### 4. Preparar dataset local e treinar com MLflow (Etapa 5)
No `colab_runner.ipynb`:
1. *(Opcional)* Descomente a célula que descompacta `DATASET_DRIVE_DIR/dataset.zip` em `/content/dataset` (disco local rápido do Colab).
2. Preencha os hiperparâmetros reais na célula que gera `/content/config_run.yaml` (baseado em `configs/exemplo_yolo.yaml`; assim suas configurações ficam apenas no Colab e não sobem para o GitHub).
3. Rode a célula de treino (`!python src/train.py --config "{CONFIG_PATH}"`).

Cada execução roda **1 treino** usando o `MLflowLogger` nativo do LibreYOLO (que registra automaticamente parâmetros resolvidos, curvas época a época, `results.csv`, `train_config.yaml`, `summary.json` e `weights/best.pt`).

### 5. Avaliar o modelo (opcional)
Descomente a célula de avaliação no `colab_runner.ipynb` (ajuste `SPLIT_EVAL` e `MODELO_EVAL`). Ela chama `src/eval.py` com tiling uma única vez, calcula **Precisão, Revocação, F1** e **erro de contagem por imagem** (`MAE`, `RMSE`, `viés = prevista - real`) em vários limiares de `conf` — **`GERAL`** e por grupo — e salva `eval_resumo.csv` e `eval_por_imagem.csv` em `EVAL_DIR`.

As flags `--experimento`, `--db-local`, `--db-drive` e `--artifacts-dir` já vão preenchidas pelas variáveis da sessão para registrar a avaliação no `mlflow.db` do projeto.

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
