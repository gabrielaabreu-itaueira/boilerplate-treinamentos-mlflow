"""CLI genérica de avaliação pós-treino (com registro opcional no MLflow).

O código específico de cada modelo/tarefa — incluindo flags próprias de CLI e
métricas devolvidas ao MLflow — fica isolado em `src/backends/`.

Exemplo (LibreYOLO + detecção, no Colab):
    python src/eval.py \
        --backend libreyolo \
        --tarefa deteccao \
        --modelo /content/drive/MyDrive/modelos/best.pt \
        --imagens /content/dataset/images/val \
        --labels /content/dataset/labels/val \
        --confs 0.3 0.4 0.5 0.6 0.7 \
        --output-dir /content/drive/MyDrive/eval_outputs/v2_base
"""

from __future__ import annotations

import argparse
from pathlib import Path

from backends import AVALIADORES
from mlflow_utils import preparar_tracking, sincronizar_db_para_drive


def criar_parser_base() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CLI genérica de avaliação pós-treino.")
    parser.add_argument("--backend", required=True, help="Backend do modelo (ex.: libreyolo).")
    parser.add_argument("--tarefa", required=True, help="Tarefa avaliada (ex.: deteccao).")
    parser.add_argument("--modelo", required=True, help="Caminho para o arquivo do modelo.")
    parser.add_argument("--imagens", required=True, help="Pasta com os dados/imagens de avaliação.")
    parser.add_argument("--labels", required=True, help="Pasta com os rótulos de referência.")
    parser.add_argument("--output-dir", default="eval_outputs", help="Pasta para salvar os CSVs.")

    # Logging opcional no MLflow
    parser.add_argument("--experimento", default=None, help="Opcional: nome do experimento no MLflow.")
    parser.add_argument("--run-name", default=None, help="Opcional: nome do run de avaliação no MLflow.")
    parser.add_argument("--db-local", default=None, help="Opcional: caminho local do mlflow.db.")
    parser.add_argument("--db-drive", default=None, help="Opcional: caminho do mlflow.db no Drive.")
    parser.add_argument("--artifacts-dir", default=None, help="Opcional: pasta de artefatos do MLflow.")
    return parser


def registrar_eval_mlflow(
    args: argparse.Namespace,
    caminho_resumo: Path,
    caminho_por_imagem: Path,
    params: dict,
    metricas: dict[str, float],
) -> None:
    import mlflow

    db_local = preparar_tracking(
        experimento_nome=args.experimento,
        db_local=args.db_local,
        db_drive=args.db_drive,
        artifacts_dir=args.artifacts_dir,
    )
    run_name = args.run_name or f"eval_{Path(args.modelo).stem}"
    try:
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params(params)
            if metricas:
                mlflow.log_metrics(metricas)
            mlflow.log_artifact(str(caminho_resumo), artifact_path="eval")
            mlflow.log_artifact(str(caminho_por_imagem), artifact_path="eval")
    finally:
        sincronizar_db_para_drive(db_local, args.db_drive)


def main() -> None:
    # Primeiro passo: identificar backend/tarefa para anexar flags específicas.
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--backend", required=True)
    pre_parser.add_argument("--tarefa", required=True)
    pre_args, _ = pre_parser.parse_known_args()

    chave = f"{pre_args.backend}:{pre_args.tarefa}"
    entrada = AVALIADORES.get(chave)
    if entrada is None:
        disponiveis = ", ".join(sorted(AVALIADORES.keys()))
        raise ValueError(f"Avaliador '{chave}' não registrado. Disponíveis: {disponiveis}")

    func_eval, adicionar_args = entrada
    parser = criar_parser_base()
    if adicionar_args is not None:
        adicionar_args(parser)

    args = parser.parse_args()
    df_resumo, df_por_imagem, params_mlflow, metricas_mlflow = func_eval(args)

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    caminho_resumo = output_dir / "eval_resumo.csv"
    caminho_por_imagem = output_dir / "eval_por_imagem.csv"

    df_resumo.to_csv(caminho_resumo, index=False)
    df_por_imagem.to_csv(caminho_por_imagem, index=False)

    print("\nResumo geral e por grupo:")
    print(df_resumo.to_string(index=False))
    print(f"\n[eval] CSVs salvos em: {output_dir}")

    if args.experimento and args.db_local:
        registrar_eval_mlflow(args, caminho_resumo, caminho_por_imagem, params_mlflow, metricas_mlflow)


if __name__ == "__main__":
    main()
