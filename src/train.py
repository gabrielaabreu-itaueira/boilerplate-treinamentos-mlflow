"""CLI genérica de treino com MLflow e sync seguro com Google Drive.

O código específico de cada modelo/tarefa fica em `src/backends/`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

from backends import BACKENDS_TREINO
from mlflow_utils import preparar_tracking, sincronizar_db_para_drive


def carregar_config(caminho_yaml: Path) -> dict[str, Any]:
    with caminho_yaml.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Boilerplate genérico de treino com MLflow")
    parser.add_argument("--config", required=True, help="Caminho para o YAML do experimento.")
    parser.add_argument(
        "--run-name",
        default=None,
        help="Opcional: sobrescreve 'experimento.run_name' do YAML.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    caminho_config = Path(args.config).expanduser().resolve()
    cfg = carregar_config(caminho_config)

    exp_cfg = cfg["experimento"]
    track_cfg = cfg["tracking"]
    modelo_cfg = cfg.get("modelo", {})

    backend = modelo_cfg.get("backend", "libreyolo")
    tarefa = modelo_cfg.get("tarefa")
    chave = f"{backend}:{tarefa}" if tarefa else backend

    func_treino = BACKENDS_TREINO.get(chave) or BACKENDS_TREINO.get(backend)
    if func_treino is None:
        disponiveis = ", ".join(sorted(BACKENDS_TREINO.keys()))
        raise ValueError(f"Backend/tarefa '{chave}' não registrado. Disponíveis: {disponiveis}")

    db_drive = track_cfg.get("db_drive")
    db_local = preparar_tracking(
        experimento_nome=exp_cfg["nome"],
        db_local=track_cfg["db_local"],
        db_drive=db_drive,
        artifacts_dir=track_cfg.get("artifacts_dir"),
    )

    run_name = args.run_name or exp_cfg.get("run_name", "run")
    tracking_uri = f"sqlite:///{db_local}"

    try:
        pasta_run = func_treino(
            cfg=cfg,
            run_name=run_name,
            tracking_uri=tracking_uri,
            experimento_nome=exp_cfg["nome"],
        )
        print(f"[train] run concluída e registrada no MLflow: {run_name} ({pasta_run})")
    finally:
        # Garante persistência do mlflow.db no Drive mesmo em caso de erro/interrupção.
        sincronizar_db_para_drive(db_local, db_drive)


if __name__ == "__main__":
    main()
