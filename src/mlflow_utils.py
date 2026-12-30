"""Utilitários para usar MLflow com SQLite local e sync seguro com Google Drive."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import mlflow


def obter_git_info() -> dict[str, str]:
    """Retorna hash curto do commit atual e status dirty (se disponível)."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return {"git_commit": commit, "git_dirty": "true" if status else "false"}
    except Exception:
        return {"git_commit": "desconhecido", "git_dirty": "desconhecido"}


def achatar_dict(dados: dict[str, Any], prefixo: str = "") -> dict[str, str]:
    """Achata um dicionário aninhado para registro como params no MLflow."""
    resultado: dict[str, str] = {}
    for chave, valor in dados.items():
        nome = f"{prefixo}.{chave}" if prefixo else str(chave)
        if isinstance(valor, dict):
            resultado.update(achatar_dict(valor, prefixo=nome))
        elif isinstance(valor, list):
            resultado[nome] = ",".join(str(v) for v in valor)
        else:
            resultado[nome] = "" if valor is None else str(valor)
    return resultado


def preparar_tracking(
    experimento_nome: str,
    db_local: str | Path,
    db_drive: str | Path | None = None,
    artifacts_dir: str | Path | None = None,
) -> Path:
    """
    Copia o mlflow.db existente do Drive para o disco local (evita locks/corrupção
    do SQLite no Drive FUSE), configura o tracking URI e garante o experimento.
    """
    caminho_local = Path(db_local).expanduser().resolve()
    caminho_local.parent.mkdir(parents=True, exist_ok=True)

    if db_drive:
        caminho_drive = Path(db_drive).expanduser().resolve()
        caminho_drive.parent.mkdir(parents=True, exist_ok=True)
        if caminho_drive.exists():
            shutil.copy2(caminho_drive, caminho_local)
            print(f"[mlflow] banco restaurado do Drive: {caminho_drive} -> {caminho_local}")
        else:
            print(f"[mlflow] nenhum banco anterior no Drive; será criado em: {caminho_local}")

    tracking_uri = f"sqlite:///{caminho_local}"
    mlflow.set_tracking_uri(tracking_uri)

    experimento = mlflow.get_experiment_by_name(experimento_nome)
    if experimento is None:
        artifact_uri = None
        if artifacts_dir:
            pasta_artefatos = Path(artifacts_dir).expanduser().resolve()
            pasta_artefatos.mkdir(parents=True, exist_ok=True)
            artifact_uri = pasta_artefatos.as_uri()
        mlflow.create_experiment(name=experimento_nome, artifact_location=artifact_uri)
        print(f"[mlflow] experimento criado: '{experimento_nome}' (artifacts: {artifact_uri or 'padrao'})")

    mlflow.set_experiment(experimento_nome)
    print(f"[mlflow] tracking URI ativo: {tracking_uri}")
    return caminho_local


def sincronizar_db_para_drive(db_local: str | Path, db_drive: str | Path | None) -> None:
    """Copia o SQLite local de volta para o Drive usando arquivo temporário."""
    if not db_drive:
        return

    caminho_local = Path(db_local).expanduser().resolve()
    if not caminho_local.exists():
        print(f"[mlflow] aviso: banco local não encontrado para sync: {caminho_local}")
        return

    caminho_drive = Path(db_drive).expanduser().resolve()
    caminho_drive.parent.mkdir(parents=True, exist_ok=True)
    caminho_tmp = caminho_drive.with_suffix(caminho_drive.suffix + ".tmp")

    shutil.copy2(caminho_local, caminho_tmp)
    os.replace(caminho_tmp, caminho_drive)
    print(f"[mlflow] banco sincronizado com o Drive: {caminho_drive}")
