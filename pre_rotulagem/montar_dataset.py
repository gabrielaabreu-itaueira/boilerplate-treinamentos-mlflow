"""Monta o dataset final (`images/`, `labels/` e `dataset.yaml`) a partir dos
`.zip` leves de rótulos exportados do CVAT e dos tiles já salvos no Drive.

Hoje implementa `--formato yolo11`.
Para adicionar outro formato no futuro (ex.: coco10, ultralytics), basta criar
uma função importadora e registrá-la em `IMPORTADORES_FORMATO`.

Exemplo no Colab:
    python pre_rotulagem/montar_dataset.py \
        --formato yolo11 \
        --rotulos-dir /content/drive/MyDrive/ml_projetos/MEU_PROJETO/v1/rotulos_cvat \
        --tiles-dir /content/drive/MyDrive/ml_projetos/MEU_PROJETO/v1/tiles/1280x1280 \
        --destino /content/dataset
"""

from __future__ import annotations

import argparse
import shutil
import zipfile
from collections.abc import Callable
from pathlib import Path

import yaml

EXTENSOES_IMAGEM = {".jpg", ".jpeg", ".png"}


def _indexar_imagens(pasta: Path) -> dict[str, Path]:
    indice: dict[str, Path] = {}
    if not pasta.is_dir():
        return indice
    for caminho in pasta.iterdir():
        if caminho.is_file() and caminho.suffix.lower() in EXTENSOES_IMAGEM:
            indice[caminho.stem.lower()] = caminho
    return indice


def importar_yolo11(zip_path: Path, labels_dir: Path) -> tuple[list[str], set[str]]:
    """Extrai rótulos `.txt` (e `obj.names`) de um `.zip` YOLO 1.1.

    Retorna `(nomes_classes, stems_labels)`.
    """
    labels_dir.mkdir(parents=True, exist_ok=True)
    nomes_classes: list[str] = []
    stems: set[str] = set()

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            caminho_interno = info.filename.replace("\\", "/")
            partes = caminho_interno.split("/")
            nome_arquivo = partes[-1]

            if nome_arquivo == "obj.names":
                texto = zf.read(info.filename).decode("utf-8-sig")
                nomes_classes = [ln.strip() for ln in texto.splitlines() if ln.strip()]
                continue

            # Ignora arquivos de índice na raiz (train.txt, valid.txt, test.txt, obj.data)
            if len(partes) < 2 or not nome_arquivo.lower().endswith(".txt"):
                continue

            # Aceita obj_train_data/, obj_valid_data/, obj_test_data/, etc.
            if not (partes[0].startswith("obj_") and partes[0].endswith("_data")):
                continue

            stem = Path(nome_arquivo).stem
            (labels_dir / f"{stem}.txt").write_bytes(zf.read(info.filename))
            stems.add(stem)

    return nomes_classes, stems


# Registro de importadores por formato exportado do CVAT.
# Assinatura: (zip_path, labels_dir) -> (nomes_classes, stems_labels)
IMPORTADORES_FORMATO: dict[str, Callable[[Path, Path], tuple[list[str], set[str]]]] = {
    "yolo11": importar_yolo11,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Monta images/, labels/ e dataset.yaml combinando .zip de rótulos do CVAT com tiles."
    )
    parser.add_argument(
        "--formato",
        default="yolo11",
        choices=sorted(IMPORTADORES_FORMATO.keys()),
        help="Formato dos .zip exportados do CVAT (padrão: yolo11).",
    )
    parser.add_argument("--rotulos-dir", required=True, help="Pasta com <split>.zip exportados do CVAT.")
    parser.add_argument("--tiles-dir", required=True, help="Pasta base contendo <split>/ com as imagens.")
    parser.add_argument("--destino", required=True, help="Pasta de saída (ex.: /content/dataset).")
    parser.add_argument(
        "--copiar-todas",
        action="store_true",
        help="Copia todas as imagens do split mesmo sem .txt no .zip (cria .txt vazio se faltar).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    importador = IMPORTADORES_FORMATO[args.formato]

    rotulos_dir = Path(args.rotulos_dir).expanduser().resolve()
    tiles_dir = Path(args.tiles_dir).expanduser().resolve()
    destino = Path(args.destino).expanduser().resolve()

    if not rotulos_dir.is_dir():
        raise NotADirectoryError(f"Pasta de rótulos não encontrada: {rotulos_dir}")
    if not tiles_dir.is_dir():
        raise NotADirectoryError(f"Pasta de tiles não encontrada: {tiles_dir}")

    zips = sorted(rotulos_dir.glob("*.zip"))
    if not zips:
        raise ValueError(f"Nenhum .zip encontrado em: {rotulos_dir}")

    destino.mkdir(parents=True, exist_ok=True)
    nomes_classes_global: list[str] = []
    splits_yaml: dict[str, str] = {}

    for zip_path in zips:
        split = zip_path.stem
        split_images_dir = destino / split / "images"
        split_labels_dir = destino / split / "labels"
        split_images_dir.mkdir(parents=True, exist_ok=True)
        split_labels_dir.mkdir(parents=True, exist_ok=True)

        nomes_classes, stems_labels = importador(zip_path, split_labels_dir)
        if nomes_classes and not nomes_classes_global:
            nomes_classes_global = nomes_classes

        indice_tiles = _indexar_imagens(tiles_dir / split)
        if not indice_tiles:
            print(f"[montar] aviso: nenhuma imagem encontrada em {tiles_dir / split}")

        copiadas = 0
        sem_imagem: list[str] = []

        if args.copiar_todas:
            for stem_lower, origem in sorted(indice_tiles.items()):
                shutil.copy2(origem, split_images_dir / origem.name)
                copiadas += 1
                txt_path = split_labels_dir / f"{origem.stem}.txt"
                if not txt_path.exists():
                    txt_path.write_text("", encoding="utf-8")
            sem_imagem = [s for s in sorted(stems_labels) if s.lower() not in indice_tiles]
        else:
            for stem in sorted(stems_labels):
                origem = indice_tiles.get(stem.lower())
                if origem is None:
                    sem_imagem.append(stem)
                    continue
                shutil.copy2(origem, split_images_dir / origem.name)
                copiadas += 1

        splits_yaml[split] = f"{split}/images"
        print(
            f"[montar] {split}: {len(stems_labels)} labels | "
            f"{copiadas} imagens copiadas | {len(sem_imagem)} labels sem imagem"
        )
        if sem_imagem:
            print(f"         exemplos sem imagem: {sem_imagem[:5]}")

    dataset_yaml = {
        "path": str(destino),
        **splits_yaml,
        "names": {i: nome for i, nome in enumerate(nomes_classes_global)},
    }
    yaml_path = destino / "dataset.yaml"
    yaml_path.write_text(
        yaml.safe_dump(dataset_yaml, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    print(f"[montar] dataset.yaml salvo em: {yaml_path}")


if __name__ == "__main__":
    main()
