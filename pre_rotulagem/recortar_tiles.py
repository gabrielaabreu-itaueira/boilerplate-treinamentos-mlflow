"""Recorta imagens em tiles quadrados usando gdal_retile.py (sem modificar originais).

Exemplo no Colab:
    python pre_rotulagem/recortar_tiles.py \
        --imagens /content/drive/MyDrive/ml_projetos/MEU_PROJETO/v1/originais/train \
        --output-dir /content/drive/MyDrive/ml_projetos/MEU_PROJETO/v1/tiles/1280x1280/train \
        --tile-size 1280 \
        --overlap 0
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

EXTENSOES_IMAGEM = {".jpg", ".jpeg", ".png"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Recorta imagens em tiles com gdal_retile.py.")
    parser.add_argument("--imagens", required=True, help="Pasta com as imagens originais.")
    parser.add_argument("--output-dir", required=True, help="Pasta de saída para os tiles.")
    parser.add_argument("--tile-size", type=int, default=1280, help="Tamanho quadrado do tile em px (padrão: 1280).")
    parser.add_argument("--overlap", type=int, default=0, help="Sobreposição entre tiles em px (padrão: 0).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if shutil.which("gdal_retile.py") is None:
        raise RuntimeError(
            "gdal_retile.py não encontrado. No Colab, rode antes: "
            "!apt-get -qq update && apt-get -qq install -y gdal-bin"
        )

    pasta_imagens = Path(args.imagens).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()

    if not pasta_imagens.is_dir():
        raise NotADirectoryError(f"Pasta de imagens não encontrada: {pasta_imagens}")

    imagens = sorted(
        p for p in pasta_imagens.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSOES_IMAGEM
    )
    if not imagens:
        raise ValueError(f"Nenhuma imagem encontrada em: {pasta_imagens}")

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[retile] {len(imagens)} imagens | tile={args.tile_size}x{args.tile_size} | overlap={args.overlap}")
    print(f"[retile] destino: {output_dir}")

    erros = 0
    for i, img_path in enumerate(imagens, start=1):
        cmd = [
            "gdal_retile.py",
            "-ps", str(args.tile_size), str(args.tile_size),
            "-overlap", str(args.overlap),
            "-targetDir", str(output_dir),
            str(img_path),
        ]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
            print(f"[{i}/{len(imagens)}] OK: {img_path.name}")
        except subprocess.CalledProcessError:
            erros += 1
            print(f"[{i}/{len(imagens)}] ERRO: {img_path.name}")

    total_tiles = sum(1 for p in output_dir.iterdir() if p.is_file())
    print(f"[retile] finalizado: {total_tiles} tiles em {output_dir} ({erros} erros)")


if __name__ == "__main__":
    main()
