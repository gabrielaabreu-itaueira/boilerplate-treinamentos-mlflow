"""Recorta imagens em tiles quadrados usando Pillow (sem depender de GDAL).

Respeita a orientação EXIF da imagem original. Opcionalmente:
- `--so-completos`: descarta recortes menores das bordas direita/inferior.
- `--max-por-imagem N`: sorteia até N tiles por imagem original (com `--seed`).

Exemplo no Colab:
    python pre_rotulagem/recortar_tiles.py \
        --imagens /content/drive/MyDrive/MEU_PROJETO/v2/originais/train \
        --output-dir /content/drive/MyDrive/MEU_PROJETO/v2/tiles/1280x1280/train \
        --tile-size 1280 \
        --overlap 0 \
        --so-completos \
        --max-por-imagem 2
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from PIL import Image, ImageOps

EXTENSOES_IMAGEM = {".jpg", ".jpeg", ".png"}


def recortar_imagem(
    caminho_img: Path,
    output_dir: Path,
    tile_size: int,
    overlap: int,
    qualidade_jpeg: int = 95,
    so_completos: bool = False,
    max_por_imagem: int = 0,
    rng: random.Random | None = None,
) -> int:
    """Recorta uma imagem em tiles e salva em output_dir. Retorna quantos tiles gerou."""
    passo = tile_size - overlap
    if passo <= 0:
        raise ValueError(f"overlap ({overlap}) deve ser menor que tile_size ({tile_size}).")

    with Image.open(caminho_img) as img_aberta:
        img = ImageOps.exif_transpose(img_aberta)
        largura, altura = img.size

        candidatos: list[tuple[int, int, int, int, int, int]] = []
        for linha, y in enumerate(range(0, altura, passo), start=1):
            for coluna, x in enumerate(range(0, largura, passo), start=1):
                x_fim = min(x + tile_size, largura)
                y_fim = min(y + tile_size, altura)
                if so_completos and (x_fim - x != tile_size or y_fim - y != tile_size):
                    continue
                candidatos.append((linha, coluna, x, y, x_fim, y_fim))

        if max_por_imagem > 0 and len(candidatos) > max_por_imagem:
            gerador = rng or random
            candidatos = gerador.sample(candidatos, max_por_imagem)
            candidatos.sort()

        ext = ".jpg" if caminho_img.suffix.lower() in {".jpg", ".jpeg"} else ".png"
        for linha, coluna, x, y, x_fim, y_fim in candidatos:
            tile = img.crop((x, y, x_fim, y_fim))
            nome_saida = f"{caminho_img.stem}_{linha:02d}_{coluna:02d}{ext}"
            caminho_saida = output_dir / nome_saida
            if ext == ".jpg":
                tile.convert("RGB").save(caminho_saida, quality=qualidade_jpeg)
            else:
                tile.save(caminho_saida)

    return len(candidatos)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Recorta imagens em tiles usando Pillow.")
    parser.add_argument("--imagens", required=True, help="Pasta com as imagens originais.")
    parser.add_argument("--output-dir", required=True, help="Pasta de saída para os tiles.")
    parser.add_argument("--tile-size", type=int, default=1280, help="Tamanho quadrado do tile em px (padrão: 1280).")
    parser.add_argument("--overlap", type=int, default=0, help="Sobreposição entre tiles em px (padrão: 0).")
    parser.add_argument("--quality", type=int, default=95, help="Qualidade JPEG dos tiles (padrão: 95).")
    parser.add_argument(
        "--so-completos",
        action="store_true",
        help="Salva apenas tiles com tamanho cheio (tile_size x tile_size).",
    )
    parser.add_argument(
        "--max-por-imagem",
        type=int,
        default=0,
        help="Máximo de tiles sorteados por imagem original (0 = salva todos).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Seed para sorteio reprodutível.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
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

    rng = random.Random(args.seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[retile] {len(imagens)} imagens | tile={args.tile_size}x{args.tile_size} | "
        f"overlap={args.overlap} | so_completos={args.so_completos} | "
        f"max_por_imagem={args.max_por_imagem or 'todos'}"
    )
    print(f"[retile] destino: {output_dir}")

    total_tiles = 0
    erros = 0
    for i, img_path in enumerate(imagens, start=1):
        try:
            n = recortar_imagem(
                img_path,
                output_dir,
                args.tile_size,
                args.overlap,
                args.quality,
                so_completos=args.so_completos,
                max_por_imagem=args.max_por_imagem,
                rng=rng,
            )
            total_tiles += n
            print(f"[{i}/{len(imagens)}] OK: {img_path.name} ({n} tiles)")
        except Exception as e:
            erros += 1
            print(f"[{i}/{len(imagens)}] ERRO: {img_path.name} ({e})")

    print(f"[retile] finalizado: {total_tiles} tiles em {output_dir} ({erros} erros)")


if __name__ == "__main__":
    main()
