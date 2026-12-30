"""Pré-rotulagem com modelo LibreYOLO salvando um .zip pronto para baixar do
Google Drive e importar no CVAT local.

Hoje implementa `--tarefa deteccao` (bboxes em formato YOLO 1.1).
Para adicionar outra tarefa no futuro (ex.: segmentacao, obb), basta criar uma
função formatadora e registrá-la em `EXPORTADORES_TAREFA`.

Exemplo no Colab (GPU):
    python pre_rotulagem/pre_rotular_cvat.py \
        --tarefa deteccao \
        --modelo /content/drive/MyDrive/modelos/best_v1.pt \
        --imagens /content/dataset/train/images \
        --output-zip /content/drive/MyDrive/pre_rotulos/pre_rotulos_train.zip \
        --prefixo-cvat train \
        --classes SUA_CLASSE \
        --conf 0.5
"""

from __future__ import annotations

import argparse
import os
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

EXTENSOES_IMAGEM = {".jpg", ".jpeg", ".png"}


def listar_imagens(pasta: Path) -> list[Path]:
    return sorted(
        p for p in pasta.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSOES_IMAGEM
    )


def obter_dimensoes_imagem(caminho: Path) -> tuple[int, int]:
    """Retorna (largura, altura) considerando a orientação EXIF."""
    with Image.open(caminho) as img:
        img = ImageOps.exif_transpose(img)
        return img.size


def converter_xyxy_para_yolo(
    x1: float, y1: float, x2: float, y2: float, largura: int, altura: int
) -> tuple[float, float, float, float] | None:
    x1 = max(0.0, min(float(x1), float(largura)))
    y1 = max(0.0, min(float(y1), float(altura)))
    x2 = max(0.0, min(float(x2), float(largura)))
    y2 = max(0.0, min(float(y2), float(altura)))

    w = x2 - x1
    h = y2 - y1
    if w <= 0 or h <= 0:
        return None

    xc = (x1 + x2) / 2.0 / largura
    yc = (y1 + y2) / 2.0 / altura
    return xc, yc, w / largura, h / altura


def formatar_deteccao_yolo(
    resultado: Any,
    mapa_classes: dict[int, int],
    largura: int,
    altura: int,
) -> list[str]:
    """Formata predições de detecção (bboxes) no formato YOLO 1.1."""
    if resultado.boxes is None or len(resultado.boxes) == 0:
        return []

    boxes_xyxy = resultado.boxes.xyxy.cpu().numpy()
    classes_ids = resultado.boxes.cls.cpu().numpy()

    linhas: list[str] = []
    for (x1, y1, x2, y2), cls_id_raw in zip(boxes_xyxy, classes_ids):
        cls_id = int(cls_id_raw)
        if cls_id not in mapa_classes:
            continue
        yolo_box = converter_xyxy_para_yolo(x1, y1, x2, y2, largura, altura)
        if yolo_box is None:
            continue
        xc, yc, w, h = yolo_box
        linhas.append(f"{mapa_classes[cls_id]} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

    return linhas


# Registro de formatadores por tarefa.
# Para estender (ex.: "segmentacao", "obb"), adicione uma nova função com a mesma
# assinatura (resultado, mapa_classes, largura, altura) -> list[str].
EXPORTADORES_TAREFA: dict[str, Callable[[Any, dict[int, int], int, int], list[str]]] = {
    "deteccao": formatar_deteccao_yolo,
}


def resolver_mapa_classes(
    nomes_classes_modelo: dict[int, str],
    filtro: list[str] | None,
) -> tuple[list[str], dict[int, int]]:
    """
    Retorna:
      - lista ordenada de nomes finais (vai para obj.names)
      - mapa cls_id_modelo -> cls_id_exportado (0, 1, ...)
    """
    if not filtro:
        ids_ordenados = sorted(nomes_classes_modelo.keys())
        nomes_finais = [nomes_classes_modelo[i] for i in ids_ordenados]
        mapa = {cls_id: idx for idx, cls_id in enumerate(ids_ordenados)}
        return nomes_finais, mapa

    nomes_finais: list[str] = []
    mapa: dict[int, int] = {}
    for item in filtro:
        item_str = item.strip()
        if item_str.isdigit():
            cls_id = int(item_str)
            if cls_id not in nomes_classes_modelo:
                raise ValueError(f"Classe ID {cls_id} não existe no modelo: {nomes_classes_modelo}")
            nome = nomes_classes_modelo[cls_id]
        else:
            encontrados = [
                k for k, v in nomes_classes_modelo.items()
                if v.lower() == item_str.lower()
            ]
            if not encontrados:
                raise ValueError(f"Classe '{item_str}' não existe no modelo: {nomes_classes_modelo}")
            cls_id = encontrados[0]
            nome = nomes_classes_modelo[cls_id]

        if cls_id not in mapa:
            mapa[cls_id] = len(nomes_finais)
            nomes_finais.append(nome)

    return nomes_finais, mapa


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Gera pré-rótulos com LibreYOLO em .zip pronto para importar no CVAT local."
    )
    parser.add_argument(
        "--tarefa",
        default="deteccao",
        choices=sorted(EXPORTADORES_TAREFA.keys()),
        help="Tipo de tarefa para formatar os rótulos (padrão: deteccao).",
    )
    parser.add_argument("--modelo", required=True, help="Caminho para o arquivo .pt do modelo.")
    parser.add_argument("--imagens", required=True, help="Pasta com as imagens a pré-rotular.")
    parser.add_argument("--output-zip", required=True, help="Caminho de saída do .zip (ex.: no Google Drive).")
    parser.add_argument(
        "--prefixo-cvat",
        default="",
        help=(
            "Subpasta exibida antes do nome da imagem na task do CVAT "
            "(ex.: 'train' ou 'val' se no CVAT aparecer 'train/IMG_001.JPG')."
        ),
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=None,
        help="Opcional: nomes ou IDs das classes a manter (ex.: --classes classe_a).",
    )
    parser.add_argument("--conf", type=float, default=0.5, help="Limiar de confiança (padrão: 0.5).")
    parser.add_argument("--imgsz", type=int, default=1280, help="Tamanho da entrada/tile (padrão: 1280).")
    parser.add_argument("--overlap-ratio", type=float, default=0.2, help="Overlap do tiling (padrão: 0.2).")
    parser.add_argument("--max-det", type=int, default=3000, help="Máximo de detecções por imagem.")
    parser.add_argument("--batch", type=int, default=4, help="Tamanho do lote de inferência.")
    parser.add_argument("--device", default="0", help="Dispositivo ('0' para GPU, 'cpu' para CPU).")
    parser.add_argument(
        "--no-tiling",
        action="store_true",
        help="Desativa o tiling nativo do LibreYOLO (útil apenas para imagens já pequenas).",
    )
    return parser.parse_args()


def main() -> None:
    from libreyolo import LibreYOLO

    args = parse_args()
    formatador = EXPORTADORES_TAREFA[args.tarefa]

    pasta_imagens = Path(args.imagens).expanduser().resolve()
    caminho_modelo = Path(args.modelo).expanduser().resolve()
    output_zip = Path(args.output_zip).expanduser().resolve()

    if not caminho_modelo.exists():
        raise FileNotFoundError(f"Modelo não encontrado: {caminho_modelo}")
    if not pasta_imagens.is_dir():
        raise NotADirectoryError(f"Pasta de imagens não encontrada: {pasta_imagens}")

    imagens = listar_imagens(pasta_imagens)
    if not imagens:
        raise ValueError(f"Nenhuma imagem encontrada em: {pasta_imagens}")

    prefixo = args.prefixo_cvat.replace("\\", "/").strip("/")
    base_cvat = f"obj_train_data/{prefixo}" if prefixo else "obj_train_data"

    print(
        f"[pre-rotulo] tarefa: {args.tarefa} | {len(imagens)} imagens | "
        f"modelo: {caminho_modelo.name} | base_cvat: {base_cvat}"
    )
    modelo = LibreYOLO(str(caminho_modelo))

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    zip_tmp = output_zip.with_suffix(output_zip.suffix + ".tmp")

    nomes_finais: list[str] | None = None
    mapa_classes: dict[int, int] | None = None
    linhas_train_txt: list[str] = []
    total_itens = 0

    with zipfile.ZipFile(zip_tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for i in range(0, len(imagens), args.batch):
            lote = imagens[i:i + args.batch]
            resultados = modelo(
                [str(p) for p in lote],
                tiling=not args.no_tiling,
                overlap_ratio=args.overlap_ratio,
                imgsz=args.imgsz,
                max_det=args.max_det,
                conf=args.conf,
                batch=len(lote),
                device=args.device,
            )
            if not isinstance(resultados, (list, tuple)):
                resultados = [resultados]

            for caminho_img, resultado in zip(lote, resultados):
                if nomes_finais is None:
                    nomes_finais, mapa_classes = resolver_mapa_classes(resultado.names, args.classes)
                    print(f"[pre-rotulo] classes exportadas: {nomes_finais}")

                largura, altura = obter_dimensoes_imagem(caminho_img)
                linhas_label = formatador(resultado, mapa_classes, largura, altura)

                total_itens += len(linhas_label)
                rel_img = f"{base_cvat}/{caminho_img.name}"
                rel_txt = f"{base_cvat}/{caminho_img.stem}.txt"
                linhas_train_txt.append(rel_img)
                zf.writestr(rel_txt, "\n".join(linhas_label) + ("\n" if linhas_label else ""))

            print(f"[pre-rotulo] processadas {min(i + args.batch, len(imagens))}/{len(imagens)}")

        nomes_finais = nomes_finais or []
        zf.writestr("obj.names", "\n".join(nomes_finais) + "\n")
        zf.writestr(
            "obj.data",
            f"classes = {len(nomes_finais)}\ntrain = train.txt\nnames = obj.names\nbackup = backup/\n",
        )
        zf.writestr("train.txt", "\n".join(linhas_train_txt) + "\n")

    os.replace(zip_tmp, output_zip)
    print(f"[pre-rotulo] pronto: {output_zip} ({total_itens} rótulos em {len(imagens)} imagens)")


if __name__ == "__main__":
    main()
