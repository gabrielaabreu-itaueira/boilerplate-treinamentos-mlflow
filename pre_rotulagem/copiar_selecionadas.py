"""Copia imagens selecionadas em um CSV para `<destino>/<split>/<nome_saida>`.

Funciona tanto no Google Colab (ex.: copiando direto do Drive para a pasta do
projeto) quanto no Windows (PowerShell/CMD).

Exemplo no Colab:
    python pre_rotulagem/copiar_selecionadas.py \
        --csv /content/drive/MyDrive/selecao.csv \
        --origem /content/drive/MyDrive/pasta_origem \
        --destino /content/drive/MyDrive/ml_projetos/MEU_PROJETO/v1/originais
"""

from __future__ import annotations

import argparse
import csv
import shutil
from collections import Counter, defaultdict
from pathlib import Path

EXTENSOES_IMAGEM = {".jpg", ".jpeg", ".png"}


def normalizar_texto(texto: str) -> str:
    return texto.upper().replace(" ", "")


def indexar_imagens_origem(raiz: Path) -> dict[str, list[Path]]:
    """Mapeia nome_arquivo.lower() -> lista de caminhos encontrados na origem."""
    indice: dict[str, list[Path]] = defaultdict(list)
    for caminho in raiz.rglob("*"):
        if caminho.is_file() and caminho.suffix.lower() in EXTENSOES_IMAGEM:
            indice[caminho.name.lower()].append(caminho)
    return indice


def escolher_caminho(candidatos: list[Path], grupo: str) -> Path:
    """Se houver mais de uma pasta com o mesmo nome de arquivo, prioriza a do grupo."""
    if len(candidatos) == 1 or not grupo:
        return candidatos[0]

    grupo_norm = normalizar_texto(grupo)
    for c in candidatos:
        if grupo_norm in normalizar_texto(str(c.parent)):
            return c

    return candidatos[0]


def extrair_nome_arquivo(valor: str) -> str:
    return valor.strip().replace("\\", "/").rsplit("/", 1)[-1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Copia imagens selecionadas via CSV para pastas organizadas por split."
    )
    parser.add_argument("--csv", required=True, help="Caminho para o CSV com a seleção.")
    parser.add_argument("--origem", required=True, help="Pasta raiz onde estão as imagens originais.")
    parser.add_argument("--destino", required=True, help="Pasta base de destino (<destino>/<split>/...).")
    parser.add_argument("--coluna-split", default="split", help="Nome da coluna de split no CSV.")
    parser.add_argument("--coluna-grupo", default="projeto", help="Coluna para desempatar nomes repetidos.")
    parser.add_argument(
        "--coluna-arquivo",
        default="caminho_staging_gcs",
        help="Coluna com o nome ou caminho do arquivo de imagem.",
    )
    parser.add_argument(
        "--coluna-saida",
        default="id_imagem",
        help="Coluna usada como nome do arquivo copiado (fallback: nome original).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    csv_selecao = Path(args.csv).expanduser().resolve()
    origem_base = Path(args.origem).expanduser().resolve()
    destino_base = Path(args.destino).expanduser().resolve()

    if not csv_selecao.exists():
        raise FileNotFoundError(f"CSV não encontrado: {csv_selecao}")
    if not origem_base.is_dir():
        raise NotADirectoryError(f"Pasta de origem não encontrada: {origem_base}")

    print(f"[copiar] indexando imagens em {origem_base}...")
    indice = indexar_imagens_origem(origem_base)
    print(f"[copiar] total encontradas na origem: {sum(len(v) for v in indice.values())}")

    copiadas = Counter()
    ja_existiam = Counter()
    nao_encontradas: list[tuple[str, str, str]] = []

    with csv_selecao.open("r", encoding="utf-8-sig", newline="") as f:
        leitor = csv.DictReader(f)
        for linha in leitor:
            split = linha[args.coluna_split].strip()
            grupo = linha.get(args.coluna_grupo, "").strip()
            arquivo = extrair_nome_arquivo(linha[args.coluna_arquivo])
            nome_saida = (linha.get(args.coluna_saida) or "").strip() or arquivo

            candidatos = indice.get(arquivo.lower(), [])
            if not candidatos:
                nao_encontradas.append((split, grupo, arquivo))
                continue

            origem = escolher_caminho(candidatos, grupo)
            pasta_destino = destino_base / split
            pasta_destino.mkdir(parents=True, exist_ok=True)
            destino = pasta_destino / nome_saida

            if destino.exists():
                ja_existiam[split] += 1
                continue

            shutil.copy2(origem, destino)
            copiadas[split] += 1

    print("\nResumo:")
    splits = sorted(set(copiadas) | set(ja_existiam) | {s for s, _, _ in nao_encontradas})
    for split in splits:
        n_miss = sum(1 for s, _, _ in nao_encontradas if s == split)
        print(
            f"  - {split}: {copiadas[split]} copiadas | "
            f"{ja_existiam[split]} já existiam | {n_miss} não encontradas"
        )

    if nao_encontradas:
        print("\nPrimeiras não encontradas:")
        for split, grupo, arquivo in nao_encontradas[:15]:
            print(f"  [{split}] {grupo} / {arquivo}")


if __name__ == "__main__":
    main()
