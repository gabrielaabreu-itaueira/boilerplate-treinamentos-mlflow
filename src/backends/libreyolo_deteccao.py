"""Backend LibreYOLO para detecção de objetos (e métricas de contagem por imagem).

Centraliza tudo que é específico de LibreYOLO + detecção:
- `treinar`: usa `MLflowLogger` nativo do LibreYOLO.
- `avaliar`: roda inferência com tiling uma única vez e calcula P/R/F1 + erro de
  contagem por limiar de confiança, geral e por grupo (prefixo antes de '_').
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

EXTENSOES_IMAGEM = {".jpg", ".jpeg", ".png"}


# ---------------------------------------------------------------------------
# Treino
# ---------------------------------------------------------------------------

def treinar(
    cfg: dict[str, Any],
    run_name: str,
    tracking_uri: str,
    experimento_nome: str,
) -> Path:
    """Executa um treino LibreYOLO usando o MLflowLogger nativo."""
    from libreyolo import LibreYOLO
    from libreyolo.training import MLflowLogger

    pesos_base = cfg["modelo"]["pesos_base"]
    dataset_yaml = cfg["dataset"]["yaml"]
    args_treino = dict(cfg.get("train", {}))
    args_treino["data"] = dataset_yaml
    args_treino["name"] = run_name

    mlflow_cfg = cfg.get("tracking", {})
    args_treino["loggers"] = [
        MLflowLogger(
            tracking_uri=tracking_uri,
            experiment_name=experimento_nome,
            run_name=run_name,
            log_artifacts=mlflow_cfg.get("log_artifacts", True),
            log_checkpoints=mlflow_cfg.get("log_checkpoints", True),
        )
    ]

    model = LibreYOLO(pesos_base)
    model.train(**args_treino)

    pasta_projeto = Path(args_treino.get("project", "runs"))
    return pasta_projeto / run_name


# ---------------------------------------------------------------------------
# Avaliação (detecção + contagem)
# ---------------------------------------------------------------------------

def _listar_imagens(pasta: Path) -> list[Path]:
    return sorted(
        p for p in pasta.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSOES_IMAGEM
    )


def _extrair_grupo(nome_arquivo: str) -> str:
    """Usa o prefixo antes do primeiro '_' (ex.: GRUPO1_IMG_0001.JPG -> GRUPO1)."""
    return nome_arquivo.split("_", 1)[0] if "_" in nome_arquivo else "geral"


def _obter_dimensoes_imagem(caminho: Path) -> tuple[int, int]:
    with Image.open(caminho) as img:
        img = ImageOps.exif_transpose(img)
        return img.size


def _carregar_gt_xyxy(
    caminho_label: Path,
    largura: int,
    altura: int,
    classe_id: int | None = 0,
) -> np.ndarray:
    """Carrega rótulos YOLO (xc, yc, w, h normalizados) como array Nx4 xyxy em pixels."""
    if not caminho_label.exists():
        return np.zeros((0, 4), dtype=np.float32)

    boxes: list[list[float]] = []
    for linha in caminho_label.read_text(encoding="utf-8").splitlines():
        partes = linha.strip().split()
        if len(partes) < 5:
            continue
        cls_id = int(float(partes[0]))
        if classe_id is not None and cls_id != classe_id:
            continue
        xc, yc, w, h = (float(p) for p in partes[1:5])
        x1 = (xc - w / 2.0) * largura
        y1 = (yc - h / 2.0) * altura
        x2 = (xc + w / 2.0) * largura
        y2 = (yc + h / 2.0) * altura
        boxes.append([x1, y1, x2, y2])

    return np.array(boxes, dtype=np.float32) if boxes else np.zeros((0, 4), dtype=np.float32)


def _calcular_matriz_iou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    ax1, ay1, ax2, ay2 = np.split(boxes_a[:, None, :], 4, axis=-1)
    bx1, by1, bx2, by2 = np.split(boxes_b[None, :, :], 4, axis=-1)

    inter_x1 = np.maximum(ax1, bx1)
    inter_y1 = np.maximum(ay1, by1)
    inter_x2 = np.minimum(ax2, bx2)
    inter_y2 = np.minimum(ay2, by2)

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter = (inter_w * inter_h).squeeze(-1)

    area_a = np.maximum(0.0, (ax2 - ax1) * (ay2 - ay1)).squeeze(-1)
    area_b = np.maximum(0.0, (bx2 - bx1) * (by2 - by1)).squeeze(-1)
    uniao = area_a + area_b - inter
    return np.where(uniao > 0, inter / uniao, 0.0)


def casar_deteccoes(
    pred_boxes: np.ndarray,
    pred_confs: np.ndarray,
    gt_boxes: np.ndarray,
    iou_limiar: float,
) -> tuple[int, int, int]:
    """Matching guloso 1-para-1 ordenado por confiança. Retorna (tp, fp, fn)."""
    n_pred = len(pred_boxes)
    n_gt = len(gt_boxes)

    if n_pred == 0:
        return 0, 0, n_gt
    if n_gt == 0:
        return 0, n_pred, 0

    ordem = np.argsort(-pred_confs)
    pred_boxes = pred_boxes[ordem]
    matriz_iou = _calcular_matriz_iou(pred_boxes, gt_boxes)

    gt_usadas = np.zeros(n_gt, dtype=bool)
    tp = 0
    for i in range(n_pred):
        ious = matriz_iou[i]
        melhor_idx = int(np.argmax(ious))
        if ious[melhor_idx] >= iou_limiar and not gt_usadas[melhor_idx]:
            gt_usadas[melhor_idx] = True
            tp += 1

    return tp, n_pred - tp, n_gt - tp


def _resumir_grupo(df: pd.DataFrame, conf: float, grupo: str) -> dict[str, Any]:
    tp = int(df["tp"].sum())
    fp = int(df["fp"].sum())
    fn = int(df["fn"].sum())

    precisao = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    revocacao = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precisao * revocacao / (precisao + revocacao)) if (precisao + revocacao) > 0 else 0.0

    erros = df["erro_contagem"].to_numpy(dtype=float)
    return {
        "conf": conf,
        "grupo": grupo,
        "n_imagens": len(df),
        "total_real": int(df["n_real"].sum()),
        "total_prev": int(df["n_prev"].sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precisao": round(precisao, 4),
        "revocacao": round(revocacao, 4),
        "f1": round(f1, 4),
        "mae_contagem": round(float(np.mean(np.abs(erros))) if len(erros) else 0.0, 2),
        "rmse_contagem": round(float(math.sqrt(np.mean(erros ** 2))) if len(erros) else 0.0, 2),
        "vies_contagem": round(float(np.mean(erros)) if len(erros) else 0.0, 2),
    }


def adicionar_args_eval(parser) -> None:
    """Registra na CLI as flags específicas de avaliação LibreYOLO + detecção."""
    parser.add_argument(
        "--confs",
        nargs="+",
        type=float,
        default=[0.3, 0.4, 0.5, 0.6, 0.7],
        help="Limiares de confiança a avaliar (padrão: 0.3 0.4 0.5 0.6 0.7).",
    )
    parser.add_argument("--iou", type=float, default=0.5, help="Limiar de IoU (padrão: 0.5).")
    parser.add_argument("--classe-id", type=int, default=0, help="ID da classe (-1 para todas).")
    parser.add_argument("--imgsz", type=int, default=1280, help="Tamanho da entrada/tile (padrão: 1280).")
    parser.add_argument("--overlap-ratio", type=float, default=0.2, help="Overlap do tiling (padrão: 0.2).")
    parser.add_argument("--max-det", type=int, default=3000, help="Máximo de detecções por imagem.")
    parser.add_argument("--batch", type=int, default=4, help="Tamanho do lote de inferência.")
    parser.add_argument("--device", default="0", help="Dispositivo ('0' para GPU, 'cpu' para CPU).")
    parser.add_argument("--no-tiling", action="store_true", help="Desativa tiling nativo.")


def avaliar(args) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, float]]:
    """Executa avaliação com tiling e retorna (df_resumo, df_por_imagem, params_mlflow, metricas_mlflow)."""
    from libreyolo import LibreYOLO

    pasta_imagens = Path(args.imagens).expanduser().resolve()
    pasta_labels = Path(args.labels).expanduser().resolve()
    caminho_modelo = Path(args.modelo).expanduser().resolve()

    if not caminho_modelo.exists():
        raise FileNotFoundError(f"Modelo não encontrado: {caminho_modelo}")
    if not pasta_imagens.is_dir():
        raise NotADirectoryError(f"Pasta de imagens não encontrada: {pasta_imagens}")
    if not pasta_labels.is_dir():
        raise NotADirectoryError(f"Pasta de labels não encontrada: {pasta_labels}")

    imagens = _listar_imagens(pasta_imagens)
    if not imagens:
        raise ValueError(f"Nenhuma imagem encontrada em: {pasta_imagens}")

    confs = sorted(set(args.confs))
    conf_min = min(confs)
    classe_filtro = None if args.classe_id < 0 else args.classe_id

    print(f"[eval] {len(imagens)} imagens | modelo: {caminho_modelo.name} | confs: {confs}")
    modelo = LibreYOLO(str(caminho_modelo))

    cache_inferencia: list[dict[str, Any]] = []
    for i in range(0, len(imagens), args.batch):
        lote = imagens[i:i + args.batch]
        resultados = modelo(
            [str(p) for p in lote],
            tiling=not args.no_tiling,
            overlap_ratio=args.overlap_ratio,
            imgsz=args.imgsz,
            max_det=args.max_det,
            conf=conf_min,
            batch=len(lote),
            device=args.device,
        )

        for caminho_img, resultado in zip(lote, resultados):
            largura, altura = _obter_dimensoes_imagem(caminho_img)
            gt_boxes = _carregar_gt_xyxy(
                pasta_labels / f"{caminho_img.stem}.txt",
                largura,
                altura,
                classe_id=classe_filtro,
            )

            if resultado.boxes is not None and len(resultado.boxes) > 0:
                pred_boxes = resultado.boxes.xyxy.cpu().numpy()
                pred_confs = resultado.boxes.conf.cpu().numpy()
                pred_cls = resultado.boxes.cls.cpu().numpy().astype(int)
                if classe_filtro is not None:
                    mask = pred_cls == classe_filtro
                    pred_boxes = pred_boxes[mask]
                    pred_confs = pred_confs[mask]
            else:
                pred_boxes = np.zeros((0, 4), dtype=np.float32)
                pred_confs = np.zeros((0,), dtype=np.float32)

            cache_inferencia.append(
                {
                    "imagem": caminho_img.name,
                    "grupo": _extrair_grupo(caminho_img.name),
                    "gt_boxes": gt_boxes,
                    "pred_boxes": pred_boxes,
                    "pred_confs": pred_confs,
                }
            )
        print(f"[eval] processadas {min(i + args.batch, len(imagens))}/{len(imagens)}")

    linhas_imagem: list[dict[str, Any]] = []
    linhas_resumo: list[dict[str, Any]] = []

    for conf in confs:
        registros_conf: list[dict[str, Any]] = []
        for item in cache_inferencia:
            mask = item["pred_confs"] >= conf
            pb = item["pred_boxes"][mask]
            pc = item["pred_confs"][mask]
            gb = item["gt_boxes"]

            tp, fp, fn = casar_deteccoes(pb, pc, gb, iou_limiar=args.iou)
            registro = {
                "conf": conf,
                "grupo": item["grupo"],
                "imagem": item["imagem"],
                "n_real": len(gb),
                "n_prev": len(pb),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "erro_contagem": len(pb) - len(gb),
            }
            registros_conf.append(registro)
            linhas_imagem.append(registro)

        df_conf = pd.DataFrame(registros_conf)
        linhas_resumo.append(_resumir_grupo(df_conf, conf, "GERAL"))
        for grupo, df_grupo in df_conf.groupby("grupo", sort=True):
            linhas_resumo.append(_resumir_grupo(df_grupo, conf, str(grupo)))

    df_resumo = pd.DataFrame(linhas_resumo)
    df_por_imagem = pd.DataFrame(linhas_imagem)

    params_mlflow = {
        "backend": "libreyolo",
        "tarefa": "deteccao",
        "modelo": caminho_modelo.name,
        "imagens": str(pasta_imagens),
        "iou": args.iou,
        "imgsz": args.imgsz,
        "overlap_ratio": args.overlap_ratio,
        "classe_id": args.classe_id,
    }

    metricas_mlflow: dict[str, float] = {}
    for _, row in df_resumo.iterrows():
        sufixo = f"{row['grupo']}_conf{int(round(row['conf'] * 100))}"
        for col in ("precisao", "revocacao", "f1", "mae_contagem", "vies_contagem"):
            metricas_mlflow[f"{col}_{sufixo}"] = float(row[col])

    return df_resumo, df_por_imagem, params_mlflow, metricas_mlflow
