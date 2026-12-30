"""Registro central de backends de treino e avaliação.

Para adicionar um novo modelo ou tarefa (ex.: sklearn, lightgbm, segmentacao):
1. Crie `src/backends/<nome>.py` com `treinar(...)` e/ou `avaliar(...)` (e
   opcionalmente `adicionar_args_eval(parser)`).
2. Registre o módulo/funções nos dicionários abaixo.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from backends import libreyolo_deteccao

BACKENDS_TREINO: dict[str, Callable[..., Any]] = {
    "libreyolo:deteccao": libreyolo_deteccao.treinar,
    "libreyolo": libreyolo_deteccao.treinar,
}

AVALIADORES: dict[str, tuple[Callable[..., Any], Callable[[Any], None] | None]] = {
    "libreyolo:deteccao": (libreyolo_deteccao.avaliar, libreyolo_deteccao.adicionar_args_eval),
}
