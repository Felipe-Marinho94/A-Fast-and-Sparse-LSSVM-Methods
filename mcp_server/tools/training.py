"""Tools de treinamento/avaliação — o coração do servidor."""

import logging
from typing import Annotated

from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

import papalegus
from mcp_server import mcp
from mcp_server.pipeline import run_comparison, run_training
from mcp_server.schemas import ComparisonReport, TrainingReport

logger = logging.getLogger("papalegus.mcp")


@mcp.tool(annotations=ToolAnnotations(read_only_hint=True))
def list_models() -> list[str]:
    """Lista os algoritmos LSSVM disponíveis para treino."""
    return sorted(papalegus.MODEL_REGISTRY)


@mcp.tool(annotations=ToolAnnotations(read_only_hint=True))
def list_kernels() -> list[str]:
    """Lista os kernels disponíveis."""
    return sorted(papalegus.KERNEL_REGISTRY)


@mcp.tool(title="Treinar e avaliar um LSSVM")
def train_and_evaluate(
    model: Annotated[str, Field(description="Algoritmo a treinar (veja list_models)")],
    dataset: Annotated[str, Field(description="Dataset UCI (veja list_datasets)")],
    target_column: Annotated[
        str, Field(description="Coluna de classe binária (veja load_dataset)")
    ],
    kernel: Annotated[
        str, Field(description="Kernel: 'rbf' (padrão), 'linear' ou 'polynomial'")
    ] = "rbf",
    kernel_params: Annotated[
        dict[str, float] | None,
        Field(
            description="Parâmetros do kernel, ex.: {'sigma': 1.0} para rbf, {'C': 1, 'degree': 3} para polynomial"
        ),
    ] = None,
    tikhonov_regularization: Annotated[
        float | None,
        Field(description="Regularização de Tikhonov. None = padrão do modelo"),
    ] = None,
    algorithm_params: Annotated[
        dict[str, float | int] | None,
        Field(
            description="Parâmetros de convergência do fit, ex.: {'max_iterations': 300, 'tolerance': 0.001}"
        ),
    ] = None,
    test_size: Annotated[float, Field(description="Fração de dados para teste")] = 0.3,
    max_rows: Annotated[
        int,
        Field(
            description="Teto de linhas usadas (amostragem). Reduza para iterações rápidas"
        ),
    ] = 5000,
    random_state: Annotated[int, Field(description="Semente (reprodutibilidade)")] = 42,
) -> TrainingReport:
    """Treina um LSSVM e devolve métricas (accuracy/precision/recall/F1),
    esparicidade (vetores de suporte) e tempo de treino."""
    logger.info("train_and_evaluate model=%s dataset=%s", model, dataset)
    try:
        return run_training(
            model=model,
            dataset=dataset,
            target_column=target_column,
            kernel=kernel,
            kernel_params=kernel_params,
            tikhonov_regularization=tikhonov_regularization,
            algorithm_params=algorithm_params,
            test_size=test_size,
            max_rows=max_rows,
            random_state=random_state,
        )
    except Exception as e:
        raise ToolError(str(e)) from e


@mcp.tool(title="Comparar algoritmos LSSVM (benchmark)")
def compare_algorithms(
    dataset: str,
    target_column: str,
    models: Annotated[
        list[str] | None, Field(description="Subconjunto de modelos; None = todos")
    ] = None,
    kernel: Annotated[
        str, Field(description="Kernel (mesmas opções de train_and_evaluate)")
    ] = "rbf",
    max_rows: int = 5000,
    test_size: float = 0.3,
    random_state: int = 42,
    algorithm_params: Annotated[
        dict[str, float | int] | None,
        Field(description="Mesma semântica de train_and_evaluate"),
    ] = None,
) -> ComparisonReport:
    """Roda todos (ou um subconjunto de) algoritmos no mesmo dataset e
    devolve uma tabela comparativa (accuracy, tempo, esparicidade).
    Falha de um modelo vira 'erro' na linha dele, sem interromper os demais."""
    try:
        return run_comparison(
            models=models,
            dataset=dataset,
            target_column=target_column,
            kernel=kernel,
            max_rows=max_rows,
            test_size=test_size,
            random_state=random_state,
            algorithm_params=algorithm_params,
        )
    except Exception as e:
        raise ToolError(str(e)) from e
