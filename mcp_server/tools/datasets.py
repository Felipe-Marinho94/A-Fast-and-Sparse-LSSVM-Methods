"""Tools de descoberta de datasets (somente leitura)."""

from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from mcp_server import mcp
from mcp_server.pipeline import dataset_info, list_dataset_names
from mcp_server.schemas import DatasetInfo


@mcp.tool(annotations=ToolAnnotations(read_only_hint=True))
def list_datasets() -> list[str]:
    """Lista os nomes dos datasets UCI disponíveis (sem extensão)."""
    return list_dataset_names()


@mcp.tool(annotations=ToolAnnotations(read_only_hint=True))
def load_dataset(name: str) -> DatasetInfo:
    """Descreve um dataset: linhas, colunas, tipos, nulos e colunas
    binárias candidatas a alvo de classificação."""
    try:
        return dataset_info(name)
    except ValueError as e:
        raise ToolError(str(e)) from e
