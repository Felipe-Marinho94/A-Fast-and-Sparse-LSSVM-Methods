"""Testes do servidor MCP usando o Client in-memory do SDK.

O Client do SDK v2 conecta TAMBÉM em memória: Client(mcp) fala com o
servidor no mesmo processo — sem subprocess, sem porta, sem rede.
É o equivalente do TestClient do FastAPI, e é o mesmo mecanismo que o
próprio SDK usa para testar a si mesmo.
"""

import pytest
from mcp import Client

from mcp_server import mcp


@pytest.fixture
def anyio_backend():
    """O Client é assíncrono (anyio). Especificamos o backend asyncio."""
    return "asyncio"


@pytest.fixture
async def client():
    async with Client(mcp, raise_exceptions=True) as c:
        yield c


@pytest.mark.anyio
async def test_list_tools(client):
    # SDK v2: list_tools() devolve ListToolsResult (model Pydantic)
    # com .tools (list[Tool]) e .next_cursor (paginação do protocolo)
    result = await client.list_tools()
    nomes = {t.name for t in result.tools}
    esperadas = {
        "list_models",
        "list_kernels",
        "list_datasets",
        "load_dataset",
        "train_and_evaluate",
        "compare_algorithms",
    }
    assert esperadas.issubset(nomes)


@pytest.mark.anyio
async def test_list_datasets(client):
    result = await client.call_tool("list_datasets", {})
    # retorno escalar -> embrulhado em {"result": ...}
    assert "haberman" in result.structured_content["result"]


@pytest.mark.anyio
async def test_load_dataset(client):
    result = await client.call_tool("load_dataset", {"name": "haberman"})
    info = result.structured_content
    assert info["n_rows"] > 0
    nomes = [c["name"] for c in info["columns"]]
    assert "Class" in nomes
    assert "Class" in info["binary_targets"]


@pytest.mark.anyio
async def test_train_and_evaluate(client):
    result = await client.call_tool(
        "train_and_evaluate",
        {
            "model": "tcsmo_lssvm",
            "dataset": "haberman",
            "target_column": "Class",
            "max_rows": 300,
            "algorithm_params": {"max_iterations": 20},
        },
    )
    report = result.structured_content
    assert report["n_samples"] == 300
    assert 0 < report["metrics"]["accuracy"] <= 1
    assert report["train_time_seconds"] >= 0
    assert report["label_map"]
    assert report["sparsity"] is not None and 0 < report["sparsity"] <= 1


@pytest.mark.anyio
async def test_model_inexistente_retorna_erro_legivel(client):
    result = await client.call_tool(
        "train_and_evaluate",
        {
            "model": "nao_existe",
            "dataset": "haberman",
            "target_column": "Class",
        },
    )
    # ToolError -> is_error=True e a MENSAGEM chega no content
    assert result.is_error
    assert "não registrado" in result.content[0].text


@pytest.mark.anyio
async def test_compare_algorithms(client):
    result = await client.call_tool(
        "compare_algorithms",
        {
            "models": ["tcsmo_lssvm", "scg_lssvm"],
            "dataset": "haberman",
            "target_column": "Class",
            "max_rows": 300,
            "algorithm_params": {"max_iterations": 20},
        },
    )
    rows = result.structured_content["rows"]
    assert len(rows) == 2
    assert all(r["status"] == "ok" for r in rows)
