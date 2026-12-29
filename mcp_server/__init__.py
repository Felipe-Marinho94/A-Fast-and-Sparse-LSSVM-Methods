"""Servidor MCP da lib papalegus.

Cria a instância única de MCPServer e REGISTRA todas as tools.

A ordem abaixo é importante e não é acidental:
1. a instância "mcp" é criada primeiro;
2. SÓ DEPOIS importamos os módulos de tools, pois eles fazem
   `from mcp_server import mcp` e decoram com @mcp.tool().

Consequência: importar mcp_server (de QUALQUER entry point —
server.py, testes, outros clientes) sempre produz o servidor COMPLETO.
"""

from mcp.server import MCPServer

mcp = MCPServer(
    "papalegus",
    instructions=(
        "Biblioteca de modelos de kernel (LSSVM) com treinamento rápido e esparsop. "
        "Fluxo recomendado: 1) list_datasets, 2) load_dataset para ver colunas e "
        "candidatas de alvo binário, 3) train_and_evaluate para um modelo ou "
        "compare_algorithms para benchmark entre algoritmos. "
        "Labels binárias são normalizadas para -1/+1 automaticamente. "
        "Para iterações rápidas de hiperparâmetros, use max_rows menor (ex.: 1000)."
    ),
)

# Registra todas as tools (efeito colateral do import dos módulos).
# E402: imports após código proposital — a instância deve existir antes.
from mcp_server.tools import (
    datasets,  # noqa: F401
    training,  # noqa: F401
)
