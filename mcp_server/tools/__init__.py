"""Importar este pacote registra todas as tools no servidor.

O registro é um efeito colateral da importação (os decorators
@mcp.tool() rodam quando o módulo é carregado). O server.py importa
este pacote uma única vez para garantir que tudo está registrado
antes do mcp.run().
"""

from mcp_server.tools import (
    datasets,  # noqa: F401
    training,  # noqa: F401
)
