"""Ponto de entrada do servidor MCP (transporte stdio).

Formas de execução:
  - console script (recomendado para hosts): papalegus-mcp
  - arquivo direto:                          python mcp_server/server.py
  - SDK CLI:                                 mcp run mcp_server/server.py

Regra de ouro de servidores stdio: NADA pode ser escrito em stdout —
o stdout transporta exclusivamente o protocolo JSON-RPC. Logs vão
para o stderr via logging.
"""

import logging
import sys

from mcp_server import mcp


def main() -> None:
    """Console script (papalegus-mcp)."""
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    mcp.run()


if __name__ == "__main__":
    main()
