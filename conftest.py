"""Arquivo intencionalmente "vazio".

Por que ele existe?
O pytest, no modo padrão de importação ("prepend"), insere no sys.path o
diretório mais próximo do arquivo de teste que NÃO possui __init__.py.
Para tests/test_registry.py, esse diretório seria apenas tests/, e o
import papalegus (pacote na raiz do repositório) falharia.

A presença de um conftest.py na raiz faz o pytest inserir a raiz do
repositório no sys.path, permitindo importar papalegus, models, kernel,
etc., sem precisar instalar o pacote.
"""
