# Verificação do Lastro.ai

- Execute os testes com `uv run pytest`.
- Valide o estilo com `uv run ruff check src tests main.py` e
  `uv run ruff format --check src tests main.py`.
- A verificação de dependências lê `tool.lastro.architecture` do
  `pyproject.toml`. Os contratos são autocontidos. Conecte os adaptadores
  concretos nos pontos de composição.
- As verificações automatizadas usam diretórios isolados e dispensam acesso
  a provedores externos. Consulte a especificação em `docs/spec.md`.
