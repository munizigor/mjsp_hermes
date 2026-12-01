# Testes Unitários da Migração para `db.py`

Este diretório contém os testes unitários que validam a integração de módulos refatorados com a interface centralizada de banco de dados (`get_db_connection` e `db_transaction`), sem exigir MariaDB ou dependências pesadas instaladas no ambiente local.

## Pré-requisitos

- Python instalado (testado em Windows com PowerShell e ambiente virtual `.venv`).
- Repositório na pasta `H:\_Repositorios-Rafaela\_Hermes\mjsp_hermes\backend` (ajuste o caminho conforme o seu ambiente).

## 1. Criar e ativar o ambiente virtual (`venv`)

No PowerShell, dentro da pasta `backend`:

```powershell
cd /backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Para sair do ambiente virtual depois:

```powershell
deactivate
```

## 2. Configurar o `PYTHONPATH`

Na mesma sessão do PowerShell (com `.venv` ativo), adicione a raiz de `backend` e as subpastas necessárias ao `PYTHONPATH`:

```powershell
$root = (Get-Location).Path
$env:PYTHONPATH = "$root;$root\src;$root\src\interpretation;$root\sapp\src"
```

## 3. Executar os testes

Rode a descoberta de testes na pasta `tests_units`:

```powershell
python -m unittest discover -s tests_units -v
```

