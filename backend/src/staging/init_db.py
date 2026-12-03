import os
import time
import random
import pymysql


def _load_env_file() -> None:
    env_file_path = "/.env" if os.path.exists("/.env") else ".env"
    if not os.path.exists(env_file_path):
        return

    with open(env_file_path, "r", encoding="utf-8") as f:
        for rawline in f.read().splitlines():
            line = rawline.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            os.environ.setdefault(key, val)


def _get_db_config() -> dict:
    return {
        "host": os.environ.get("MARIADB_HOST", "mariadb"),
        "port": int(os.environ.get("MARIADB_PORT", "3306")),
        "user": os.environ.get("MARIADB_USER", "hermes_user"),
        "password": os.environ.get("MARIADB_PASSWORD", "UQsCQBNVJRFyuDvCJuNDrP6f_fAwJlO-wja6UjozNe4"),
        "database": os.environ.get("MARIADB_DATABASE", "hermes"),
        "charset": "utf8mb4",
        "connect_timeout": 5,
        "autocommit": False,
    }


def _connect_with_backoff(
    cfg: dict,
    max_attempts: int = 30,
    base_delay: float = 0.5,
    max_delay: float = 10.0,
    jitter: float = 0.25,
) -> pymysql.connections.Connection:
    last_exc: Exception | None = None

    for attempt in range(1, max_attempts + 1):
        try:
            conn = pymysql.connect(**cfg)
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()
            return conn
        except Exception as exc:
            last_exc = exc
            if attempt == max_attempts:
                break

            exp_delay = min(max_delay, base_delay * (2 ** (attempt - 1)))
            sleep_time = max(0.1, exp_delay + random.uniform(-jitter, jitter))
            print(
                f"[init_db] MariaDB indisponível (tentativa {attempt}/{max_attempts}): {exc}. "
                f"Tentando novamente em {sleep_time:.2f}s..."
            )
            time.sleep(sleep_time)

    assert last_exc is not None
    raise last_exc


def _schema_already_initialized(conn: pymysql.connections.Connection, db_name: str) -> bool:
    required_tables = {
        "emergencies",
        "call_logs",
        "emergency_transcripts",
        "emergency_audios",
        "resultados_inferencia",
        "metrics",
    }
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT TABLE_NAME
            FROM information_schema.TABLES
            WHERE TABLE_SCHEMA = %s
            """,
            (db_name,),
        )
        existing = {row[0] for row in cur.fetchall()}
    return required_tables.issubset(existing)


def _split_sql_statements(sql_script: str) -> list[str]:
    """
    Remove comentários de linha (--) e de bloco (/* ... */) fora de aspas
    e divide o script em statements individuais terminados por ';'.
    """
    cleaned_chars: list[str] = []
    i = 0
    n = len(sql_script)
    in_single_quote = False
    in_double_quote = False

    while i < n:
        ch = sql_script[i]
        nxt = sql_script[i + 1] if i + 1 < n else ""

        if in_single_quote:
            cleaned_chars.append(ch)
            if ch == "\\" and i + 1 < n:
                cleaned_chars.append(nxt)
                i += 2
                continue
            if ch == "'":
                in_single_quote = False
            i += 1
            continue

        if in_double_quote:
            cleaned_chars.append(ch)
            if ch == "\\" and i + 1 < n:
                cleaned_chars.append(nxt)
                i += 2
                continue
            if ch == '"':
                in_double_quote = False
            i += 1
            continue

        if ch == "'":
            in_single_quote = True
            cleaned_chars.append(ch)
            i += 1
            continue

        if ch == '"':
            in_double_quote = True
            cleaned_chars.append(ch)
            i += 1
            continue

        # Comentário de bloco /* ... */
        if ch == "/" and nxt == "*":
            end_idx = sql_script.find("*/", i + 2)
            if end_idx == -1:
                break
            i = end_idx + 2
            continue

        # Comentário de linha -- ...
        if ch == "-" and nxt == "-":
            eol_idx = sql_script.find("\n", i + 2)
            if eol_idx == -1:
                break
            i = eol_idx + 1
            continue

        cleaned_chars.append(ch)
        i += 1

    cleaned_sql = "".join(cleaned_chars)
    statements = [stmt.strip() for stmt in cleaned_sql.split(";")]
    return [stmt for stmt in statements if stmt]


def init_db() -> None:
    _load_env_file()
    cfg = _get_db_config()
    sql_path = "/init.sql" if os.path.exists("/init.sql") else "src/init.sql"

    print(
        f"[init_db] Conectando ao MariaDB em {cfg['host']}:{cfg['port']} "
        f"(database={cfg['database']})..."
    )
    conn = None
    try:
        conn = _connect_with_backoff(cfg)

        if _schema_already_initialized(conn, cfg["database"]):
            print(
                f"[init_db] Schema já inicializado no database '{cfg['database']}', "
                "pulando execução de DDL."
            )
            return

        print(f"[init_db] Executando schema de {sql_path}...")
        with open(sql_path, "r", encoding="utf-8") as init_sql_file:
            statements = _split_sql_statements(init_sql_file.read())

        with conn.cursor() as cur:
            for stmt in statements:
                cur.execute(stmt)
        conn.commit()
        print("[init_db] DB Initialization success!")
    except Exception:
        if conn is not None:
            conn.rollback()
        raise
    finally:
        if conn is not None:
            conn.close()


if __name__ == "__main__":
    init_db()