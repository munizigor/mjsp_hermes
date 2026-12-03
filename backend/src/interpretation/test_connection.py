from datetime import datetime
import json
import os
import threading
from time import sleep, time

from start import start_and_listen
import db


def _split_sql_statements(sql_script: str) -> list[str]:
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

        if ch == "/" and nxt == "*":
            end_idx = sql_script.find("*/", i + 2)
            if end_idx == -1:
                break
            i = end_idx + 2
            continue

        if ch == "-" and nxt == "-":
            eol_idx = sql_script.find("\n", i + 2)
            if eol_idx == -1:
                break
            i = eol_idx + 1
            continue

        cleaned_chars.append(ch)
        i += 1

    return [stmt.strip() for stmt in "".join(cleaned_chars).split(";") if stmt.strip()]


def ensure_schema_initialized(db_name: str) -> None:
    required_tables = {
        "emergencies",
        "call_logs",
        "emergency_transcripts",
        "emergency_audios",
        "resultados_inferencia",
        "metrics",
    }
    with db.get_db_connection() as db_conn:
        with db_conn.cursor() as cur:
            cur.execute(
                """
                SELECT TABLE_NAME
                FROM information_schema.TABLES
                WHERE TABLE_SCHEMA = %s
                """,
                (db_name,),
            )
            existing = {row[0] for row in cur.fetchall()}

    if required_tables.issubset(existing):
        return

    sql_path = "/init.sql" if os.path.exists("/init.sql") else "src/init.sql"
    with open(sql_path, "r", encoding="utf-8") as f:
        statements = _split_sql_statements(f.read())

    with db.db_transaction() as db_conn:
        with db_conn.cursor() as cur:
            for stmt in statements:
                cur.execute(stmt)


def populate_db():
    contexts_list_path = "/datasets/emergencias-exemplos1.txt"
    with open(contexts_list_path, "r", encoding="utf-8") as f:
        transcription_strs = [
            line.rstrip("\n") for line in f.readlines() if len(line.rstrip("\n")) > 0
        ]

    start_dt = datetime.fromtimestamp(time() - 0.6)
    now_ts = int(time())

    with db.db_transaction() as db_conn:
        emergency_ids = []
        with db_conn.cursor() as cursor:
            for _ in range(len(transcription_strs)):
                cursor.execute(
                    "INSERT INTO emergencies (operator_unique_code) VALUES (%s)",
                    ("pita_test",),
                )
                emergency_ids.append(cursor.lastrowid)

        transcriptions_to_insert = [
            (em_id, t.strip(), start_dt, now_ts, "direct_text")
            for em_id, t in zip(emergency_ids, transcription_strs)
        ]

        with db_conn.cursor() as cursor:
            cursor.executemany(
                """
                INSERT INTO emergency_transcripts
                (id_emergencia, part, start_time, horario_de_transcricao, transcription_model)
                VALUES (%s, %s, %s, %s, %s)
                """,
                transcriptions_to_insert,
            )

    with db.get_db_connection() as db_conn:
        with db_conn.cursor() as cursor:
            cursor.execute("SELECT * FROM emergencies")
            print("emergencies:")
            for em in cursor.fetchall():
                print(em)

            cursor.execute("SELECT * FROM emergency_transcripts")
            print("emergency_transcripts:")
            for em_trans in cursor.fetchall():
                print(em_trans)


def list_inference_results():
    with db.get_db_connection() as db_conn:
        with db_conn.cursor() as cursor:
            cursor.execute("SELECT * FROM resultados_inferencia")
            results = cursor.fetchall()

    if results:
        print("results_inferencia:")
        for result in results:
            print(result)
    else:
        print("No results found yet")


if __name__ == "__main__":
    with open("/config.json", "r", encoding="utf-8") as f:
        config_json = json.load(f)
    print("Config loaded:", config_json)
    interpretation_config = config_json.get("interpretation", {})
    hardware_config = interpretation_config.get("hardware_config", "cpu")
    delay = interpretation_config.get("delay", 5)
    n_in_batch = interpretation_config.get("n_in_batch", 10)
    print("Interpretation:", hardware_config, delay, n_in_batch)

    db_name = os.environ.get("MARIADB_DATABASE", "hermes_staging")
    ensure_schema_initialized(db_name)

    populate_db()

    def monitoring_loop():
        while True:
            sleep(10)
            list_inference_results()

    monitoring_thread = threading.Thread(target=monitoring_loop, daemon=True)
    monitoring_thread.start()
    print("Started monitoring loop in background thread")

    start_and_listen(hardware_config, delay=delay, n_in_batch=n_in_batch)