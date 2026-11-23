from datetime import datetime
import json
import os
import random
import sys
import time

from fastapi import APIRouter
from fastapi.responses import JSONResponse
import pymysql

from util import summarize_context

router = APIRouter()


def _get_mariadb_config() -> dict:
    return {
        "host": os.environ.get("MARIADB_HOST", "mariadb"),
        "port": int(os.environ.get("MARIADB_PORT", "3306")),
        "user": os.environ.get("MARIADB_USER", "hermes_user"),
        "password": os.environ.get("MARIADB_PASSWORD", "hermes_pass"),
        "database": os.environ.get("MARIADB_DATABASE", "hermes_staging"),
        "charset": "utf8mb4",
        "connect_timeout": 5,
        "autocommit": False,
    }


def _connect_mariadb_with_backoff(
    max_attempts: int = 20,
    base_delay: float = 0.5,
    max_delay: float = 10.0,
    jitter: float = 0.25,
) -> pymysql.connections.Connection:
    cfg = _get_mariadb_config()
    last_exc: Exception | None = None

    for attempt in range(1, max_attempts + 1):
        conn = None
        try:
            conn = pymysql.connect(**cfg)
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()
            return conn
        except Exception as exc:
            last_exc = exc
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            if attempt == max_attempts:
                break

            exp_delay = min(max_delay, base_delay * (2 ** (attempt - 1)))
            sleep_time = max(0.1, exp_delay + random.uniform(-jitter, jitter))
            print(
                f"[HERMES_GET_ROUTER_DB] MariaDB indisponível (tentativa {attempt}/{max_attempts}): {exc}. "
                f"Nova tentativa em {sleep_time:.2f}s...",
                file=sys.stderr,
            )
            time.sleep(sleep_time)

    assert last_exc is not None
    raise last_exc


def _to_float_timestamp(val) -> float:
    if isinstance(val, datetime):
        return val.timestamp()
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        try:
            return float(val)
        except ValueError:
            try:
                return datetime.fromisoformat(val).timestamp()
            except ValueError:
                return 0.0
    return 0.0


@router.get("/get_transcriptions/", response_class=JSONResponse)
def get_transcriptions(id_emergencia: int) -> dict:
    """
    Get the full transcription for a specific emergency.
    """
    db_conn = None
    try:
        db_conn = _connect_mariadb_with_backoff()
        with db_conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT et.part, et.horario_de_transcricao, et.actor, et.start_time
                FROM emergency_transcripts et
                WHERE et.id_emergencia = %s
                ORDER BY et.start_time ASC
                """,
                (id_emergencia,),
            )
            transcript_parts = cursor.fetchall()
    finally:
        if db_conn is not None:
            try:
                db_conn.close()
            except Exception:
                pass

    full_transcription = []
    if transcript_parts:
        for cols in transcript_parts:
            text = cols[0]
            actor = cols[2]
            transcription_time = cols[1]
            audio_time = cols[3]
            full_transcription.append(
                {
                    "actor": actor,
                    "text": text,
                    "transcription_time": transcription_time,
                    "audio_time": audio_time,
                }
            )

    return {"transcripts": full_transcription}


@router.get("/get_all_inference_results/", response_class=JSONResponse)
def get_all_inference_results(id_emergencia: int) -> dict:
    """
    Get all inference results for a specific emergency.
    """
    db_conn = None
    try:
        db_conn = _connect_mariadb_with_backoff()
        with db_conn.cursor() as cursor:
            cursor.execute(
                "SELECT * FROM resultados_inferencia WHERE id_emergencia = %s",
                (id_emergencia,),
            )
            inference_rows = cursor.fetchall()
            inference_columns = [
                desc[0] for desc in (cursor.description or [])
            ]

            inference_results = [
                {inference_columns[n]: row[n] for n in range(len(inference_columns))}
                for row in (inference_rows or [])
            ]

            cursor.execute(
                """
                SELECT et.part, et.horario_de_transcricao, et.actor
                FROM emergency_transcripts et
                WHERE et.id_emergencia = %s
                ORDER BY et.start_time ASC
                """,
                (id_emergencia,),
            )
            transcript_parts = cursor.fetchall()
    finally:
        if db_conn is not None:
            try:
                db_conn.close()
            except Exception:
                pass

    if not transcript_parts:
        transcript_parts = []

    if len(transcript_parts) > 0:
        full_transcription = "\n".join(
            [
                part[0] if not isinstance(part[2], str) else f"{part[2]}: {part[0]}"
                for part in transcript_parts
            ]
        )
    else:
        full_transcription = ""

    inference_sorted = summarize_context(inference_results)
    inference_sorted["transcricao"] = full_transcription

    nat_decisivas = inference_sorted["classificacao_decisiva"]
    nat_prob = inference_sorted["classificacoes_provaveis"]

    if len(nat_decisivas) > 0:
        smallest_dec_point = min([nat["points"] for nat in nat_decisivas])
    else:
        smallest_dec_point = 100.0

    for nat in nat_prob:
        nat["points"] = (nat["points"] / 100) * smallest_dec_point
    inference_sorted["natureza_inicial"] = nat_decisivas + nat_prob
    inference_sorted["natureza_inicial"] = sorted(
        inference_sorted["natureza_inicial"],
        key=lambda nat: nat["points"],
        reverse=True,
    )
    del inference_sorted["classificacao_decisiva"]
    del inference_sorted["classificacoes_provaveis"]

    return inference_sorted


@router.get("/get_cluster_metrics/", response_class=JSONResponse)
def get_cluster_metrics() -> dict:
    db_conn = None
    try:
        db_conn = _connect_mariadb_with_backoff()
        with db_conn.cursor() as cursor:
            cursor.execute("SELECT * FROM metrics")
            columns = [description[0] for description in (cursor.description or [])]
            metrics = cursor.fetchall()
    finally:
        if db_conn is not None:
            try:
                db_conn.close()
            except Exception:
                pass

    result = [{c: m[i] for i, c in enumerate(columns)} for m in (metrics or [])]
    for r in result:
        r["readings_time"] = _to_float_timestamp(r.get("readings_time"))
        r["metrics_dict"] = {
            k: float(v) for k, v in json.loads(r["metrics_dict"]).items()
        }

    most_recents = {}
    for r in result:
        host = r["hostname"]
        if host not in most_recents:
            most_recents[host] = r
        elif r["readings_time"] > most_recents[host]["readings_time"]:
            most_recents[host] = r

    return {"history": result, "most_recents": most_recents}