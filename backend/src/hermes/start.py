import atexit
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
import os
import sys
from time import time

from fastapi import Depends, FastAPI, HTTPException, Security
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.security.api_key import APIKeyHeader
from starlette import status

import db

from rendering import render_main_log_html2 as render_main_log_html3
from monitors.clusters_monitor import start_clusters_monitor

from routers import (
    get_endpoints,
    post_endpoints,
    emergency_post_endpoints,
    emergency_get_endpoints,
)

API_KEY_NAME = "X-Hermes-API-Key"
api_key_header = APIKeyHeader(name=API_KEY_NAME, auto_error=False)
HERMES_API_KEY = os.environ.get("HERMES_API_KEY")


async def get_api_key(api_key_header: str = Security(api_key_header)):
    if api_key_header and api_key_header == HERMES_API_KEY:
        return api_key_header
    else:
        key_val = api_key_header or ""
        key_start = key_val[:5]
        key_end = key_val[-5:]
        print(
            f"Tentativa de acesso não autorizado: {key_start}...{key_end}",
            file=sys.stderr,
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="Acesso não autorizado."
        )


# Pré-validação de conectividade ao MariaDB antes de iniciar a aplicação
if os.environ["HERMES_API_KEY"] != "dummy_key":
    try:
        with db.get_db_connection() as _pre_conn:
            with _pre_conn.cursor() as _cur:
                _cur.execute("SELECT 1")
                _cur.fetchone()
        print("DB Pre Initialization success (MariaDB)!")
    except Exception as err:
        print("Exception before startup", file=sys.stderr)
        print(err, file=sys.stderr)
        sys.exit(1)


def parse_triton_hosts():
    triton_hosts = []
    vllm_hosts = []
    flask_hosts = []
    for key, value in os.environ.items():
        if "TRITON_SERVER_" in key and not ("TIMEOUT_SECS" in key):
            if "_URL_" in key:
                servertype = key.split("_URL_")[1]
            else:
                servertype = "ASR"
            hostname = value.split(":")[0]
            triton_hosts.append({"hostname": hostname, "servertype": servertype})
        if "_VLLM_" in key:
            key_parts = key.split("_VLLM_")
            inf_type_name = key_parts[0]
            info_name = key_parts[1]
            if info_name == "HOST":
                hostname = value
                vllm_hosts.append(
                    {
                        "hostname": hostname,
                        "servertype": inf_type_name.upper(),
                    }
                )
        if "FLASK" in key:
            key_parts = key.split("_FLASK_")
            inf_type_name = key_parts[0]
            info_name = key_parts[1]
            if info_name == "SERVER_IP":
                hostname = value
                flask_hosts.append(
                    {
                        "hostname": hostname,
                        "servertype": inf_type_name.upper(),
                    }
                )
    return triton_hosts, vllm_hosts, flask_hosts


def _stop_monitor_process(proc, sig, name: str, timeout: float = 5.0):
    if sig is not None:
        try:
            sig.value = 1
        except Exception as err:
            print(f"Error setting stop signal for {name}: {err}", file=sys.stderr)
    if proc is not None:
        try:
            if proc.is_alive():
                print(f"Stopping {name}...")
                proc.join(timeout=timeout)
            if proc.is_alive():
                print(
                    f"{name} did not exit within {timeout}s, terminating...",
                    file=sys.stderr,
                )
                proc.terminate()
                proc.join(timeout=2.0)
            if proc.is_alive():
                print(
                    f"{name} still alive after terminate, killing...",
                    file=sys.stderr,
                )
                proc.kill()
                proc.join(timeout=1.0)
        except Exception as err:
            print(f"Error stopping {name}: {err}", file=sys.stderr)


@asynccontextmanager
async def lifespan(app: FastAPI):
    triton_monitor = None
    triton_monitor_process = None
    triton_stop_signal = None

    def _cleanup_all_monitors():
        _stop_monitor_process(
            triton_monitor_process, triton_stop_signal, "Clusters Monitor"
        )

    atexit.register(_cleanup_all_monitors)

    try:
        with db.db_transaction() as db_conn:
            with db_conn.cursor() as cursor:
                cursor.execute("TRUNCATE TABLE metrics")
        print("Metrics table cleared!")

        print("Starting Clusters Monitor")
        triton_hosts, vllm_hosts, flask_hosts = parse_triton_hosts()
        for host in triton_hosts:
            print("\tTRITON", host)
        for host in vllm_hosts:
            print("\tvLLM", host)
        for host in flask_hosts:
            print("\tFLASK", host)
        triton_monitor, triton_monitor_process, triton_stop_signal = (
            start_clusters_monitor(triton_hosts, vllm_hosts, flask_hosts, 8002)
        )

        print("Initialization success!")
    except Exception as err:
        print("Error at startup", file=sys.stderr)
        print(err, file=sys.stderr)
        _cleanup_all_monitors()
        sys.exit(1)

    try:
        yield
    finally:
        _cleanup_all_monitors()
        atexit.unregister(_cleanup_all_monitors)
        print("Exiting FASTAPI Lifespan")


try:
    app = FastAPI(lifespan=lifespan, dependencies=[Depends(get_api_key)])
    app.include_router(get_endpoints.router)
    app.include_router(post_endpoints.router)
    app.include_router(emergency_post_endpoints.router)
    app.include_router(emergency_get_endpoints.router)
    print("App Initialization success!")
except Exception as err:
    print("Exception before startup", file=sys.stderr)
    print(err, file=sys.stderr)
    sys.exit(1)


@app.get("/", response_class=HTMLResponse)
def read_root():
    with db.get_db_connection() as db_conn:
        with db_conn.cursor() as cursor:
            cursor.execute("SELECT * FROM emergencies")
            emergency_rows = cursor.fetchall()
            emergency_columns = [
                desc[0] for desc in (cursor.description or [])
            ]

            cursor.execute("SELECT * FROM emergency_transcripts")
            transcript_rows = cursor.fetchall()
            transcript_columns = [
                desc[0] for desc in (cursor.description or [])
            ]

            cursor.execute("SELECT * FROM emergency_audios")
            audio_rows = cursor.fetchall()
            audio_columns = [
                desc[0] for desc in (cursor.description or [])
            ]

    log_html = render_main_log_html3(
        emergency_columns,
        transcript_columns,
        emergency_rows,
        transcript_rows,
        audio_columns,
        audio_rows,
    )
    return log_html


@app.get("/status", response_class=JSONResponse)
def get_status(last_hours: float = 24) -> dict:
    """
    Get general backend status and activity counts for the last N hours.
    """
    cutoff_ts = time() - (last_hours * 3600)
    cutoff_dt = datetime.now() - timedelta(hours=last_hours)

    with db.get_db_connection() as db_conn:
        with db_conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT COUNT(*) FROM emergencies
                WHERE end_time IS NULL
                  AND start_time >= %s
                """,
                (cutoff_dt,),
            )
            open_calls = cursor.fetchone()[0]

            cursor.execute(
                """
                SELECT COUNT(*) FROM emergencies
                WHERE end_time IS NOT NULL
                  AND start_time >= %s
                """,
                (cutoff_dt,),
            )
            closed_calls = cursor.fetchone()[0]

            cursor.execute(
                """
                SELECT COUNT(*) FROM emergency_audios
                WHERE start_time >= %s
                """,
                (cutoff_dt,),
            )
            audios_received = cursor.fetchone()[0]

            cursor.execute(
                """
                SELECT COUNT(*) FROM emergency_transcripts
                WHERE horario_de_transcricao >= %s
                """,
                (cutoff_ts,),
            )
            transcriptions_done = cursor.fetchone()[0]

            cursor.execute(
                """
                SELECT COUNT(*) FROM resultados_inferencia
                WHERE horario_fim >= %s
                """,
                (cutoff_ts,),
            )
            inferences_done = cursor.fetchone()[0]

    return {
        "open_calls": open_calls,
        "closed_calls": closed_calls,
        "audios_received": audios_received,
        "transcriptions_done": transcriptions_done,
        "inferences_done": inferences_done,
    }