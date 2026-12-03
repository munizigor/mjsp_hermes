from datetime import datetime

from fastapi import APIRouter
from fastapi.responses import JSONResponse

import db

router = APIRouter()


def _sort_key_timestamp(val) -> float:
    if isinstance(val, datetime):
        return val.timestamp()
    if isinstance(val, (int, float)):
        return float(val)
    return 0.0


@router.get("/list_emergencies", response_class=JSONResponse)
def list_emergencies(is_open: bool = None) -> dict:
    """
    List all emergency sessions.
    """
    cols = [
        "id",
        "start_time",
        "end_time",
        "current_status",
        "asterisk_id",
        "operator_unique_code",
        "source_phone_number",
        "destination_phone_number",
    ]
    if is_open:
        filter_str = "WHERE end_time IS NULL"
    elif is_open is None:
        filter_str = ""
    else:
        filter_str = "WHERE end_time IS NOT NULL"

    with db.get_db_connection() as db_conn:
        with db_conn.cursor() as cursor:
            cursor.execute(
                f"""
                SELECT {', '.join(cols)}
                FROM emergencies
                {filter_str}
                """
            )
            query_results = cursor.fetchall()

    if query_results is not None:
        emergencies_list = [
            {cols[n]: row[n] for n in range(len(cols))} for row in query_results
        ]
    else:
        emergencies_list = []

    emergencies_list.sort(key=lambda e: _sort_key_timestamp(e.get("start_time")), reverse=True)
    return {"emergencies": emergencies_list}


@router.get("/get_emergency/", response_class=JSONResponse)
def get_emergency(id_emergencia: int) -> dict:
    """
    List an emergency session.
    """
    cols = [
        "id",
        "start_time",
        "end_time",
        "asterisk_id",
        "current_status",
        "operator_unique_code",
        "source_phone_number",
        "destination_phone_number",
    ]

    with db.get_db_connection() as db_conn:
        with db_conn.cursor() as cursor:
            cursor.execute(
                f"""
                SELECT {', '.join(cols)}
                FROM emergencies
                WHERE id = %s
                """,
                (id_emergencia,),
            )
            query_results = cursor.fetchall()

    if query_results:
        emergency = {cols[n]: query_results[0][n] for n in range(len(cols))}
        print("Emergency found:", emergency)
        return {"emergency": emergency}
    else:
        print("Emergency not found:", id_emergencia)
        return {"emergency": None}


@router.get("/processing_finished/", response_class=JSONResponse)
def processing_finished(id_emergencia: int) -> dict:
    """
    Check if the processing of the emergency has finished.
    """
    print("Status de", id_emergencia)
    with db.get_db_connection() as db_conn:
        with db_conn.cursor() as cursor:
            # Verifica se todos os áudios de uma emergência específica estão transcritos
            query = """
                SELECT
                    CASE
                        WHEN COUNT(*) = 0 THEN 'Todos os áudios transcritos'
                        ELSE 'Áudios pendentes de transcrição'
                    END AS status
                FROM
                    emergency_audios
                WHERE
                    id_emergencia = %s AND transcription_status != 2
            """
            cursor.execute(query, (id_emergencia,))
            status_audios = cursor.fetchone()[0]
            print(status_audios)
            audios_transcritos = status_audios == "Todos os áudios transcritos"

            if not audios_transcritos:
                return {
                    "terminado": False,
                    "descricao": "Áudios pendentes de transcrição",
                }

            # Obtém o horario_de_transcricao mais recente para um id_emergencia específico
            query = """
                SELECT
                    MAX(horario_de_transcricao) AS horario_de_transcricao_mais_recente
                FROM
                    emergency_transcripts
                WHERE
                    id_emergencia = %s
            """
            cursor.execute(query, (id_emergencia,))
            transcricao_mais_recente = cursor.fetchone()[0]
            print(transcricao_mais_recente)
            if transcricao_mais_recente is None:
                return {"terminado": False, "descricao": "Sem transcrições feitas"}
            transcricao_mais_recente = int(transcricao_mais_recente)

            # Obtém o horario_contexto mais recente para natureza_decisiva
            query = """
                SELECT
                    MAX(horario_contexto) AS ultimo_contexto_processado
                FROM
                    resultados_inferencia
                WHERE
                    id_emergencia = %s
                    AND tipo_de_inferencia = 'natureza_decisiva'
            """
            cursor.execute(query, (id_emergencia,))
            ultimo_contexto_processado = cursor.fetchone()[0]
            print(ultimo_contexto_processado)
            if ultimo_contexto_processado is None:
                return {
                    "terminado": False,
                    "descricao": "Sem natureza_decisiva criada",
                }
            ultimo_contexto_processado = int(ultimo_contexto_processado)

    diff = transcricao_mais_recente - ultimo_contexto_processado
    if diff > 1:
        return {
            "terminado": False,
            "delay": diff,
            "descricao": "Transcrição mais recente que último contexto interpretado",
            "ultima_transcricao": transcricao_mais_recente,
            "ultima_natureza_decisiva": ultimo_contexto_processado,
        }
    else:
        return {
            "terminado": True,
            "delay": diff,
            "descricao": "Interpretação decisiva de transcrição mais recente",
            "ultima_transcricao": transcricao_mais_recente,
            "ultima_natureza_decisiva": ultimo_contexto_processado,
        }