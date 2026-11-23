import json
import os
import random
import sys
import time

from fastapi import APIRouter
from fastapi.responses import JSONResponse
import pymysql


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
                f"[HERMES_POST_ROUTER_DB] MariaDB indisponível (tentativa {attempt}/{max_attempts}): {exc}. "
                f"Nova tentativa em {sleep_time:.2f}s...",
                file=sys.stderr,
            )
            time.sleep(sleep_time)

    assert last_exc is not None
    raise last_exc


router = APIRouter()


# Call starters

@router.post("/start_call/", response_class=JSONResponse)
def start_call(
    source_number: str,
    destination_number: str,
) -> dict:
    """
    Start a new call, not associated with an ID from a VOIP provider.
    """
    if source_number.isdigit() and destination_number.isdigit():
        db_conn = None
        try:
            db_conn = _connect_mariadb_with_backoff()
            with db_conn.cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO emergencies (source_phone_number, destination_phone_number)
                    VALUES (%s, %s)
                    """,
                    (source_number, destination_number),
                )
                new_emergency_id = cursor.lastrowid

                cursor.execute(
                    """
                    INSERT INTO call_logs (
                        id_emergencia,
                        event_type,
                        source_phone_number,
                        destination_phone_number
                    )
                    VALUES (%s, %s, %s, %s)
                    """,
                    (
                        new_emergency_id,
                        "START",
                        source_number,
                        destination_number,
                    ),
                )
            db_conn.commit()
        except Exception:
            if db_conn is not None:
                try:
                    db_conn.rollback()
                except Exception:
                    pass
            raise
        finally:
            if db_conn is not None:
                try:
                    db_conn.close()
                except Exception:
                    pass

        print("Nova emergencia entre numeros", source_number, destination_number)
        return {"new_emergency_id": new_emergency_id}
    else:
        return {
            "new_emergency_id": None,
            "error": "non-digits at source or destination number",
        }


@router.post("/start_call_asterisk/", response_class=JSONResponse)
def start_call_asterisk(
    source_number: str, destination_number: str, asterisk_id: str
) -> dict:
    """
    Start a new call, associated with an ID from a VOIP provider.
    """
    if source_number.isdigit() and destination_number.isdigit():
        db_conn = None
        try:
            db_conn = _connect_mariadb_with_backoff()
            with db_conn.cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO emergencies (
                        source_phone_number,
                        destination_phone_number,
                        asterisk_id
                    )
                    VALUES (%s, %s, %s)
                    """,
                    (source_number, destination_number, asterisk_id),
                )
                new_emergency_id = cursor.lastrowid

                cursor.execute(
                    """
                    INSERT INTO call_logs (
                        id_emergencia,
                        event_type,
                        source_phone_number,
                        destination_phone_number
                    )
                    VALUES (%s, %s, %s, %s)
                    """,
                    (
                        new_emergency_id,
                        "START",
                        source_number,
                        destination_number,
                    ),
                )
            db_conn.commit()
        except Exception:
            if db_conn is not None:
                try:
                    db_conn.rollback()
                except Exception:
                    pass
            raise
        finally:
            if db_conn is not None:
                try:
                    db_conn.close()
                except Exception:
                    pass

        print("Nova emergencia entre numeros", source_number, destination_number)
        return {"new_emergency_id": new_emergency_id}
    else:
        return {
            "new_emergency_id": None,
            "error": "non-digits at source or destination number",
        }


@router.post("/start_call_for_operator/", response_class=JSONResponse)
def start_call_for_operator(operator_unique_code: str) -> dict:
    """
    Start a new call session for an operator, without a specific source number.
    """
    db_conn = None
    try:
        db_conn = _connect_mariadb_with_backoff()
        with db_conn.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO emergencies (destination_phone_number, operator_unique_code)
                VALUES (%s, %s)
                """,
                (operator_unique_code, operator_unique_code),
            )
            new_emergency_id = cursor.lastrowid

            cursor.execute(
                """
                INSERT INTO call_logs (
                    id_emergencia,
                    event_type,
                    destination_phone_number
                )
                VALUES (%s, %s, %s)
                """,
                (
                    new_emergency_id,
                    "START",
                    operator_unique_code,
                ),
            )
        db_conn.commit()
        return {"new_emergency_id": new_emergency_id}
    except Exception as e:
        if db_conn is not None:
            try:
                db_conn.rollback()
            except Exception:
                pass
        print("Error starting call interpretation:", e)
        return {"new_emergency_id": None, "error": str(e)}
    finally:
        if db_conn is not None:
            try:
                db_conn.close()
            except Exception:
                pass


# Call status changers

@router.post("/set_as_answered/")
def set_as_answered_by_number(id_emergencia: int) -> str:
    """
    Set call as answered, based on id_emergencia.
    """
    db_conn = None
    try:
        db_conn = _connect_mariadb_with_backoff()
        with db_conn.cursor() as cursor:
            cursor.execute(
                """
                UPDATE emergencies
                SET current_status = 1
                WHERE id = %s
                """,
                (id_emergencia,),
            )

            cursor.execute(
                """
                INSERT INTO call_logs (id_emergencia, event_type)
                VALUES (%s, %s)
                """,
                (
                    id_emergencia,
                    "ANSWERED",
                ),
            )
        db_conn.commit()
    except Exception:
        if db_conn is not None:
            try:
                db_conn.rollback()
            except Exception:
                pass
        raise
    finally:
        if db_conn is not None:
            try:
                db_conn.close()
            except Exception:
                pass

    return f"Emergency with ID {id_emergencia} has been answered."


@router.post("/change_destination_number/")
def change_destination_number(asterisk_id: str, new_destination_number: str) -> str:
    """
    Change the destination phone number of a asterisk ID, to reflect new routing.
    Launches an event "TRANSFER" for this session.
    """
    db_conn = None
    try:
        db_conn = _connect_mariadb_with_backoff()
        with db_conn.cursor() as cursor:
            cols = ["id", "source_phone_number", "destination_phone_number"]
            cols_str = ", ".join(cols)
            cursor.execute(
                f"""
                SELECT {cols_str}
                FROM emergencies
                WHERE asterisk_id = %s AND end_time IS NULL
                """,
                (asterisk_id,),
            )
            query_results = cursor.fetchall()
            if query_results:
                emergencies = [
                    {cols[n]: row[n] for n in range(len(cols))}
                    for row in query_results
                ]

                emergencia = emergencies[0]
                source_number = emergencia["source_phone_number"]
                old_destination_number = emergencia["destination_phone_number"]

                cursor.execute(
                    """
                    UPDATE emergencies
                    SET destination_phone_number = %s
                    WHERE asterisk_id = %s AND end_time IS NULL
                    """,
                    (new_destination_number, asterisk_id),
                )

                data = json.dumps(
                    {"from": old_destination_number, "to": new_destination_number}
                )

                cursor.execute(
                    """
                    INSERT INTO call_logs (
                        id_emergencia,
                        event_type,
                        source_phone_number,
                        destination_phone_number,
                        event_data
                    )
                    VALUES (%s, %s, %s, %s, %s)
                    """,
                    (
                        emergencia["id"],
                        "TRANSFER",
                        source_number,
                        new_destination_number,
                        data,
                    ),
                )
        db_conn.commit()
    except Exception:
        if db_conn is not None:
            try:
                db_conn.rollback()
            except Exception:
                pass
        raise
    finally:
        if db_conn is not None:
            try:
                db_conn.close()
            except Exception:
                pass

    print("Destination number changed", asterisk_id, new_destination_number)

    return (
        f"Destination number for call with asterisk ID {asterisk_id} "
        f"has been changed to {new_destination_number}."
    )


# Call enders

@router.post("/end_call/")
def end_call(id_emergencia: int) -> str:
    """
    End the call interpretation session.
    """
    db_conn = None
    try:
        db_conn = _connect_mariadb_with_backoff()
        with db_conn.cursor() as cursor:
            cursor.execute(
                """
                UPDATE emergencies
                SET end_time = CURRENT_TIMESTAMP(6), current_status = 2
                WHERE id = %s
                """,
                (id_emergencia,),
            )

            cols = ["id", "source_phone_number", "destination_phone_number"]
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
                emergencies = [
                    {cols[n]: row[n] for n in range(len(cols))}
                    for row in query_results
                ]

                emergencia = emergencies[0]
                cursor.execute(
                    """
                    INSERT INTO call_logs (
                        id_emergencia,
                        event_type,
                        source_phone_number,
                        destination_phone_number
                    )
                    VALUES (%s, %s, %s, %s)
                    """,
                    (
                        id_emergencia,
                        "END",
                        emergencia["source_phone_number"],
                        emergencia["destination_phone_number"],
                    ),
                )
        db_conn.commit()
    except Exception:
        if db_conn is not None:
            try:
                db_conn.rollback()
            except Exception:
                pass
        raise
    finally:
        if db_conn is not None:
            try:
                db_conn.close()
            except Exception:
                pass

    return f"Call with ID {id_emergencia} has ended."


@router.post("/end_call_by_number/")
def end_call_by_number(source_number: str, destination_number: str) -> str:
    """
    End the last open call interpretation session, based on phone numbers.
    """
    db_conn = None
    try:
        db_conn = _connect_mariadb_with_backoff()
        with db_conn.cursor() as cursor:
            cursor.execute(
                """
                UPDATE emergencies
                SET end_time = CURRENT_TIMESTAMP(6), current_status = 2
                WHERE end_time IS NULL
                    AND source_phone_number = %s
                    AND destination_phone_number = %s
                """,
                (source_number, destination_number),
            )

            cursor.execute(
                """
                INSERT INTO call_logs (
                    event_type,
                    source_phone_number,
                    destination_phone_number
                )
                VALUES (%s, %s, %s)
                """,
                (
                    "END",
                    source_number,
                    destination_number,
                ),
            )
        db_conn.commit()
    except Exception:
        if db_conn is not None:
            try:
                db_conn.rollback()
            except Exception:
                pass
        raise
    finally:
        if db_conn is not None:
            try:
                db_conn.close()
            except Exception:
                pass

    print("Emergency ended", source_number, destination_number)

    return (
        f"Call with source number {source_number} and "
        f"destination number {destination_number} has ended."
    )


@router.post("/end_call_asterisk/")
def end_call_asterisk(asterisk_id: str) -> str:
    """
    End the last open call interpretation session, based on asterisk ID.
    """
    db_conn = None
    try:
        db_conn = _connect_mariadb_with_backoff()
        with db_conn.cursor() as cursor:
            cols = ["source_phone_number", "destination_phone_number"]
            cursor.execute(
                f"""
                SELECT {', '.join(cols)}
                FROM emergencies
                WHERE asterisk_id = %s AND end_time IS NULL
                """,
                (asterisk_id,),
            )
            query_results = cursor.fetchall()
            if query_results:
                emergencies = [
                    {cols[n]: row[n] for n in range(len(cols))}
                    for row in query_results
                ]

                emergencia = emergencies[0]
                source_number = emergencia["source_phone_number"]
                destination_number = emergencia["destination_phone_number"]

                cursor.execute(
                    """
                    UPDATE emergencies
                    SET end_time = CURRENT_TIMESTAMP(6), current_status = 2
                    WHERE end_time IS NULL
                        AND asterisk_id = %s
                    """,
                    (asterisk_id,),
                )

                cursor.execute(
                    """
                    INSERT INTO call_logs (
                        event_type,
                        source_phone_number,
                        destination_phone_number
                    )
                    VALUES (%s, %s, %s)
                    """,
                    (
                        "END",
                        source_number,
                        destination_number,
                    ),
                )
                db_conn.commit()
            else:
                return f"No open emergency found with asterisk ID {asterisk_id}"
    except Exception:
        if db_conn is not None:
            try:
                db_conn.rollback()
            except Exception:
                pass
        raise
    finally:
        if db_conn is not None:
            try:
                db_conn.close()
            except Exception:
                pass

    print("Emergency ended", source_number, destination_number)

    return (
        f"Call with source number {source_number} and "
        f"destination number {destination_number} has ended."
    )