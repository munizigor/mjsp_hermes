import json
import multiprocessing as mp
import os
import sys
import time

from monitors.asterisk_monitor_dependent_by_id import (
    ALLOW_MONO_CHANNEL,
    AsteriskMonitor,
    CallMonitor
)
from db import connect_mariadb_with_backoff


class NetworkJSONReader:
    """Reads file-based JSON messages atomically using the new/ -> cur/ pattern."""

    def __init__(self, shared_dir: str):
        self.shared_dir = os.path.abspath(shared_dir)
        self.new_dir = os.path.join(self.shared_dir, "new")
        self.cur_dir = os.path.join(self.shared_dir, "cur")

        os.makedirs(self.new_dir, exist_ok=True)
        os.makedirs(self.cur_dir, exist_ok=True)

    def fetch_pending(self):
        claimed_messages = []
        try:
            with os.scandir(self.new_dir) as entries:
                for entry in entries:
                    if entry.is_file() and entry.name.endswith(".json"):
                        new_path = entry.path
                        cur_path = os.path.join(self.cur_dir, entry.name)
                        try:
                            os.replace(new_path, cur_path)
                            with open(cur_path, "r", encoding="utf-8") as f:
                                payload = json.load(f)
                            claimed_messages.append((entry.name, payload))
                        except Exception:
                            continue
        except FileNotFoundError:
            pass
        if len(claimed_messages) > 0:
            claimed_messages.sort(key=lambda x: (x[1].get("unix_timestamp", 0.0), x[0]))
        return claimed_messages

    def acknowledge(self, msg_id: str):
        cur_path = os.path.join(self.cur_dir, msg_id)
        try:
            if os.path.exists(cur_path):
                os.unlink(cur_path)
        except OSError:
            pass


class FilesystemEventDrivenAsteriskMonitor(AsteriskMonitor):
    """
    Inherits from AsteriskMonitor (which waits for calls to exist in MariaDB
    via open emergencies) and adds filesystem-based event processing to
    start and end those calls.
    """

    def __init__(
        self, directory, events_dir=None, poll_interval_ms=3000, file_stable_seconds=0.4
    ):
        super().__init__(
            directory=directory,
            poll_interval_ms=poll_interval_ms,
            file_stable_seconds=file_stable_seconds,
        )
        self.events_dir = events_dir or os.path.join(directory, "events")
        self.json_reader = NetworkJSONReader(self.events_dir)
        print("Filesystem Event-Driven Asterisk Monitor created!", file=sys.stderr)

    def start_call_event(self, params, db_conn):
        source_number = params.get("source_number")
        destination_number = params.get("destination_number")
        asterisk_id = params.get("asterisk_id")

        if (
            source_number
            and destination_number
            and str(source_number).isdigit()
            and str(destination_number).isdigit()
            and asterisk_id
        ):
            try:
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
                        (str(source_number), str(destination_number), str(asterisk_id)),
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
                            str(source_number),
                            str(destination_number),
                        ),
                    )
                db_conn.commit()
                print(
                    f"[FILE_EVENT] Nova emergencia entre numeros {source_number} {destination_number} (ID: {new_emergency_id})",
                    file=sys.stderr,
                )
            except Exception:
                db_conn.rollback()
                raise
        else:
            print(
                f"[FILE_EVENT ERROR] /start_call_asterisk/ com números inválidos: {params}",
                file=sys.stderr,
            )

    def end_call_event(self, params, db_conn):
        source_number = params.get("source_number")
        destination_number = params.get("destination_number")
        if source_number and destination_number:
            try:
                with db_conn.cursor() as cursor:
                    cursor.execute(
                        """
                        UPDATE emergencies
                        SET end_time = CURRENT_TIMESTAMP(6), current_status = 2
                        WHERE end_time IS NULL
                            AND source_phone_number = %s
                            AND destination_phone_number = %s
                        """,
                        (str(source_number), str(destination_number)),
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
                        ("END", str(source_number), str(destination_number)),
                    )
                db_conn.commit()
                print(
                    f"[FILE_EVENT] Emergency ended {source_number} {destination_number}",
                    file=sys.stderr,
                )
            except Exception:
                db_conn.rollback()
                raise

    def change_destination_number_event(self, params, db_conn):
        asterisk_id = params.get("asterisk_id")
        new_destination_number = params.get("new_destination_number")
        if asterisk_id and new_destination_number:
            try:
                with db_conn.cursor() as cursor:
                    cursor.execute(
                        """
                        SELECT id, source_phone_number, destination_phone_number
                        FROM emergencies
                        WHERE asterisk_id = %s AND end_time IS NULL
                        """,
                        (str(asterisk_id),),
                    )
                    query_results = cursor.fetchall()

                    if query_results:
                        emergencies = [
                            {
                                "id": row[0],
                                "source_phone_number": row[1],
                                "destination_phone_number": row[2],
                            }
                            for row in query_results
                        ]

                        emergencia = emergencies[0]
                        source_number = emergencia["source_phone_number"]
                        old_destination_number = emergencia["destination_phone_number"]

                        cursor.execute(
                            """
                            UPDATE emergencies
                            SET destination_phone_number = %s
                            WHERE end_time IS NULL
                                AND asterisk_id = %s
                            """,
                            (str(new_destination_number), str(asterisk_id)),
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
                                str(new_destination_number),
                                data,
                            ),
                        )
                        db_conn.commit()
                        print(
                            f"[FILE_EVENT] Emergency destination number changed: {old_destination_number} -> {new_destination_number}",
                            file=sys.stderr,
                        )
                    else:
                        print(
                            f"[FILE_EVENT] Emergency not found: {params}",
                            file=sys.stderr,
                        )
            except Exception:
                db_conn.rollback()
                raise
        else:
            print(
                f"[FILE_EVENT ERROR] /change_destination_number/ com números inválidos: {params}",
                file=sys.stderr,
            )

    def end_call_asterisk_event(self, params, db_conn):
        asterisk_id = params.get("asterisk_id")
        if asterisk_id:
            try:
                with db_conn.cursor() as cursor:
                    cols = ["source_phone_number", "destination_phone_number", "id"]
                    cursor.execute(
                        f"""
                        SELECT {", ".join(cols)}
                        FROM emergencies
                        WHERE asterisk_id = %s AND end_time IS NULL
                        """,
                        (str(asterisk_id),),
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
                        id_emergencia = emergencia["id"]

                        cursor.execute(
                            """
                            UPDATE emergencies
                            SET end_time = CURRENT_TIMESTAMP(6), current_status = 2
                            WHERE end_time IS NULL
                                AND asterisk_id = %s
                            """,
                            (str(asterisk_id),),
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
                                id_emergencia,
                                "END",
                                str(source_number),
                                str(destination_number),
                                "Chamada encerrada pelo sistema.",
                            ),
                        )
                        db_conn.commit()
                        print(
                            f"[FILE_EVENT] Emergency ended: {source_number} -> {destination_number}",
                            file=sys.stderr,
                        )
                    else:
                        print(
                            f"[FILE_EVENT] Emergency not found: {params}",
                            file=sys.stderr,
                        )
            except Exception:
                db_conn.rollback()
                raise
        else:
            print(
                f"[FILE_EVENT ERROR] /end_call_asterisk/ com parâmetros inválidos: {params}",
                file=sys.stderr,
            )

    def process_incoming_events(self, db_conn):
        """Processes file-based start/end call control events matching endpoint behaviors."""
        messages = self.json_reader.fetch_pending()
        for msg_id, payload in messages:
            endpoint = payload.get("endpoint")
            params = payload.get("params", {})

            try:
                if endpoint == "/start_call_asterisk/":
                    self.start_call_event(params, db_conn)
                elif endpoint == "/end_call_by_number/":
                    self.end_call_event(params, db_conn)
                elif endpoint == "/end_call_asterisk/":
                    self.end_call_asterisk_event(params, db_conn)
                elif endpoint == "/change_destination_number/":
                    self.change_destination_number_event(params, db_conn)

                self.json_reader.acknowledge(msg_id)
            except Exception as e:
                print(
                    f"[FILE_EVENT ERROR] Falha ao processar evento {endpoint}: {e}",
                    file=sys.stderr,
                )

    def monitor_recordings(self):
        """Main polling loop extending the dependent monitor behavior with filesystem events."""
        while self.stop_signal.value == 0:
            operations_start = time.time()
            db_conn = None
            try:
                db_conn = connect_mariadb_with_backoff()

                # 1. Process control events from filesystem first
                self.process_incoming_events(db_conn)

                # 2. List open calls from MariaDB & load audios
                #self.list_calls(db_conn)
                self.list_calls()
                for em_id, call in self.calls.items():
                    try:
                        call.load_audios()
                    except Exception as e:
                        print(
                            f"Error loading audios for call {em_id}: {e}",
                            file=sys.stderr,
                        )
                        continue
            except Exception as e:
                print(
                    f"[FS_MONITOR ERROR] Falha no ciclo de polling/conexão MariaDB: {e}",
                    file=sys.stderr,
                )
            finally:
                if db_conn is not None:
                    try:
                        db_conn.close()
                    except Exception:
                        pass

            operations_duration = time.time() - operations_start
            time_left = self.poll_interval_ms - operations_duration * 1000
            if time_left > 0:
                time.sleep(time_left / 1000.0)
        print("Filesystem Event-Driven Monitor stopping...", file=sys.stderr)


def start_asterisk_monitor(recordings_dir: str, events_dir=None):
    events_dir = events_dir or os.path.join(recordings_dir, "events")
    monitor = FilesystemEventDrivenAsteriskMonitor(
        recordings_dir, events_dir=events_dir
    )
    stop_signal = monitor.stop_signal

    target_method = (
        monitor.monitor_loop
        if hasattr(monitor, "monitor_loop")
        else monitor.monitor_recordings
    )

    monitor_process = mp.Process(target=target_method)
    monitor_process.start()
    print("Filesystem Event-Driven Monitor process started!", file=sys.stderr)

    return monitor, monitor_process, stop_signal