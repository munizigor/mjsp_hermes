from datetime import datetime
import multiprocessing as mp
import os
import queue
import sys
import tempfile
from time import sleep, time

from pydub import AudioSegment

import db
from runners.asr_utils import env_vals
from runners.worker_selector import select_worker


def _to_datetime_or_none(value):
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value)
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            return None
    return None


def _to_timestamp_float(value) -> float:
    if isinstance(value, datetime):
        return value.timestamp()
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value).timestamp()
        except ValueError:
            return time()
    return time()


def worker_sequence_workload(audio_queue):
    # Reset any items that were left marked as "processing"
    try:
        with db.db_transaction() as db_conn:
            with db_conn.cursor() as cursor:
                cursor.execute(
                    """
                    UPDATE emergency_audios
                    SET transcription_status = 0
                    WHERE transcription_status = 1
                    """
                )
        print("worker_sequence_workload: reset transcription_status 1 -> 0")
    except Exception as err:
        print(
            "worker_sequence_workload: Error resetting transcription_status:",
            err,
            file=sys.stderr,
        )

    # Dictionary to hold buffers per emergency
    # Format: { (id_emergencia, channel): {"audios": [], "duration": 0.0, "first_added": timestamp, ...} }
    buffers = {}

    # Dictionary with temp files created and their creation times
    temp_files = {}

    last_buffer_print_time = time()
    buffer_print_interval = 10

    while True:
        for temp_path in list(temp_files.keys()):
            if os.path.exists(temp_path):
                age = time() - temp_files[temp_path]
                if age > 30 * 60:
                    try:
                        os.remove(temp_path)
                    except Exception:
                        pass
                    del temp_files[temp_path]
            else:
                del temp_files[temp_path]

        try:
            with db.db_transaction() as db_conn:
                with db_conn.cursor() as cursor:
                    cursor.execute(
                        """
                        SELECT id, id_emergencia, start_time, sampling_rate, audio_path, channel
                        FROM emergency_audios
                        WHERE transcription_status = 0
                        ORDER BY start_time ASC
                        LIMIT 20
                        FOR UPDATE
                        """
                    )
                    pending_audios = cursor.fetchall()

                    if pending_audios:
                        audio_ids_to_claim = [row[0] for row in pending_audios]
                        placeholders = ", ".join(["%s"] * len(audio_ids_to_claim))
                        cursor.execute(
                            f"""
                            UPDATE emergency_audios
                            SET transcription_status = 1
                            WHERE id IN ({placeholders})
                            """,
                            tuple(audio_ids_to_claim),
                        )

                    for row in pending_audios:
                        (
                            audio_id,
                            id_emergencia,
                            start_time,
                            sampling_rate,
                            audio_path,
                            channel,
                        ) = row

                        buffer_key = (id_emergencia, channel)
                        if buffer_key not in buffers:
                            buffers[buffer_key] = {
                                "audios": [],
                                "duration": 0.0,
                                "first_added": time(),
                                "id_emergencia": id_emergencia,
                                "channel": channel,
                            }

                        try:
                            segment = AudioSegment.from_file(audio_path)
                            duration = segment.duration_seconds
                        except Exception as e:
                            print(f"Error loading {audio_path}: {e}", file=sys.stderr)
                            cursor.execute(
                                """
                                UPDATE emergency_audios
                                SET transcription_status = 0
                                WHERE id = %s
                                """,
                                (audio_id,),
                            )
                            continue

                        buffers[buffer_key]["audios"].append(
                            {
                                "id": audio_id,
                                "start_time": start_time,
                                "added_at": time(),
                                "sampling_rate": sampling_rate,
                                "audio_path": audio_path,
                                "segment": segment,
                                "duration": duration,
                            }
                        )
                        buffers[buffer_key]["duration"] += duration

            # Check all buffers to see if they meet dispatch conditions
            now = time()
            max_wait = 10.0
            min_duration = 7.0
            max_duration = 29.9
            buffer_keys = list(buffers.keys())

            for buffer_key in buffer_keys:
                buf = buffers[buffer_key]
                id_emergencia, channel = buffer_key
                if (
                    buf["duration"] >= min_duration
                    or (now - buf["first_added"]) > max_wait
                ):
                    if not buf["audios"]:
                        del buffers[buffer_key]
                        continue

                    buf["audios"].sort(key=lambda x: _to_timestamp_float(x["start_time"]))

                    combined_audio = AudioSegment.empty()
                    audio_ids = []
                    current_dur = 0.0

                    for item in buf["audios"]:
                        if (
                            current_dur + item["duration"] > max_duration
                            and len(audio_ids) > 0
                        ):
                            break

                        combined_audio += item["segment"]
                        audio_ids.append(item["id"])
                        current_dur += item["duration"]

                    if len(audio_ids) == 1:
                        packed_audio = next(
                            item for item in buf["audios"] if item["id"] == audio_ids[0]
                        )
                        temp_path = packed_audio["audio_path"]
                    else:
                        temp_fd, temp_path = tempfile.mkstemp(suffix=".temp_concat.wav")
                        os.close(temp_fd)
                        combined_audio.export(temp_path, format="wav")
                        temp_files[temp_path] = time()

                    first_packed_audio = next(
                        item for item in buf["audios"] if item["id"] == audio_ids[0]
                    )
                    start_time = first_packed_audio["start_time"]
                    sampling_rate = first_packed_audio["sampling_rate"]

                    new_task = (
                        audio_ids,
                        id_emergencia,
                        start_time,
                        sampling_rate,
                        temp_path,
                        channel,
                    )
                    print("Enfileirando batch:", temp_path, "IDs:", audio_ids)

                    audio_queue.put(new_task)

                    remaining_buffer = [
                        item for item in buf["audios"] if item["id"] not in audio_ids
                    ]
                    if len(remaining_buffer) > 0:
                        buffers[buffer_key] = {
                            "audios": remaining_buffer,
                            "duration": sum(r["duration"] for r in remaining_buffer),
                            "first_added": min(r["added_at"] for r in remaining_buffer),
                            "id_emergencia": id_emergencia,
                            "channel": channel,
                        }
                    else:
                        del buffers[buffer_key]

            if time() - last_buffer_print_time > buffer_print_interval:
                last_buffer_print_time = time()

        except Exception as err:
            print(f"[ASR_DB] DB error in sequencer: {err}", file=sys.stderr)
            sleep(1)

        sleep(0.05)


def worker_save_everything(result_queue):
    while True:
        try:
            to_save = result_queue.get(timeout=0.1)
        except queue.Empty:
            to_save = None

        if to_save is not None:
            if isinstance(to_save, dict):
                audio_ids = to_save["audio_id"]
                id_emergencia = to_save["id_emergencia"]

                if not isinstance(audio_ids, list):
                    audio_ids = [audio_ids]

                try:
                    with db.db_transaction() as db_conn:
                        with db_conn.cursor() as cursor:
                            if "error" not in to_save:
                                transcript = to_save["part"]
                                first_audio_id = audio_ids[0]
                                start_time_dt = _to_datetime_or_none(
                                    to_save.get("start_time")
                                )

                                insert_str = """
                                    INSERT INTO emergency_transcripts (
                                        id_emergencia,
                                        audio_id,
                                        part,
                                        start_time,
                                        horario_de_transcricao,
                                        is_analyzed,
                                        transcription_seconds,
                                        transcription_model,
                                        actor
                                    )
                                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                                """
                                cursor.execute(
                                    insert_str,
                                    (
                                        id_emergencia,
                                        first_audio_id,
                                        transcript,
                                        start_time_dt,
                                        float(time()),
                                        0,
                                        float(to_save["transcription_seconds"]),
                                        to_save["transcription_model"],
                                        to_save["actor"],
                                    ),
                                )

                                for aid in audio_ids:
                                    cursor.execute(
                                        """
                                        UPDATE emergency_audios
                                        SET transcription_status = 2
                                        WHERE id = %s
                                        """,
                                        (aid,),
                                    )
                            else:
                                for aid in audio_ids:
                                    cursor.execute(
                                        """
                                        UPDATE emergency_audios
                                        SET transcription_status = 0
                                        WHERE id = %s
                                        """,
                                        (aid,),
                                    )

                    try:
                        if "audio_path" in to_save and os.path.exists(
                            to_save["audio_path"]
                        ):
                            if "temp_concat" in to_save["audio_path"]:
                                os.remove(to_save["audio_path"])
                    except Exception as e:
                        print(f"Temp file cleanup failed: {e}", file=sys.stderr)

                except Exception as err:
                    print(
                        f"[ASR_DB] DB error in saver: {err}", file=sys.stderr
                    )
                    # Re-enfileira para não perder o resultado
                    result_queue.put(to_save)
                    sleep(1)
            else:
                print("worker_save_everything: Unknown format to save")
        sleep(0.025)


class AsrRunner:
    def __init__(
        self,
        whisper_mname: str,
        n_asr_workers: int = 1,
        hardware_config: str = "cuda",
        language: str = "pt",
        n_cpus: int = 6,
    ):
        transcript_queue = mp.Queue()
        result_queue = mp.Queue()
        workers = []
        worker_func = select_worker(hardware_config)

        for _ in range(n_asr_workers):
            print("AsrRunner: creating processes")
            p = mp.Process(
                target=worker_func,
                args=(
                    whisper_mname,
                    transcript_queue,
                    result_queue,
                    hardware_config,
                    language,
                    n_cpus,
                ),
            )
            workers.append(p)

        sequencer_worker = mp.Process(
            target=worker_sequence_workload, args=(transcript_queue,)
        )
        saver_worker = mp.Process(target=worker_save_everything, args=(result_queue,))

        try:
            for p in workers:
                p.daemon = True
            sequencer_worker.daemon = True
            saver_worker.daemon = True
        except Exception as err:
            print(err)
            print("Failed to set future processes as daemons")

        print("AsrRunner: starting process")
        for p in workers:
            p.start()
        sequencer_worker.start()
        saver_worker.start()

        print("AsrRunner: started process")


if __name__ == "__main__":
    from runners.azure import call_azure_fast

    audio_path = sys.argv[1]
    resp = call_azure_fast(audio_path)
    print(resp)