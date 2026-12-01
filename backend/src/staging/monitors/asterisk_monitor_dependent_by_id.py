from datetime import datetime
from glob import glob
import multiprocessing as mp
import os
from shutil import copyfile
import sys
import time
from uuid import uuid1

import soundfile as sf

from db import db_transaction, fetch_all

ALLOW_MONO_CHANNEL = True
"""
Diretórios: /asterisk_recordings/1794926304.45-102-20251107-113825-1762549896.161-mix, 
    /asterisk_recordings/1794926304.45-102-20251107-113825-1762549896.161-solicitante,
    /asterisk_recordings/1794926304.45-102-20251107-113825-1762549896.161-atendente;
    /asterisk_recordings/{asterisk_id}-{caller}-{call_date}-{call_hour}-{call_timestamp}-{mix|solicitante|atendente};
Arquivos:
    1794926304.45-102-20251107-113825-1762549896.161-solicitante:
    segment_20251107-174619_0.wav  segment_20251107-174639_4.wav  segment_20251107-174712_8.wav
    segment_20251107-174629_1.wav  segment_20251107-174643_5.wav  segment_20251107-174714_9.wav
    segment_20251107-174635_2.wav  segment_20251107-174702_6.wav
    segment_20251107-174637_3.wav  segment_20251107-174704_7.wav

    /asterisk_recordings/{asterisk_id}-{caller}-{call_date}-{call_hour}-{call_timestamp}-{mix|solicitante|atendente}/segment_{call_date}-{seg_id}.wav
"""

"""
Este monitor do asterisk assume que as emergencias ja existem no banco de dados e apenas encontra seus diretórios com áudios.
Essas emergencias devem ter o id_emergencia e o asterisk_id, que equivale ao linkedid do asterisk.
"""


def get_audios_storage_base_dir() -> str:
    return (
        os.environ.get("AUDIO_STORAGE_DIR")
        or os.environ.get("AUDIOS_STORAGE_DIR")
        or "/app/audios"
    )


def is_file_ready(path: str, file_stable_seconds: float) -> bool:
    """Retorna True se o arquivo existe, tem tamanho maior que 0 e não foi modificado
    nos últimos file_stable_seconds segundos."""
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return False
    if st.st_size == 0:
        return False
    age = time.time() - st.st_mtime
    return age >= file_stable_seconds


class CallMonitor:
    def __init__(
        self,
        asterisk_dir,
        origem,
        destino,
        id_emergencia,
        asterisk_id,
        file_stable_seconds=0.4,
    ):
        self.asterisk_dir = asterisk_dir
        self.file_stable_seconds = file_stable_seconds
        self.origem = origem
        self.destino = destino
        self.id_emergencia = id_emergencia
        self.asterisk_id = asterisk_id
        self.base_call_dir = "/tmp/None"
        self.mix_dir = "/tmp/None-mix"
        self.atendente_dir = "/tmp/None-atendente"
        self.solicitante_dir = "/tmp/None-solicitante"
        self.atendente_dir2 = "/tmp/None-agente"
        self.solicitante_dir2 = "/tmp/None-cliente"
        self.inserted_audios = set()

    def find_call_dir(self):
        if os.path.exists(self.mix_dir) or (
            os.path.exists(self.atendente_dir) and os.path.exists(self.solicitante_dir)
        ):
            return

        if not (
            os.path.exists(self.atendente_dir) and os.path.exists(self.solicitante_dir)
        ):
            print(
                "Call channel-specific directories not found:",
                self.atendente_dir,
                self.solicitante_dir,
                file=sys.stderr,
            )
        elif not os.path.exists(self.mix_dir):
            print("Call mix directory not found:", self.mix_dir, file=sys.stderr)

        call_dir_pattern = os.path.join(
            self.asterisk_dir, f"{self.asterisk_id}-{self.origem}-*"
        )
        options = [p for p in glob(call_dir_pattern)]

        print("Call dir patterns:", call_dir_pattern, file=sys.stderr)
        print(
            "Options for call",
            self.asterisk_id,
            self.origem,
            self.destino,
            ":\n",
            options,
            file=sys.stderr,
        )

        if len(options) > 0:
            self.base_call_dir = (
                options[0]
                .replace("-mix", "")
                .replace("-atendente", "")
                .replace("-solicitante", "")
                .replace("-cliente", "")
                .replace("-agente", "")
            )
            self.mix_dir = self.base_call_dir + "-mix"
            if "q-" in self.base_call_dir:
                self.mix_dir = self.base_call_dir
            self.atendente_dir = self.base_call_dir + "-atendente"
            self.atendente_dir2 = self.base_call_dir + "-agente"
            self.solicitante_dir = self.base_call_dir + "-solicitante"
            self.solicitante_dir2 = self.base_call_dir + "-cliente"

    @property
    def all_channels_dir(self):
        if os.path.exists(self.mix_dir):
            return self.mix_dir
        elif os.path.exists(self.base_call_dir):
            return self.base_call_dir
        else:
            raise Exception(
                "No valid directory found for recording", self.base_call_dir
            )

    def is_dual_channel(self):
        if os.path.exists(self.atendente_dir) or os.path.exists(self.atendente_dir2):
            if os.path.exists(self.solicitante_dir) or os.path.exists(self.solicitante_dir2):
                return True
        return False

    def get_channels(self):
        if self.is_dual_channel():
            atd = self.atendente_dir
            if not os.path.exists(self.atendente_dir):
                atd = self.atendente_dir2
            sol = self.solicitante_dir
            if not os.path.exists(self.solicitante_dir):
                sol = self.solicitante_dir2
            return [
                ["Atendente", atd],
                ["Solicitante", sol],
            ]
        else:
            return [[None, self.all_channels_dir]]

    def insert_previous_audios(self):
        audio_paths_result = fetch_all(
            """
            SELECT audio_path
            FROM emergency_audios
            WHERE id_emergencia = %s
            """,
            (self.id_emergencia,),
            log_prefix="ASTERISK_MONITOR",
        )
        if audio_paths_result:
            audios_in_db = {
                os.path.basename(row[0]) for row in audio_paths_result if row and row[0]
            }
        else:
            audios_in_db = set()
        self.inserted_audios.update(audios_in_db)

    def load_audios(self):
        try:
            self.find_call_dir()
            _ = self.get_channels()
        except Exception as e:
            print("Error getting all channels dir:", e, file=sys.stderr)
            return

        if self.base_call_dir is not None:
            for channel_name, channel_dir in self.get_channels():
                if channel_name is None and not ALLOW_MONO_CHANNEL:
                    continue

                wavs = glob(os.path.join(channel_dir, "segment_*.wav"))
                for w in wavs:
                    filename = os.path.basename(w)
                    if filename in self.inserted_audios:
                        continue

                    if not is_file_ready(w, self.file_stable_seconds):
                        print(
                            "Arquivo ainda em escrita, pulando por enquanto:",
                            w,
                            file=sys.stderr,
                        )
                        continue

                    audio_id = str(uuid1())
                    id_emergencia = self.id_emergencia
                    date_str = filename.split("_")[1]
                    try:
                        print("Loading", w, date_str, file=sys.stderr)
                        dia, hora = date_str.split("-")  # YYYYMMDD HHMMSS
                        start_time_dt = datetime.strptime(
                            f"{dia} {hora}", "%Y%m%d %H%M%S"
                        )
                        y, sr = sf.read(w)
                    except Exception as e:
                        print(
                            "Não foi possível ler o arquivo (pular por enquanto):",
                            w,
                            str(e),
                            file=sys.stderr,
                        )
                        continue

                    audio_duration = len(y) / sr
                    if audio_duration > 1:
                        db_audios_dir = os.path.join(
                            get_audios_storage_base_dir(),
                            str(id_emergencia),
                        )
                        audio_copy_path = os.path.join(db_audios_dir, filename)
                        print(
                            "Original audio shape:",
                            y.shape,
                            "Sample rate:",
                            sr,
                            "Data type:",
                            y.dtype,
                            file=sys.stderr,
                        )
                        os.makedirs(db_audios_dir, exist_ok=True)
                        copyfile(w, audio_copy_path)

                        try:
                            with db_transaction(log_prefix="ASTERISK_MONITOR") as conn:
                                with conn.cursor() as cursor:
                                    cursor.execute(
                                        """
                                        INSERT INTO emergency_audios (
                                            id,
                                            id_emergencia,
                                            start_time,
                                            transcription_status,
                                            sampling_rate,
                                            audio_length_seconds,
                                            audio_path,
                                            channel
                                        )
                                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                                        """,
                                        (
                                            audio_id,
                                            id_emergencia,
                                            start_time_dt,
                                            0,
                                            int(sr),
                                            float(audio_duration),
                                            audio_copy_path,
                                            channel_name,
                                        ),
                                    )
                        except Exception:
                            if os.path.exists(audio_copy_path):
                                try:
                                    os.remove(audio_copy_path)
                                except OSError:
                                    pass
                            raise

                    self.inserted_audios.add(filename)


class AsteriskMonitor:
    def __init__(
        self, directory, poll_interval_ms=3000, file_stable_seconds=0.4
    ):
        self.directory = directory
        self.poll_interval_ms = poll_interval_ms
        self.file_stable_seconds = file_stable_seconds
        self.calls = {}
        self.cannot_track = set()
        self.stop_signal = mp.Value("H", 0)
        self.dirs_to_ignore = set()
        print("Monitor created!", file=sys.stderr)

    def list_calls(self):
        query_results = fetch_all(
            """
            SELECT source_phone_number, destination_phone_number, asterisk_id, id
            FROM emergencies
            WHERE end_time IS NULL
            """,
            log_prefix="ASTERISK_MONITOR",
        )
        print("Calls listing cycle:", file=sys.stderr)
        for open_call in query_results or []:
            source_phone_number, destination_phone_number, asterisk_id, em_id = (
                open_call
            )
            if em_id in self.calls:
                print("\tCall already being tracked:", open_call, file=sys.stderr)
                continue
            elif em_id in self.cannot_track:
                print("\tCall cannot be tracked:", open_call, file=sys.stderr)
                continue
            else:
                print("\tUntracked call found:", open_call, file=sys.stderr)
                print(
                    "\t\tData types for new call:",
                    [type(x) for x in open_call],
                    file=sys.stderr,
                )
                if source_phone_number is not None and asterisk_id is not None:
                    try:
                        new_call = CallMonitor(
                            self.directory,
                            source_phone_number,
                            destination_phone_number,
                            em_id,
                            asterisk_id,
                            file_stable_seconds=self.file_stable_seconds,
                        )
                        new_call.find_call_dir()
                        new_call.insert_previous_audios()
                        self.calls[em_id] = new_call
                        print("\tCall added to self.calls:", self.calls, file=sys.stderr)
                    except Exception as e:
                        print("\tError creating new call:", e, file=sys.stderr)
                        continue
                else:
                    self.cannot_track.add(em_id)
                    print(
                        "\tCall has no source or no asterisk_id, cannot track:",
                        open_call,
                        file=sys.stderr,
                    )

    def monitor_recordings(self):
        while self.stop_signal.value == 0:
            operations_start = time.time()
            try:
                print("Polling Asterisk recordings directory...", file=sys.stderr)
                self.list_calls()
                print("Inserting new audios into database...", file=sys.stderr)
                for em_id, call in self.calls.items():
                    try:
                        print("Loading audios for call:", em_id, file=sys.stderr)
                        channels = call.get_channels()
                        print("Channels for call:", channels, file=sys.stderr)
                        call.load_audios()
                    except Exception as e:
                        print(
                            "Error loading audios for call:",
                            em_id,
                            "Error:",
                            e,
                            file=sys.stderr,
                        )
                        continue
            except Exception as e:
                print(
                    f"[ASTERISK_MONITOR ERROR] Falha no ciclo de polling/conexão MariaDB: {e}",
                    file=sys.stderr,
                )

            operations_duration = time.time() - operations_start
            time_left = self.poll_interval_ms - operations_duration * 1000
            if time_left > 0:
                time.sleep(time_left / 1000.0)
        print("Asterisk Monitor stopping...", file=sys.stderr)

    def stop(self):
        self.stop_signal.value = 1


def start_asterisk_monitor(recordings_dir: str):
    monitor = AsteriskMonitor(directory=recordings_dir)
    stop_signal = monitor.stop_signal

    monitor_process = mp.Process(target=monitor.monitor_recordings)
    monitor_process.start()
    print("Monitor started!", file=sys.stderr)

    return monitor, monitor_process, stop_signal