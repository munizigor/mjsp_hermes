from datetime import datetime
import os
import random
import sys
from time import time
from uuid import uuid1

from fastapi import APIRouter, UploadFile
import librosa
import pymysql
import soundfile as sf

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
                f"[HERMES_POST_DB] MariaDB indisponível (tentativa {attempt}/{max_attempts}): {exc}. "
                f"Nova tentativa em {sleep_time:.2f}s...",
                file=sys.stderr,
            )
            time.sleep(sleep_time)

    assert last_exc is not None
    raise last_exc


def _get_audios_storage_base_dir() -> str:
    return (
        os.environ.get("AUDIO_STORAGE_DIR")
        or os.environ.get("AUDIOS_STORAGE_DIR")
        or "/tmp/hermes_audios"
    )


@router.post("/store_transcript/")
def store_transcript(
    id_emergencia: str, transcript: str, actor: str = "transcricao"
) -> str:
    """
    Store a direct transcript for an existing emergency.
    """
    print(
        f"Received direct transcription for emergency {id_emergencia} with {len(transcript)} chars"
    )

    now_dt = datetime.now()
    now_ts = float(time())

    db_conn = None
    try:
        db_conn = _connect_mariadb_with_backoff()
        with db_conn.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO emergency_transcripts (
                    id_emergencia,
                    part,
                    start_time,
                    horario_de_transcricao,
                    transcription_model,
                    actor
                )
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (
                    int(id_emergencia),
                    transcript,
                    now_dt,
                    now_ts,
                    "direct_text",
                    actor,
                ),
            )
            new_transcript_id = cursor.lastrowid
        db_conn.commit()
    except Exception as e:
        if db_conn is not None:
            try:
                db_conn.rollback()
            except Exception:
                pass
        print("Error storing direct transcription:", e, file=sys.stderr)
        raise
    finally:
        if db_conn is not None:
            try:
                db_conn.close()
            except Exception:
                pass

    return str(new_transcript_id)


@router.post("/send_audio/")
async def receive_audio(
    id_emergencia: str, sp_rate: int, audio_data: UploadFile
) -> str:
    """
    Receive an audio file, normalize/resample if needed, and register it in emergency_audios.
    """
    audio_id = str(uuid1())
    audio_dir = os.path.join(_get_audios_storage_base_dir(), str(id_emergencia))
    audio_path = os.path.join(audio_dir, f"{audio_id}.wav")

    print("Saving", audio_data.filename, "audio to", audio_path)
    os.makedirs(audio_dir, exist_ok=True)
    try:
        with open(audio_path, "wb") as tosave:
            tosave.write(await audio_data.read())
    finally:
        await audio_data.close()
    print("Saved", audio_path)

    print("Loading", audio_path)
    y, sr = sf.read(audio_path)
    audio_duration = len(y) / sr

    print("Loaded", audio_path)
    print("Original audio shape:", y.shape, "Sample rate:", sr, "Data type:", y.dtype)

    if len(y.shape) > 1 and y.shape[1] > 1:
        print("Converting stereo to mono")
        y = y.mean(axis=1)
        print("After mono conversion:", y.shape)

    if sr > sp_rate:
        print("Sample rate is", sr, "need to resample to", sp_rate)
        expected_samples = int(len(y) * sp_rate / sr)
        print("Expected samples after resampling:", expected_samples)

        y_16k = librosa.resample(y, orig_sr=sr, target_sr=sp_rate, res_type="soxr_lq")
        print("Resampled", audio_path)
        print("Old shape:", y.shape, "Old duration:", len(y) / sr, "seconds")
        print(
            "New shape:", y_16k.shape, "New duration:", len(y_16k) / sp_rate, "seconds"
        )

        expected_duration = len(y) / sr
        audio_duration = len(y_16k) / sp_rate
        print(
            f"Duration verification: Expected {expected_duration:.2f}s, Got {audio_duration:.2f}s"
        )

        if abs(expected_duration - audio_duration) > 0.1:
            print(
                "WARNING: Duration mismatch! Resampling may not have worked correctly."
            )
        else:
            print("Resampling successful - durations match!")

        sf.write(audio_path, y_16k, sp_rate)
        print("Saved resampled audio to", audio_path)
    else:
        print("Sample rate is", sr, "no need to resample")

    print("Saving in audios list")
    now_dt = datetime.now()
    db_conn = None
    try:
        db_conn = _connect_mariadb_with_backoff()
        with db_conn.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO emergency_audios (
                    id,
                    id_emergencia,
                    start_time,
                    transcription_status,
                    sampling_rate,
                    audio_length_seconds,
                    audio_path
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    audio_id,
                    int(id_emergencia),
                    now_dt,
                    0,
                    int(sp_rate),
                    float(audio_duration),
                    audio_path,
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

    return audio_id