from datetime import datetime
import os
from time import time
import sys
from uuid import uuid1

from fastapi import APIRouter, UploadFile
import librosa
import soundfile as sf

import db

router = APIRouter()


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

    try:
        with db.db_transaction() as db_conn:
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
    except Exception as e:
        print("Error storing direct transcription:", e, file=sys.stderr)
        raise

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
    with db.db_transaction() as db_conn:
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

    return audio_id