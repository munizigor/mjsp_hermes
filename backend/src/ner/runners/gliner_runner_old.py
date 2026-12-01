import json
import logging
import multiprocessing as mp
from queue import Empty as QueueEmptyError
import sys
import time
from time import sleep

import db
from runners.gline_interpreter import (
    GLINER_MODEL_NAME,
    extract_labels,
    extract_labels_parallel,
    load_gliner_cuda,
    many_values,
    ner_labels,
)

logging.basicConfig(filename="/logs/main.log", level=logging.INFO)
logger = logging.getLogger(__name__)


def worker_sequence_workload(transcript_queue, label_set_name):
    try:
        while True:
            try:
                last_not_analyzed_transcript = None
                id_emergencia = None
                transcript_ids = []
                text = ""

                with db.db_transaction() as db_conn:
                    with db_conn.cursor() as cursor:
                        cursor.execute(
                            """
                            SELECT et.id, et.id_emergencia, et.start_time
                            FROM emergency_transcripts et
                            INNER JOIN emergencies em ON em.id = et.id_emergencia
                            WHERE et.is_analyzed = FALSE
                              AND em.processing_running = FALSE
                            ORDER BY et.start_time ASC
                            LIMIT 1
                            FOR UPDATE
                            """
                        )
                        last_not_analyzed_transcript = cursor.fetchone()

                        if last_not_analyzed_transcript:
                            _, id_emergencia, _ = last_not_analyzed_transcript
                            id_emergencia = int(id_emergencia)

                            cursor.execute(
                                """
                                SELECT et.id, et.part
                                FROM emergency_transcripts et
                                WHERE et.id_emergencia = %s
                                ORDER BY et.start_time ASC
                                """,
                                (id_emergencia,),
                            )
                            transcript_parts_not_analyzed = cursor.fetchall()

                            transcript_ids = [t_id for t_id, _ in transcript_parts_not_analyzed]
                            text_parts = [
                                text_part for _, text_part in transcript_parts_not_analyzed
                                if text_part is not None
                            ]
                            text = " ".join(text_parts)

                            cursor.execute(
                                """
                                UPDATE emergencies
                                SET processing_running = TRUE
                                WHERE id = %s
                                """,
                                (id_emergencia,),
                            )

                if last_not_analyzed_transcript:
                    new_task = (id_emergencia, transcript_ids, text, label_set_name)
                    transcript_queue.put(new_task)

            except Exception as db_err:
                print(
                    f"[GLINER_WORKLOAD] Erro de banco ao buscar transcrições: {db_err}",
                    file=sys.stderr,
                )

            sleep(0.05)
    finally:
        for _ in range(99):
            try:
                transcript_queue.put((None, None, "STOP", None))
            except Exception:
                break


def worker_save_everything(result_queue):
    while True:
        try:
            to_save = result_queue.get(timeout=0.1)
        except QueueEmptyError:
            to_save = None
        except Exception as err:
            print(f"worker_save_everything queue error: {err}", file=sys.stderr)
            to_save = None

        if to_save is not None:
            if isinstance(to_save, dict):
                id_emergencia = int(to_save["id_emergencia"])
                transcript_part_ids = to_save.get("transcript_part_ids") or []
                try:
                    with db.db_transaction() as db_conn:
                        with db_conn.cursor() as cursor:
                            if len(transcript_part_ids) > 0:
                                previous_entities = {}
                                previous_ent_str = None
                                try:
                                    cursor.execute(
                                        """
                                        SELECT json_data
                                        FROM emergencies
                                        WHERE id = %s
                                        FOR UPDATE
                                        """,
                                        (id_emergencia,),
                                    )
                                    row = cursor.fetchone()
                                    previous_ent_str = row[0] if row is not None else None
                                    if previous_ent_str is not None:
                                        previous_entities = json.loads(previous_ent_str)
                                except Exception as err:
                                    print(err, file=sys.stderr)
                                    print(previous_ent_str, file=sys.stderr)
                                    print(err.with_traceback(None), file=sys.stderr)

                                placeholders = ", ".join(["%s"] * len(transcript_part_ids))
                                cursor.execute(
                                    f"""
                                    UPDATE emergency_transcripts
                                    SET is_analyzed = TRUE
                                    WHERE id IN ({placeholders})
                                    """,
                                    tuple(transcript_part_ids),
                                )
                                print(f"worker_save_everything: {to_save.get('meta')}")

                                entities = to_save.get("entities") or {}
                                for ent_key, new_values in entities.items():
                                    previous = previous_entities.get(ent_key, [])
                                    value_points = {}
                                    for value, points in list(new_values) + list(previous):
                                        if value in value_points:
                                            if points > value_points[value]:
                                                value_points[value] = points
                                        else:
                                            value_points[value] = points
                                    updated_values = [
                                        (key, p) for key, p in value_points.items()
                                    ]
                                    updated_values.sort(key=lambda xy: xy[1], reverse=True)
                                    entities[ent_key] = updated_values

                                json_data_str = json.dumps(entities, ensure_ascii=False)
                                cursor.execute(
                                    """
                                    UPDATE emergencies
                                    SET json_data = %s,
                                        processing_running = FALSE
                                    WHERE id = %s
                                    """,
                                    (json_data_str, id_emergencia),
                                )
                            else:
                                cursor.execute(
                                    """
                                    UPDATE emergencies
                                    SET processing_running = FALSE
                                    WHERE id = %s
                                    """,
                                    (id_emergencia,),
                                )
                except Exception as db_err:
                    print(
                        f"worker_save_everything DB error for emergency {id_emergencia}: {db_err}",
                        file=sys.stderr,
                    )
            else:
                print("worker_save_everything: Unkhown format to save")
                print(to_save)
                print(type(to_save))
        time.sleep(0.05)


def gliner_worker_process(
    gliner_mname,
    transcript_queue,
    result_queue,
    hardware_config,
    batch_size: int,
    labels_set,
):
    print("gliner_worker_process: Starting model loading")
    if hardware_config == "cuda":
        gliner_model, word_splitter = load_gliner_cuda(gliner_mname)
    else:
        gliner_model, word_splitter = load_gliner_cuda(gliner_mname, use_cuda=False)
    max_loading_time = 0.1
    print("Loaded model")

    while True:
        to_process_list = []
        loading_started = time.time()
        loading_time = time.time() - loading_started
        while len(to_process_list) < batch_size and loading_time < max_loading_time:
            try:
                tp = transcript_queue.get(timeout=0.01)
                to_process_list.append(tp)
            except QueueEmptyError:
                break
            loading_time = time.time() - loading_started

        if len(to_process_list) > 0:
            id_emergencia = None
            horario_contexto = None
            transcript = None
            try:
                label_list = ner_labels[labels_set]
                transcripts = [tp[2] for tp in to_process_list]
                should_stop = "STOP" in transcripts

                if should_stop:
                    to_process_list = [tp for tp in to_process_list if tp[2] != "STOP"]
                    transcripts = [tp[2] for tp in to_process_list]

                if len(to_process_list) > 0:
                    results, metas = extract_labels_parallel(
                        transcripts,
                        gliner_model,
                        word_splitter,
                        labels=label_list,
                        top_to_keep=3,
                        not_keep_top=many_values,
                        batch_size=batch_size,
                    )
                    for tp, result, response_meta in zip(to_process_list, results, metas):
                        print(f"result: {result}")
                        id_emergencia, horario_contexto, _ = tp
                        result_queue.put(
                            {
                                "id_emergencia": id_emergencia,
                                "horario_contexto": horario_contexto,
                                "entities": result,
                                "horario_fim": float(time.time()),
                                "meta": response_meta,
                            }
                        )

                if should_stop:
                    break
            except Exception as err:
                print(
                    "Error processing transcript, removing processing_running flag",
                    file=sys.stderr,
                )
                print(f"transcript: {transcript}", file=sys.stderr)
                print(f"Erro: {err}", file=sys.stderr)
                print(err.with_traceback(None), file=sys.stderr)
                time.sleep(0.1)
                if id_emergencia is not None:
                    result_queue.put(
                        {
                            "id_emergencia": id_emergencia,
                            "horario_contexto": horario_contexto,
                            "entities": {},
                            "horario_fim": float(time.time()),
                            "meta": {"error": str(err)},
                        }
                    )

        time.sleep(0.05)


class GlinerRunner:
    def __init__(
        self,
        gliner_mname: str = GLINER_MODEL_NAME,
        n_gliner_workers: int = 1,
        hardware_config: str = "cpu",
        label_set_name: str = "emergency_gliclass",
        batch_size=8,
    ):
        self.transcript_queue = mp.Queue()
        self.result_queue = mp.Queue()
        self.label_set_name = label_set_name
        self.workers = []

        for _ in range(n_gliner_workers):
            print("GlinerRunner: creating process")
            p = mp.Process(
                target=gliner_worker_process,
                args=(
                    gliner_mname,
                    self.transcript_queue,
                    self.result_queue,
                    hardware_config,
                    batch_size,
                    self.label_set_name,
                ),
            )
            print("GlinerRunner: starting process")
            p.start()
            print("GlinerRunner: started process")
            self.workers.append(p)

        self.saver_worker = mp.Process(
            target=worker_save_everything,
            args=(self.result_queue,),
        )
        self.saver_worker.start()

    def add_to_queue(self, id_emergencia, horario_contexto, transcription):
        self.transcript_queue.put((id_emergencia, horario_contexto, transcription))