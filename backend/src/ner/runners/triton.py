import json
import multiprocessing as mp
import os
from queue import Empty as QueueEmptyError
import sys
import threading
import time
from uuid import uuid1

import numpy as np
import requests
import tritonclient.http as http_client

import db
from runners.gliner_utilities import (
    env_vals,
    many_values,
    ner_labels,
    values_to_ignore,
)

if not os.getenv("TRITON_SERVER_URL_NER"):
    print("Environment variable TRITON_SERVER_URL_NER not set, quitting")
    quit(1)
if not os.getenv("TRITON_SERVER_NER_TIMEOUT_SECS"):
    os.environ["TRITON_SERVER_NER_TIMEOUT_SECS"] = "5"

timeout_secs = int(os.environ["TRITON_SERVER_NER_TIMEOUT_SECS"])


def save_ner_to_db(to_save: dict, redo_queue: mp.Queue):
    """
    Persiste resultado de NER do Triton em `resultados_inferencia` no MariaDB e sinaliza `redo_queue`.

    Args:
    to_save: Dictionary with fields:
        meta:
            processing_time;
            no_gpu_time;
            input_tokens;
            output_tokens;
            model_name;
        id_emergencia;
        horario_contexto;
        horario_fim;
        entities;
    """
    cols = (
        "id, id_emergencia, horario_contexto, horario_fim, "
        "tipo_de_inferencia, resultado, duracao_inferencia, "
        "duracao_outros_processamentos, input_tokens, output_tokens, "
        "modelo_utilizado"
    )

    id_emergencia = int(to_save["id_emergencia"])

    if "error" not in to_save.get("meta", {}):
        meta = to_save["meta"]
        print(f"worker_save_everything: {meta}")

        inf_id = str(uuid1())
        horario_contexto = to_save["horario_contexto"]
        horario_fim = to_save["horario_fim"]
        tipo_de_inferencia = "ner"
        resultado = json.dumps(to_save["entities"], ensure_ascii=False)
        duracao_inferencia = meta.get("processing_time", None)
        duracao_outros_processamentos = meta.get("no_gpu_time", None)
        input_tokens = meta.get("input_tokens", None)
        output_tokens = meta.get("output_tokens", None)
        modelo_utilizado = meta.get("model_name", None)
        new_line = (
            inf_id,
            id_emergencia,
            horario_contexto,
            horario_fim,
            tipo_de_inferencia,
            resultado,
            duracao_inferencia,
            duracao_outros_processamentos,
            input_tokens,
            output_tokens,
            modelo_utilizado,
        )

        try:
            with db.db_transaction() as db_conn:
                with db_conn.cursor() as cursor:
                    cursor.execute(
                        f"""
                        INSERT INTO resultados_inferencia ({cols})
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        new_line,
                    )
        except Exception as db_err:
            print(
                f"save_ner_to_db DB error for emergency {id_emergencia}: {db_err}",
                file=sys.stderr,
            )
            raise
    else:
        print("gliner_inference_saver: Error in inference, not saving to DB", file=sys.stderr)
        print(to_save, file=sys.stderr)

    redo_queue.put(id_emergencia)


def call_triton_server_thread(
    params_dict: dict, redo_queue: mp.Queue, TRITON_SERVER_URL_NER: str
):
    """
    After getting the results, calls the saver function.

    Args:
    params_dict: dict with the following keys:
- gliner_mname: name of the gliner model
- labels: list of labels
- top_to_keep: number of top labels to keep
- not_keep_top: list of labels to not keep
- batch_size: batch size
- max_tokens: max tokens
- transcript: transcript
- id_emergencia:
- horario_contexto:
    """
    transcript = params_dict["transcript"]
    schema_dict = params_dict["labels"]
    schema_as_str = json.dumps(schema_dict)
    payload = {
        "inputs": [
            {
                "name": "PROMPT",
                "shape": [1, 1],
                "datatype": "BYTES",
                "data": [transcript],
            },
            {
                "name": "LABEL_LIST",
                "shape": [1, 1],
                "datatype": "BYTES",
                "data": [schema_as_str],
            },
        ]
    }

    print("transcript used:")
    print(transcript)

    try:
        base_url = TRITON_SERVER_URL_NER
        if not base_url.startswith("http"):
            base_url = f"http://{base_url}"

        url = f"{base_url}/v2/models/{params_dict['gliner_mname']}/infer"
        response = requests.post(url, json=payload, timeout=timeout_secs)
        response.raise_for_status()
        results = response.json()
    except Exception as err:
        print(
            "call_triton_server_thread: Error during inference call to Triton server",
            file=sys.stderr,
        )
        print(err, file=sys.stderr)
        print(err.with_traceback(None), file=sys.stderr)
        print("Inputs were:", payload, file=sys.stderr)
        print("Model:", params_dict["gliner_mname"], file=sys.stderr)
        time.sleep(1)
        redo_queue.put(int(params_dict["id_emergencia"]))
        return

    id_emergencia = params_dict["id_emergencia"]
    horario_contexto = params_dict["horario_contexto"]

    outputs = {
        output_dict["name"]: output_dict["data"][0]
        for output_dict in results["outputs"]
    }
    try:
        print("Raw NER result:", outputs)
        entities_json_str = (
            outputs["ENTITIES_JSON"].replace('\\"', '"').replace("\\n", "\n")
        )
        print("Raw NER result 2:", entities_json_str)
        response_json = json.loads(entities_json_str)
    except json.JSONDecodeError:
        entities_json_str = outputs["ENTITIES_JSON"]
        first_parse_round = json.loads(entities_json_str)
        response_json = {}
        for key, value in first_parse_round.items():
            print(key)
            print(value)
            response_json[key] = json.loads(value)

    meta_info_str = outputs["META_INFO"].replace('\\"', '"').replace("\\n", "\n")
    response_meta = json.loads(meta_info_str)

    print("Clean NER result:", response_json)

    for label in values_to_ignore.keys():
        if label in response_json:
            not_ignore = []
            for value, score in response_json[label]:
                if value.lower() not in values_to_ignore[label]:
                    not_ignore.append([value, score])
            response_json[label] = not_ignore

    top_to_keep = params_dict["top_to_keep"]
    not_keep_top = params_dict["not_keep_top"]
    for label in response_json.keys():
        if isinstance(response_json[label], list):
            response_json[label].sort(key=lambda x: x[1], reverse=True)
            if label not in not_keep_top and len(response_json[label]) > top_to_keep:
                response_json[label] = response_json[label][:top_to_keep]

    print("Processed NER result:", response_json)

    to_save = {
        "id_emergencia": id_emergencia,
        "horario_contexto": horario_contexto,
        "entities": response_json,
        "horario_fim": float(time.time()),
        "meta": response_meta,
    }
    print("New NER result:", json.dumps(to_save, ensure_ascii=False, indent=3))
    save_ner_to_db(to_save, redo_queue)


def triton_worker_process(
    gliner_mname,
    transcript_queue,
    redo_queue,
    result_queue,
    hardware_config,
    batch_size: int,
    labels_set,
    max_tokens: int,
    n_cpus: int,
):
    TRITON_SERVER_URL_NER = os.environ["TRITON_SERVER_URL_NER"]
    while True:
        try:
            tp = transcript_queue.get()
        except QueueEmptyError:
            tp = None

        if tp is not None:
            id_emergencia = None
            horario_contexto = None
            try:
                id_emergencia, horario_contexto, transcript = tp
                label_list = ner_labels[labels_set]
                should_stop = "STOP" == transcript

                if should_stop:
                    break
                else:
                    params = {
                        "id_emergencia": id_emergencia,
                        "horario_contexto": horario_contexto,
                        "gliner_mname": gliner_mname,
                        "labels": label_list,
                        "top_to_keep": 3,
                        "not_keep_top": many_values,
                        "batch_size": batch_size,
                        "max_tokens": max_tokens,
                        "transcript": transcript,
                    }
                    ner_thread = threading.Thread(
                        target=call_triton_server_thread,
                        args=(params, redo_queue, TRITON_SERVER_URL_NER),
                    )
                    ner_thread.start()

            except Exception as err:
                print("Error processing transcript", file=sys.stderr)
                print(f"Erro: {err}", file=sys.stderr)
                print(err.with_traceback(None), file=sys.stderr)
                print(id_emergencia, horario_contexto, file=sys.stderr)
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
                    redo_queue.put(id_emergencia)

        time.sleep(0.05)