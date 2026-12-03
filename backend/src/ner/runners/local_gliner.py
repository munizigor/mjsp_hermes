import json
from queue import Empty as QueueEmptyError
import time
from uuid import uuid1

import db
from runners.gliner_utilities import (
    extract_labels_parallel,
    load_gliner_cuda,
    many_values,
    ner_labels,
)


def gliner_inference_saver(result_queue, redo_queue):
    cols = (
        "id, id_emergencia, horario_contexto, horario_fim, "
        "tipo_de_inferencia, resultado, duracao_inferencia, "
        "duracao_outros_processamentos, input_tokens, output_tokens, "
        "modelo_utilizado"
    )

    while True:
        try:
            to_save = result_queue.get(timeout=0.05)
        except QueueEmptyError:
            to_save = None

        if to_save is not None:
            if isinstance(to_save, dict):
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
                            f"gliner_inference_saver DB error for emergency {id_emergencia}: {db_err}",
                            file=sys.stderr,
                        )
                        raise
                else:
                    print(
                        "gliner_inference_saver: Error in inference, not saving to DB",
                        file=sys.stderr,
                    )
                    print(to_save, file=sys.stderr)

                redo_queue.put(id_emergencia)
            else:
                print("gliner_inference_saver: Unkhown format to save")
                print(to_save)
                print(type(to_save))

        time.sleep(0.05)


def gliner_worker_process(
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
    import torch

    torch.set_num_threads(n_cpus)
    print("gliner_worker_process: Starting model loading")
    if hardware_config == "cuda":
        gliner_model, word_splitter = load_gliner_cuda(gliner_mname)
    else:
        gliner_model, word_splitter = load_gliner_cuda(gliner_mname, use_cuda=False)
    max_loading_time = 0.1
    torch.set_num_threads(n_cpus)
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
                        max_tokens=max_tokens,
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
                print("Error processing transcript", file=sys.stderr)
                print(f"Erro: {err}", file=sys.stderr)
                print(err.with_traceback(None), file=sys.stderr)

                for tp in to_process_list:
                    id_emergencia, horario_contexto, _ = tp
                    print(id_emergencia, horario_contexto, file=sys.stderr)
                    time.sleep(0.1)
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