import json
import multiprocessing as mp
import os
from queue import Empty as QueueEmptyError
import sys
import time

import db
from runners.gliner_utilities import GLINER_MODEL_NAME

print("Iniciando modulo do NERAgent")


def _fetch_all(query: str, params: tuple = ()) -> list:
    with db.get_db_connection() as db_conn:
        with db_conn.cursor() as cursor:
            cursor.execute(query, params)
            rows = cursor.fetchall()
    return list(rows) if rows is not None else []


def ultimos_horarios_de_transcricao(sqlite_path: str | None = None):
    query = """
        SELECT
            e.id AS emergency_id,
            MAX(et.horario_de_transcricao) AS ultimo_horario_de_transcricao
        FROM
            emergencies e
        LEFT JOIN
            emergency_transcripts et
        ON
            e.id = et.id_emergencia
        GROUP BY
            e.id
    """
    horarios_trans = _fetch_all(query)
    return [
        {"id_emergencia": x[0], "ultimo_horario_de_transcricao": x[1]}
        for x in horarios_trans
    ]


def horario_ultima_ner(sqlite_path: str | None, em_id: int):
    horario_contexto = _fetch_all(
        """
        SELECT horario_contexto
        FROM resultados_inferencia
        WHERE tipo_de_inferencia = 'ner'
            AND id_emergencia = %s
        """,
        (em_id,),
    )
    if len(horario_contexto) > 0:
        return max([float(x[0]) for x in horario_contexto if x[0] is not None], default=0)
    return 0


def emergencias_nao_analizadas(sqlite_path: str | None = None):
    horarios_ultimas_transcricoes = ultimos_horarios_de_transcricao(sqlite_path)
    emergencias = []
    for h in horarios_ultimas_transcricoes:
        id_emergencia = int(h["id_emergencia"])
        if h["ultimo_horario_de_transcricao"] is not None:
            ultimo_horario = float(h["ultimo_horario_de_transcricao"])
            horario_ner = horario_ultima_ner(sqlite_path, id_emergencia)
            if horario_ner < ultimo_horario:
                emergencias.append([id_emergencia, horario_ner])

    emergencias.sort(key=lambda x: x[1])
    return [x[0] for x in emergencias]


def coletar_transcricao(sqlite_path: str | None, em_id: int):
    transcript_parts = _fetch_all(
        """
        SELECT et.part, et.horario_de_transcricao
        FROM emergency_transcripts et
        WHERE et.id_emergencia = %s
        ORDER BY et.start_time ASC
        """,
        (em_id,),
    )
    if len(transcript_parts) > 0:
        context = " ".join([part[0] for part in transcript_parts if part[0] is not None])
        horarios = [float(part[1]) for part in transcript_parts if part[1] is not None]
        horario = max(horarios) if horarios else 0
        return context, horario
    return "Sem transcrição", 0


def worker_sequence_workload(
    transcript_queue, sqlite_path: str | None, running_flag, redo_queue
):
    running_flag.value = 1
    print("Esperando para realizar NERs...")
    redo_timeout = 0.05
    processando = set()
    try:
        while running_flag.value == 1:
            ner_feita = False
            em_ids = emergencias_nao_analizadas(sqlite_path)
            not_processing = [em for em in em_ids if em not in processando]

            if len(not_processing) > 0:
                para_processar = []
                tempo_atual = time.time()
                for em_id in not_processing:
                    texto, horario = coletar_transcricao(sqlite_path, em_id)
                    para_processar.append(
                        {
                            "id_emergencia": em_id,
                            "horario_ultima": horario,
                            "delay": tempo_atual - horario,
                            "transcription": texto,
                        }
                    )
                    processando.add(em_id)

                print("\nEmergencias com transcricao sem NER:")
                for em in para_processar:
                    print(
                        "Emergencia: "
                        + json.dumps(em, indent=4, ensure_ascii=False)
                        + "\n"
                    )

                para_processar.sort(key=lambda x: (-x["delay"], x["horario_ultima"]))

                for tp in para_processar:
                    transcript_queue.put(
                        (tp["id_emergencia"], tp["horario_ultima"], tp["transcription"])
                    )
                    ner_feita = True

            try:
                redo_item = redo_queue.get(timeout=redo_timeout)
                if redo_item in processando:
                    processando.remove(redo_item)
                print(f"worker_sequence_workload: Re-enfileirando para NER {redo_item}")
            except QueueEmptyError:
                pass

            if not ner_feita:
                time.sleep(0.25)

        for _ in range(100):
            transcript_queue.put((0, 0, "STOP"))
    except Exception as err:
        running_flag.value = 0
        for _ in range(100):
            transcript_queue.put((0, 0, "STOP"))
        raise


class NERAgent:
    def __init__(
        self,
        sqlite_path: str | None = None,
        gliner_mname: str = GLINER_MODEL_NAME,
        n_gliner_workers: int = 1,
        hardware_config: str = "cpu",
        label_set_name: str = "emergency_gliclass",
        batch_size=5,
        max_tokens=150,
        n_cpus=5,
    ):
        self.sqlite_path = sqlite_path
        self.stop_flag = False
        self.running = False
        self.label_set_name = label_set_name

        transcript_queue = mp.Queue()
        result_queue = mp.Queue()
        workers = []

        running_flag = mp.Value("H", 0)
        self.running_flag = running_flag

        redo_queue = mp.Queue()
        if hardware_config in ["cpu", "cuda"]:
            from runners.local_gliner import (
                gliner_inference_saver as local_gliner_inference_saver,
            )
            from runners.local_gliner import (
                gliner_worker_process as local_gliner_worker_process,
            )

            gliner_worker_process = local_gliner_worker_process
            gliner_inference_saver = local_gliner_inference_saver
        else:
            gliner_inference_saver = None
            if hardware_config in ["triton-server"]:
                from runners.triton import triton_worker_process as worker_process_func
            elif hardware_config in ["gcp-endpoint"]:
                from runners.gcp_endpoint import (
                    gcp_worker_process as worker_process_func,
                )
            elif hardware_config in ["azure-endpoint"]:
                from runners.azure_endpoint import (
                    azure_worker_process as worker_process_func,
                )
            elif hardware_config in ["vllm-api"]:
                from runners.vllm_endpoint import (
                    vllm_worker_process as worker_process_func,
                )
            elif hardware_config in ["serpro-llm"]:
                from runners.serpro_llm import (
                    serpro_llm_worker_process as worker_process_func,
                )
            else:
                worker_process_func = None

            gliner_worker_process = worker_process_func

        for _ in range(n_gliner_workers):
            print("GlinerRunner: creating process")
            p = mp.Process(
                target=gliner_worker_process,
                args=(
                    gliner_mname,
                    transcript_queue,
                    redo_queue,
                    result_queue,
                    hardware_config,
                    batch_size,
                    self.label_set_name,
                    max_tokens,
                    n_cpus,
                ),
            )
            print("GlinerRunner: starting process")
            p.start()
            print("GlinerRunner: started process")
            workers.append(p)

        if gliner_inference_saver is not None:
            saver_worker = mp.Process(
                target=gliner_inference_saver, args=(result_queue, redo_queue)
            )
            saver_worker.start()

        sequencer_worker = mp.Process(
            target=worker_sequence_workload,
            args=(transcript_queue, sqlite_path, running_flag, redo_queue),
        )
        sequencer_worker.start()

        self.initial_test(transcript_queue, result_queue, sqlite_path)

    def stop(self, max_wait: float = 8.0):
        print("Stopping NER agent...")
        self.running_flag.value = 0
        while self.running_flag.value == 1 and max_wait > 0:
            time.sleep(0.5)
            max_wait -= 0.5

    def initial_test(
        self, transcript_queue, results_queue, sqlite_path: str | None = None
    ):
        """
        Initial test to check if the model is working
        """
        transcript_text = (
            "Operador: Corpo de Bombeiros, em que posso ajudar?\n"
            "Solicitante: Moço, eu preciso de ajuda. Um rapaz aqui, ele bateu a cabeça, tá no chão e parece que não consegue levantar.\n"
            "Operador: Ele está consciente?\n"
            "Solicitante: Não sei ao certo, ele tá falando muito baixo, tá tonto, meio zonzo. E sangrando um pouco na testa.\n"
            "Operador: Entendi. Ele chegou a cair de algum lugar alto?\n"
            "Solicitante: Não, acho que ele escorregou e bateu a cabeça na parede. Mas foi uma pancada forte.\n"
            "Operador: Você consegue dizer onde estão?\n"
            "Solicitante: Aqui na BR-369, número 456, é numa loja 1445. Perto da parada, Parada Brasília.\n"
            "Operador: Certo, entendi. Ele se queixa de dor em mais algum lugar?\n"
            "Solicitante: Ele só reclama muito de dor na cabeça. Tá com a mão no rosto, dizendo que tá tonto.\n"
            "Operador: Tudo bem, peço que evite mexer muito nele. Deixe-o deitado até chegarmos. Algum ponto de referência?\n"
            "Solicitante: É bem ao lado da parada. Tô aqui fora da loja 1445. Dá pra ver de longe.\n"
            "Operador: Vamos a caminho. Se ele parar de responder ou se o sangramento aumentar, me ligue de volta, tá bom? Fique ao lado dele e tente acalmá-lo.\n"
            "Solicitante: Tá certo. Obrigado, tô aguardando vocês."
        )
        transcript_text2 = (
            "Operador: Corpo de Bombeiros, em que posso ajudar?\n"
            "Solicitante: Moço, eu preciso de ajuda. Um rapaz aqui, ele bateu a cabeça, tá no chão e e MORREU!\n"
            "Operador: Entendi. Solicitante: Aqui na BR-369, número 456, é numa loja 1445"
        )
        print(transcript_text)
        print("Extraindo entidades...\n")
        transcript_queue.put(("-1", -1, transcript_text))
        time.sleep(5)
        print(transcript_text2)
        print("Extraindo entidades...\n")
        transcript_queue.put(("-2", -1, transcript_text2))
        print("Testes iniciais terminados")

        try:
            with db.db_transaction() as db_conn:
                with db_conn.cursor() as cursor:
                    cursor.execute(
                        "DELETE FROM emergency_transcripts WHERE id_emergencia < %s", (0,)
                    )
                    cursor.execute(
                        "DELETE FROM resultados_inferencia WHERE id_emergencia < %s", (0,)
                    )
        except Exception as err:
            print(f"Erro ao limpar registros de teste no MariaDB: {err}", file=sys.stderr)