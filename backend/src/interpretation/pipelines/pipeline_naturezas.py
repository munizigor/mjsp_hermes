import json
import os
import sys
import time
from typing import List
from collections import defaultdict

from model_runners.templates import (
    user_template_with_schema,
    user_template_with_involv_schema,
    EmergencyInterpretationA,
    NaturezaOcorrenciaA,
    prompt_b_template,
    EnvolvimentosEmergencia,
    naturezas_vec,
    naturezas_path
)
from model_runners.embedding_stores import EmbeddingStore, naturezas_dump_path
from nlp.substr_models import RobustBM25Model
from pipelines.base_api_runner import RemoteInferenceAPIRunner

env_vals = {
    rawline.split("=")[0]: rawline.split("=")[1].rstrip("\n")
    for rawline in open("/.env", "r").read().split("\n")
    if "=" in rawline
}
for k, v in env_vals.items():
    os.environ[k] = v


script_dir = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(script_dir)))

class PipelineNaturezasAPI(RemoteInferenceAPIRunner):
    """
    Runner que encapsula chamadas á API de geração de texto para determinar naturezas de ocorrencia.

    Responsabilidades:
    - Expor métodos de alto nível usados pelo fluxo de interpretação do projeto:
        - create_interpretation_a: extrai descrição breve e observações de transcrições
        - create_interpretation_b: escolhe a natureza da ocorrência baseado em candidatos

    Observação sobre paralelismo:
    - `supports_parallel` retorna True (o runner foi projetado para permitir chamadas paralelas).
    """

    system_prompt = "Você é um assistente que sempre responde estritamente no formato JSON especificado."

    def __init__(self, model_name: str, emb_model: str, client_type="azure-api", embedding_device="cpu", nat_dump_path=naturezas_dump_path):
        """
        Inicializa o runner para o `model_name` especificado.

        Args:
            model_name (str): nome do modelo conforme configurado nas variáveis de ambiente
        Raises:
            KeyError: se qualquer variável de ambiente esperada não existir
            KeyError: se `model_name` não estiver presente em `azure_context_lengths`
        """
        super().__init__(model_name, client_type)
        if os.path.exists(nat_dump_path):
            self.embedding_store = EmbeddingStore.load_store(
                nat_dump_path, model_name=emb_model, backend=embedding_device
            )
        else:
            print(
                f"Naturezas cache não encontrado em {nat_dump_path}, criando novo.",
                file=sys.stderr,
            )
            self.embedding_store = EmbeddingStore(model_name=emb_model, backend=embedding_device)
        self.emb_model = self.embedding_store.model_name

        self.embedding_store.add_documents(naturezas_vec)
        self.embedding_store.persist(nat_dump_path)

    def supports_parallel(self):
        """
        Indica se o runner suporta execução em paralelo.
        Retorno:
            bool: True se suportado.
        """
        return True

    def create_interpretation_a(self, transcriptions: List[str]):
        """
        Fluxo de alto-nível que cria interpretações (tipo A) para uma lista de transcrições.

        Args:
            transcriptions (List[str]): lista de strings com transcrições

        Retorna:
            List[tuple]: cada item é (resultado_dict_or_None, meta)
                - resultado_dict (se não None) deve conter:
                    'descricao_breve', 'outras_observacoes'
                - meta contém campos:
                    processing_time, no_gpu_time, input_tokens, output_tokens, model_name, etc.
        """
        cpu_start = time.time()
        user_prompts = [
            user_template_with_schema.replace("[[[[transcript_content]]]]", t)
            for t in transcriptions
        ]

        results = self.extract_multiple_structured(
            user_prompts, EmergencyInterpretationA
        )
        results2 = []
        max_inf_time = max([tp[-2] for tp in results])
        for structured_resp, tokens1, tokens2, inf_time, raw in results:
            no_gpu_time = time.time() - cpu_start - max_inf_time
            if structured_resp is not None:
                r_dict = {
                    "descricao_breve": structured_resp.descricao_breve,
                    "outras_observacoes": structured_resp.outras_observacoes,
                    # "ponto_de_referencia": structured_resp.ponto_de_referencia,
                    # "nome_do_solicitante": structured_resp.nome_do_solicitante,
                }

                try:
                    r_dict["ponto_de_referencia"] = structured_resp.ponto_de_referencia
                except Exception as err:
                    r_dict["ponto_de_referencia"] = None

                try:
                    r_dict["nome_do_solicitante"] = structured_resp.nome_do_solicitante
                except Exception as err:
                    r_dict["nome_do_solicitante"] = None

                # print(f"Input tokens: {input_tokens}, Output tokens: {output_tokens}")
                meta = {
                    "meta": {
                        "processing_time": inf_time,
                        "no_gpu_time": no_gpu_time,
                        "input_tokens": tokens1,
                        "output_tokens": tokens2,
                        "model_name": self.model_name,
                    }
                }
                results2.append((r_dict, meta))
            else:
                meta = {
                    "meta": {
                        "message": str(raw),
                        "processing_time": inf_time,
                        "no_gpu_time": no_gpu_time,
                        "error": """Error at extract_multiple_structured from 
                        PipelineNaturezasAPI.create_interpretation_a. """,
                        "input_tokens": tokens1,
                        "output_tokens": tokens2,
                        "model_name": self.model_name,
                    }
                }
                print("Error metadata:", file=sys.stderr)
                print(meta, file=sys.stderr)
                results2.append((None, meta))

        return results2
    
    def find_similar_natures(self, descs: List[str], max_n: int = 24, transcripts: List[str] = []):
        similares = self.embedding_store.search(descs)
        for desc, res in similares.items():
            res["sims_dict"] = res["sims_dict"][:max_n]
        return similares

    def create_interpretation_b(self, transcriptions: List[str], classification_lists):
        """
        Fluxo que decide a 'natureza da ocorrencia' baseado em uma lista de candidatos.

        Args:
            transcriptions (List[str]): lista de transcrições
            classification_lists: lista paralela com candidatos (formato esperado pelo template)

        Retorna:
            List[tuple]: cada item é (natureza_nome_or_None, meta)
                - natureza_nome_or_None: string com nome da natureza ou None
                - meta: dicionário com métricas, tokens e mensagens de erro (se houver)
        """

        cpu_start = time.time()
        user_prompts = []
        indexings = []
        for transcription, classifications in zip(transcriptions, classification_lists):
            classifications_indexed = {
                n + 1: c for n, c in enumerate([x for s, x in classifications])
            }
            classifications_json = json.dumps(
                classifications_indexed, ensure_ascii=False
            )

            user_prompt = prompt_b_template.replace(
                "naturezas_similares", classifications_json
            ).replace("[[[[transcript_content]]]]", transcription)
            user_prompts.append(user_prompt)
            indexings.append(classifications_indexed)

        results = self.extract_multiple_structured(user_prompts, NaturezaOcorrenciaA)
        max_inf_time = max([tp[-2] for tp in results])
        results2 = []

        request_idx = 0
        for structured_resp, tokens1, tokens2, inf_time, raw in results:
            classifications_indexed = indexings[request_idx]
            request_idx += 1
            no_gpu_time = time.time() - cpu_start - max_inf_time
            meta = {
                "meta": {
                    "processing_time": inf_time,
                    "no_gpu_time": no_gpu_time,
                    "input_tokens": tokens1,
                    "output_tokens": tokens2,
                    "model_name": self.model_name,
                }
            }
            if structured_resp is not None:
                try:
                    nat_id = structured_resp.natureza_da_ocorrencia_indice
                    meta["meta"]["nat_id"] = nat_id
                except Exception as err:
                    print("Natureza ocorrencia inválida:" + str(err), file=sys.stderr)
                    meta["meta"]["message"] = str(raw)
                    meta["meta"]["error"] = err
                    meta["meta"][
                        "where"
                    ] = "Error at nat_id = structured_resp.natureza_da_ocorrencia_indice"
                    results2.append((raw, meta))

                # print('natureza_correta', nat_id)
                if nat_id in classifications_indexed:
                    nat_name = classifications_indexed[nat_id]
                else:
                    nat_name = None

                results2.append((nat_name, meta))
            else:
                meta["meta"]["message"] = str(raw)
                meta["meta"][
                    "error"
                ] = """Error at extract_multiple_structured from 
                    PipelineNaturezasAPI.create_interpretation_a."""
                results2.append((None, meta))
        return results2

    def create_envolvimentos(self, transcriptions: List[str]):
        """
        Fluxo de alto-nível que cria envolvimentos para uma lista de transcrições.

        Args:
            transcriptions (List[str]): lista de strings com transcrições

        Retorna:
            List[tuple]: cada item é (resultado_dict_or_None, meta)
                - resultado_dict (se não None) deve conter:
                    'envolvimentos_emergencia' (dict)
                - meta contém campos:
                    processing_time, no_gpu_time, input_tokens, output_tokens, model_name, etc.
        """
        cpu_start = time.time()
        user_prompts = [
            user_template_with_involv_schema.replace("[[[[transcript_content]]]]", t)
            for t in transcriptions
        ]

        results = self.extract_multiple_structured(
            user_prompts, EnvolvimentosEmergencia
        )
        results2 = []
        max_inf_time = max([tp[-2] for tp in results])
        for structured_resp, tokens1, tokens2, inf_time, raw in results:
            no_gpu_time = time.time() - cpu_start - max_inf_time
            if structured_resp is not None:
                envolvimentos = structured_resp.envolvimentos
                # convert envolvimentos to json-compat dict
                envolvimentos_dicts = [e.model_dump() for e in envolvimentos]
                for e in envolvimentos_dicts:
                    print(e, file=sys.stderr)

                r_dict = {
                    "envolvimentos_emergencia": envolvimentos_dicts,
                }

                # print(f"Input tokens: {input_tokens}, Output tokens: {output_tokens}")
                meta = {
                    "meta": {
                        "processing_time": inf_time,
                        "no_gpu_time": no_gpu_time,
                        "input_tokens": tokens1,
                        "output_tokens": tokens2,
                        "model_name": self.model_name,
                    }
                }
                print("Nova interpretação de envolvimentos:", r_dict, file=sys.stderr)
                print(meta, file=sys.stderr)
                results2.append((r_dict, meta))
            else:
                meta = {
                    "meta": {
                        "message": str(raw),
                        "processing_time": inf_time,
                        "no_gpu_time": no_gpu_time,
                        "error": """Error at extract_multiple_structured from 
                        PipelineNaturezasAPI.create_envolvimentos. """,
                        "input_tokens": tokens1,
                        "output_tokens": tokens2,
                        "model_name": self.model_name,
                    }
                }
                print("Error metadata:", file=sys.stderr)
                print(meta, file=sys.stderr)
                results2.append((None, meta))

        return results2




class PipelineNaturezasAPIb25(PipelineNaturezasAPI):
    def __init__(self, model_name: str, emb_model: str, client_type="azure-api", embedding_device="cpu", 
            nat_dump_path=naturezas_dump_path):
        super().__init__(model_name, emb_model, client_type, embedding_device, nat_dump_path)
        self.bm_model_path = naturezas_path+".bm25_indexing"
        if os.path.exists(self.bm_model_path):
            print(f"Loading BM25 Model from {self.bm_model_path}")
            self.bm25 = RobustBM25Model()
            self.bm25.load(self.bm_model_path)
        else:
            print(f"Training new BM25 Model to {self.bm_model_path}")
            self.bm25 = RobustBM25Model()
            self.bm25.fit(naturezas_vec)
            self.bm25.save(self.bm_model_path)
    
    def find_similar_natures(self, descs: List[str], max_n: int = 24, bm25_weight: float = 0.1, verbose=True, transcripts: List[str] = []):
        assert len(transcripts) > 0, "transcripts must be provided"
        assert len(transcripts) == len(descs), "transcripts must have same length as descs"
        desc_to_script = {desc: script for desc, script in zip(descs, transcripts)}
        semantic_weight = 1.0 - bm25_weight
        similares = self.embedding_store.search(descs)
        if verbose:
            print(f"semantic_weight={semantic_weight}, bm25_weight={bm25_weight}")
        for desc, res in similares.items():
            if bm25_weight > 0:
                script = desc_to_script[desc]
                bm25_sims = self.bm25.predict_similarity(f"{desc}\n{script}")
            else:
                #any_str -> 0.0
                bm25_sims = defaultdict(lambda : 0.0)
            for idx in range(len(res["sims_dict"])):
                doc = res["sims_dict"][idx][1]
                bm25_sim = bm25_sims[doc]
                semantic_sim = res["sims_dict"][idx][0]
                new_sim = bm25_sim * bm25_weight + semantic_sim * semantic_weight
                res["sims_dict"][idx] = (new_sim, doc)
            
            res["sims_dict"].sort(key=lambda x: x[0], reverse=True)
            if len(res["sims_dict"]) > max_n:
                res["sims_dict"] = res["sims_dict"][:max_n]
            
            if verbose:
                print(f"Similarities to {desc}")
                to_print = res["sims_dict"] if len(res["sims_dict"]) < 12 else res["sims_dict"][:12]
                for sim, doc in to_print:
                    bm25_sim = bm25_sims[doc]
                    original_semantic = (sim - bm25_sim * bm25_weight) / semantic_weight if semantic_weight > 0 else 0
                    print(f"\t{doc}: semantic={original_semantic:.4f}, bm25={bm25_sim:.4f}, final={sim:.4f}")
        return similares

def connection_test(hardware_config, emb_model, model_name=None):
    # Bloco de demonstração: executa interpretações de exemplo quando o arquivo é executado diretamente.
    transcript_text = "Operador: Corpo de Bombeiros, em que posso ajudar?\nSolicitante: Moço, eu preciso de ajuda. Um rapaz aqui, ele bateu a cabeça, tá no chão e parece que não consegue levantar.\nOperador: Ele está consciente?\nSolicitante: Não sei ao certo, ele tá falando muito baixo, tá tonto, meio zonzo. E sangrando um pouco na testa.\nOperador: Entendi. Ele chegou a cair de algum lugar alto?\nSolicitante: Não, acho que ele escorregou e bateu a cabeça na parede. Mas foi uma pancada forte.\nOperador: Você consegue dizer onde estão?\nSolicitante: Aqui na BR-369, número 456, é numa loja 1445. Perto da parada, Parada Brasília.\nOperador: Certo, entendi. Ele se queixa de dor em mais algum lugar?\nSolicitante: Ele só reclama muito de dor na cabeça. Tá com a mão no rosto, dizendo que tá tonto.\nOperador: Tudo bem, peço que evite mexer muito nele. Deixe-o deitado até chegarmos. Algum ponto de referência?\nSolicitante: É bem ao lado da parada. Tô aqui fora da loja 1445. Dá pra ver de longe.\nOperador: Vamos a caminho. Se ele parar de responder ou se o sangramento aumentar, me ligue de volta, tá bom? Fique ao lado dele e tente acalmá-lo.\nSolicitante: Tá certo. Obrigado, tô aguardando vocês."
    transcript_text2 = "Operador: Corpo de Bombeiros, em que posso ajudar?\nSolicitante: Moço, eu preciso de ajuda. Um rapaz aqui, ele bateu a cabeça, tá no chão e  e MORREU!\nOperador: Entendi. Solicitante: Aqui na BR-369, número 456, é numa loja 1445"
    
    if hardware_config == "serpro-llm":
        client_types = [
            ("gemma-4-31b-it-vllm", hardware_config),
            ("deepseek-v4-flash", hardware_config),
            ("gpt-oss-120b", hardware_config),
            ("mistral-small-4-119b", hardware_config),
            ("qwen3.6-35b", hardware_config),
        ]
    else:
        client_types = [
            (model_name, hardware_config),
        ]

    for model_name, client_type in client_types:
        print(
            f"\n\n--- Testing PipelineNaturezasAPI with client_type={client_type} and model={model_name} ---\n"
        )
        interpreter = PipelineNaturezasAPI(model_name, emb_model, client_type=client_type)
        user_prompts = [
            user_template_with_schema.replace(
                "[[[[transcript_content]]]]", transcript_text
            ),
            user_template_with_schema.replace(
                "[[[[transcript_content]]]]", transcript_text2
            ),
        ]
        resps = interpreter.extract_multiple_structured(
            user_prompts, EmergencyInterpretationA
        )
        for structured_resp, tokens1, tokens2, inf_time, raw in resps:
            print(structured_resp)
            print(inf_time, tokens1, tokens2)

if __name__ == "__main__":
    connection_test("serpro-llm")
