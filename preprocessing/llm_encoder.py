"""
preprocessing/llm_encoder.py
Frozen LLM encoding of node text descriptors → h̃ᵢˢᵉᵐ ∈ ℝᵈ'

Two LLM backends are supported:
  - vllm    : local model via vLLM framework (generation)
              HF AutoModel for embedding (from same local path)
  - openai  : OpenAI-compatible API for generation (GPT / DeepSeek)
              HF AutoModel for embedding (from VLLM_MODEL_PATH)

Config keys in cfg["sgd"]:
  llm_backend   : "vllm" | "openai"  (default: "vllm")
  llm_model     : HF hub name, used as fallback embedding model
  llm_model_path: local path to model weights (vLLM + HF embedding)
  llm_api_key   : API key (openai backend)
  llm_api_base  : API endpoint URL (openai backend)
  llm_api_model : model name sent to API, e.g. "gpt-4o" / "deepseek-chat"
  llm_device    : "cuda" | "cpu"

v3 changes:
  - query_partition_k()   uses DSS.Q_llm (build_partition_prompt)
  - compute_routing_priors() uses DSS.P_expert (routing_prior_from_embedding)
    as primary; LLM text query is fallback / override
"""

import os
import re
import json
import time
import torch
import numpy as np
from typing import List, Optional, Tuple

from models.dss import BaseDSS, get_dss

# Default local model path (override via cfg["sgd"]["llm_model_path"])
VLLM_MODEL_PATH = "/path/to/local-LLM/Llama-3.1-8B"

try:
    from transformers import AutoTokenizer, AutoModel
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False
    print("[LLMEncoder] transformers not installed. Run: pip install transformers accelerate")


# ─── Generation Backends ──────────────────────────────────────────────────────

class _VLLMGenerationBackend:
    """
    Text-generation backend using a local vLLM instance.
    Used for query_partition_k() and other free-form LLM queries.
    Embedding is handled separately by HF AutoModel.
    """

    def __init__(self, model_path: str, temperature: float = 0.0):
        try:
            from vllm import LLM, SamplingParams
            self._SamplingParams = SamplingParams
        except ImportError:
            raise ImportError(
                "vllm not installed. Run: pip install vllm\n"
                "Or set llm_backend: openai in your config."
            )
        print(f"[vLLM] Loading model from: {model_path} …")
        self._llm = LLM(
            model=model_path,
            trust_remote_code=True,
        )
        self._temperature = temperature
        print("[vLLM] Model ready.")

    def generate(self, prompt: str, max_new_tokens: int = 256) -> str:
        """Run chat-style generation, return raw text output."""
        conversation = [{"role": "user", "content": prompt.strip()}]
        sampling_params = self._SamplingParams(
            temperature=self._temperature,
            top_p=0.95,
            max_tokens=max_new_tokens,
        )
        t0 = time.perf_counter()
        outputs = self._llm.chat(conversation, sampling_params)
        dt = time.perf_counter() - t0

        mem_mb = 0
        if torch.cuda.is_available():
            mem_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
        print(f"[vLLM] Time: {dt:.2f}s | Peak GPU mem: {mem_mb:.0f} MB")

        if not outputs:
            return ""
        return outputs[0].outputs[0].text.strip()


class _APIGenerationBackend:
    """
    Text-generation backend using an OpenAI-compatible REST API.
    Compatible with: OpenAI GPT, DeepSeek, and any vLLM/Ollama server.

    Example config values:
      openai  : llm_api_base = https://api.openai.com/v1/chat/completions
                llm_api_model = gpt-4o
      deepseek: llm_api_base = https://api.deepseek.com/v1/chat/completions
                llm_api_model = deepseek-chat
    """

    def __init__(
        self,
        api_key: str,
        api_base: str,
        model_name: str,
        temperature: float = 0.0,
    ):
        import requests
        self._requests = requests
        self._api_key    = api_key
        self._api_base   = api_base
        self._model_name = model_name
        self._temperature = temperature
        print(f"[APIBackend] Using model={model_name} @ {api_base}")

    def generate(self, prompt: str, max_new_tokens: int = 256) -> str:
        """Call the OpenAI-compatible endpoint, return raw text output."""
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model":    self._model_name,
            "messages": [{"role": "user", "content": prompt.strip()}],
            "temperature": self._temperature,
            "max_tokens":  max_new_tokens,
            "stream": False,
        }
        try:
            resp = self._requests.post(
                self._api_base, headers=headers, json=payload, timeout=60
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            print(f"[APIBackend] Error: {e}")
            return ""


def _build_backend(cfg: dict):
    """
    Factory: return the right generation backend from config.
      cfg["sgd"]["llm_backend"]  : "vllm" | "openai"
    """
    backend_type = cfg["sgd"].get("llm_backend", "vllm").lower()
    model_path   = cfg["sgd"].get("llm_model_path") or VLLM_MODEL_PATH

    if backend_type == "vllm":
        return _VLLMGenerationBackend(model_path=model_path)

    elif backend_type in ("openai", "deepseek"):
        api_key    = cfg["sgd"].get("llm_api_key", "")
        api_base   = cfg["sgd"].get("llm_api_base", "")
        model_name = cfg["sgd"].get("llm_api_model", "gpt-4o")
        assert api_key,  "llm_api_key must be set for openai/deepseek backend"
        assert api_base, "llm_api_base must be set for openai/deepseek backend"
        return _APIGenerationBackend(
            api_key=api_key, api_base=api_base, model_name=model_name
        )

    else:
        raise ValueError(
            f"Unknown llm_backend '{backend_type}'. "
            "Choose from: vllm | openai | deepseek"
        )


# ─── LLMEncoder ───────────────────────────────────────────────────────────────

class LLMEncoder:
    """
    Frozen LLM encoder for semantic node embeddings.
    DSS-aware: uses DSS.build_partition_prompt() for Q_llm,
    and DSS.routing_prior_from_embedding() for P_expert hot-start.

    Embedding path (encode_nodes):
        Always uses HF AutoModel loaded from local model path.
        Results are cached to disk; the heavy load only happens once.

    Generation path (_llm_generate / query_partition_k):
        Dispatched to the configured backend (vLLM or API).
    """

    def __init__(self, cfg: dict, dss: Optional[BaseDSS] = None):
        self.cfg        = cfg
        self.dss        = dss or get_dss(cfg["data"].get("domain", "traffic"))
        self.embed_dim  = cfg["sgd"]["embed_dim"]
        self.device     = cfg["sgd"].get("llm_device", "cuda")
        self.cache_dir  = cfg["data"]["semantic_cache_dir"]
        os.makedirs(self.cache_dir, exist_ok=True)

        # Local model path for embedding (HF AutoModel)
        self._embed_model_path = (
            cfg["sgd"].get("llm_model_path") or VLLM_MODEL_PATH
        )

        # Lazy-loaded HF components (for embedding)
        self._model     = None
        self._tokenizer = None
        self._proj      = None

        # Generation backend (lazy-init: only needed if K_auto=True or explicit call)
        self._backend = None

    # ── Public API ────────────────────────────────────────────────────────────

    def encode_nodes(self, texts: List[str], dataset_name: str) -> np.ndarray:
        """Encode N node descriptors → (N, d') semantic embeddings. Cached."""
        cache_path = os.path.join(self.cache_dir, f"{dataset_name}_llm_embed.npy")
        if os.path.exists(cache_path):
            print(f"[LLMEncoder] Cache hit: {cache_path}")
            return np.load(cache_path)

        print(
            f"[LLMEncoder] Encoding {len(texts)} nodes "
            f"via HF AutoModel @ {self._embed_model_path} …"
        )
        self._load_embed_model()
        embeddings = self._batch_encode(texts)
        embeddings = self._project(embeddings)
        self._unload_embed_model()

        np.save(cache_path, embeddings)
        print(f"[LLMEncoder] Embeddings saved → {cache_path}")
        return embeddings

    def query_partition_k(
        self,
        semantic_distribution: dict,
    ) -> Tuple[int, List[str]]:
        """
        Ask LLM to determine K and semantic anchor labels.
        Uses DSS.build_partition_prompt() (Q_llm protocol).
        Returns: (K, anchor_labels)
        """
        prompt   = self.dss.build_partition_prompt(semantic_distribution)
        response = self._llm_generate(prompt, max_new_tokens=256)
        K, labels = self._parse_partition_response(response)
        min_k, max_k = self.dss.k_range
        K = max(min_k, min(max_k, K))
        return K, labels

    def compute_routing_priors(
        self,
        h_sem: np.ndarray,
        partition_masks: List[np.ndarray],
        sem_type_centroids: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Compute r⁰ₖ ∈ ℝᴹ for all K subgraphs:
            r⁰ₖ = softmax( P_expert[ argmax_sem_type(h̄ₖˢᵉᵐ) ] )
        Returns: (K, M) float32 routing priors
        """
        if sem_type_centroids is None:
            sem_type_centroids = self._encode_sem_type_centroids()

        K = len(partition_masks)
        M = 5
        priors = np.zeros((K, M), dtype=np.float32)
        for k, mask in enumerate(partition_masks):
            h_mean   = h_sem[mask].mean(axis=0)
            priors[k] = self.dss.routing_prior_from_embedding(
                h_mean, sem_type_centroids
            )
        return priors

    def encode_anchor_embeddings(self, anchor_labels: List[str]) -> np.ndarray:
        """Encode K semantic anchor labels → (K, d') anchor embeddings."""
        self._load_embed_model()
        embs = self._batch_encode(anchor_labels, batch_size=min(16, len(anchor_labels)))
        embs = self._project(embs)
        self._unload_embed_model()
        return embs

    # ── Embedding (HF AutoModel, always local) ────────────────────────────────

    def _load_embed_model(self):
        assert HF_AVAILABLE, "pip install transformers accelerate"
        print(f"[LLMEncoder] Loading embedding model: {self._embed_model_path} …")
        self._tokenizer = AutoTokenizer.from_pretrained(self._embed_model_path)
        self._tokenizer.pad_token = self._tokenizer.eos_token
        self._model = AutoModel.from_pretrained(
            self._embed_model_path,
            torch_dtype=torch.float16,
            device_map=self.device,
        ).eval()
        hidden_size = self._model.config.hidden_size
        self._proj  = torch.nn.Linear(
            hidden_size, self.embed_dim, bias=False
        ).to(self.device)
        torch.nn.init.xavier_uniform_(self._proj.weight)

    def _unload_embed_model(self):
        del self._model, self._tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._model = self._tokenizer = None

    def _batch_encode(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        all_embs = []
        for i in range(0, len(texts), batch_size):
            batch  = texts[i: i + batch_size]
            inputs = self._tokenizer(
                batch, return_tensors="pt", padding=True,
                truncation=True, max_length=256,
            ).to(self.device)
            with torch.no_grad():
                out = self._model(**inputs)
            hidden = out.last_hidden_state[:, -1, :].float()  # last token pooling
            all_embs.append(hidden.cpu().numpy())
            if (i // batch_size) % 10 == 0:
                print(f"  Encoded {min(i + batch_size, len(texts))}/{len(texts)}")
        return np.concatenate(all_embs, axis=0)

    def _project(self, embs: np.ndarray) -> np.ndarray:
        t = torch.tensor(embs, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            out = self._proj(t)
        return out.cpu().numpy().astype(np.float32)

    # ── Generation (dispatched to backend) ───────────────────────────────────

    def _llm_generate(self, prompt: str, max_new_tokens: int = 256) -> str:
        """Route text generation to the configured backend."""
        if self._backend is None:
            self._backend = _build_backend(self.cfg)
        return self._backend.generate(prompt, max_new_tokens=max_new_tokens)

    # ── Semantic type centroid encoding ───────────────────────────────────────

    def _encode_sem_type_centroids(self) -> np.ndarray:
        """
        Encode DSS semantic type labels → centroid embeddings (K_sem, d').
        Cached per domain.
        """
        domain    = self.dss.DOMAIN
        cache_key = os.path.join(
            self.cache_dir, f"{domain}_sem_type_centroids.npy"
        )
        if os.path.exists(cache_key):
            return np.load(cache_key)

        type_labels = self.dss.describe_semantic_types()
        type_descs  = [
            f"A node of semantic type: {label}. Domain: {domain}."
            for label in type_labels
        ]
        self._load_embed_model()
        embs = self._batch_encode(type_descs, batch_size=len(type_descs))
        embs = self._project(embs)
        self._unload_embed_model()

        np.save(cache_key, embs)
        return embs

    # ── Response parsers ──────────────────────────────────────────────────────

    def _parse_partition_response(self, response: str) -> Tuple[int, List[str]]:
        try:
            # Accept both raw JSON and ```json ... ``` fenced blocks
            match = re.search(r"```json(.*?)```", response, re.DOTALL)
            text  = match.group(1) if match else response
            start = text.find("{")
            end   = text.rfind("}") + 1
            data  = json.loads(text[start:end])
            K     = int(data["K"])
            labels = [str(l) for l in data["labels"]]
            assert len(labels) == K
            return K, labels
        except Exception as e:
            print(f"[LLMEncoder] Partition parse failed: {e}. Using K from config.")
            K = self.cfg["sgd"]["K"]
            return K, [f"{self.dss.DOMAIN}_group_{i}" for i in range(K)]