"""CPU-only inference for the pinned MiniLM encoder and Orchestrix checkpoints."""
from pathlib import Path
from functools import lru_cache
from collections import deque
from threading import Lock
import numpy as np
from core.config import settings


class Encoder:
    def __init__(self, directory):
        from tokenizers import Tokenizer
        from safetensors.numpy import load_file
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.no_padding()
        self.weights = load_file(str(directory / "model.safetensors"))

    def embed_text(self, text):
        w = self.weights
        ids = self.tokenizer.encode(text).ids
        n = len(ids)

        def norm(x, key):
            x = x - x.mean(-1, keepdims=True)
            x /= np.sqrt((x*x).mean(-1, keepdims=True) + 1e-12)
            return x*w[key+".weight"] + w[key+".bias"]

        def dense(x, key):
            return x @ w[key+".weight"].T + w[key+".bias"]

        x = norm(w["embeddings.word_embeddings.weight"][ids] +
                 w["embeddings.token_type_embeddings.weight"][0] +
                 w["embeddings.position_embeddings.weight"][:n], "embeddings.LayerNorm")
        for i in range(6):
            base = f"encoder.layer.{i}."
            att = base+"attention."
            q, k, v = [dense(x, att+"self."+key).reshape(n,12,32).transpose(1,0,2)
                       for key in ("query","key","value")]
            scores = (q @ k.transpose(0,2,1)) / np.float32(32**0.5)
            probs = np.exp(scores-scores.max(-1,keepdims=True))
            probs /= probs.sum(-1,keepdims=True)
            context = (probs @ v).transpose(1,0,2).reshape(n,384)
            x = norm(x+dense(context,att+"output.dense"),att+"output.LayerNorm")
            z = dense(x,base+"intermediate.dense")
            # GELU using a polynomial approximation of erf.
            a = np.abs(z) / np.float32(2**0.5)
            t = 1 / (1 + 0.3275911*a)
            poly = ((((1.061405429*t-1.453152027)*t+1.421413741)*t-0.284496736)*t+0.254829592)*t
            z = 0.5*z*(1+np.sign(z)*(1-poly*np.exp(-a*a)))
            x = norm(x+dense(z,base+"output.dense"),base+"output.LayerNorm")
        pooled = x.mean(0)
        return pooled / max(np.linalg.norm(pooled), 1e-12)


class Registry:
    def __init__(self):
        self.models = {}
        self.is_loaded = False

    def load_all_weights(self):
        import h5py
        for file in sorted(Path(settings.EVALUATOR_WEIGHTS_DIR).glob("*.weights.h5")):
            with h5py.File(file) as f:
                layers = [f["layers"][k]["vars"] for k in f["layers"] if k.startswith("dense")]
                self.models[file.name.removesuffix(".weights.h5")] = [
                    (l.attrs["name"], l["0"][:], l["1"][:]) for l in layers]
        if len(self.models) != 15:
            raise RuntimeError("Missing evaluator weights")
        self.is_loaded = True

    def predict_all(self, prompt_embedding):
        results = []
        for name, layers in self.models.items():
            x = prompt_embedding.reshape(-1)
            for _, w, b in layers[:2]:
                x = np.maximum(0, x @ w + b)
            raw = {key:float((x @ w+b)[0]) for key,w,b in layers[2:]}
            results.append(dict(model_name=name, **{k:round(v,4) for k,v in raw.items()},
                                predicted_tokens=round(max(0.,float(np.expm1(raw["log_tokens"]))),1)))
        return results


class MemoryCache:
    def __init__(self):
        self.entries = deque(maxlen=256)
        self.lock = Lock()
        self.client = self

    def lookup(self, vector, scope=None):
        with self.lock:
            matches = ((float(vector @ v), data) for v,data in self.entries
                       if data["metadata"]["scope"] == scope)
            score, data = max(matches, key=lambda pair:pair[0], default=(-1,None))
        if score >= settings.SEMANTIC_CACHE_SIMILARITY_THRESHOLD:
            return data, score

    def store(self, prompt, vector, text, model, metadata):
        with self.lock:
            self.entries.append((vector, dict(response_text=text, selected_model=model, metadata=metadata)))
        return True


@lru_cache
def encoder():
    return Encoder(Path(settings.MINILM_DIR))


@lru_cache
def registry():
    return Registry()


@lru_cache
def cache():
    return MemoryCache()
