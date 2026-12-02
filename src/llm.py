"""LLM backends.

openai : any OpenAI-compatible /v1/chat/completions endpoint (vLLM, Ollama, LM Studio, TGI...)
mock   : replays fixed replies from a directory (for testing the harness without a model)

All calls are cached on disk by a hash of (model, messages, params), so re-running the grid
never re-queries finished generations.
"""
import hashlib, json, os, time
import requests


class LLM:
    def __init__(self, cfg, cache_dir):
        self.cfg = cfg
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)

    def _key(self, messages, params):
        blob = json.dumps({"model": self.cfg.get("model"), "messages": messages, "params": params},
                          sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode()).hexdigest()[:24]

    def chat(self, messages, stage, seed, temperature=None, max_tokens=None):
        params = {"temperature": self.cfg.get("temperature", 0.7) if temperature is None else temperature,
                  "max_tokens": max_tokens or self.cfg.get("max_tokens", 4096), "seed": seed, "stage": stage}
        key = self._key(messages, params)
        path = os.path.join(self.cache_dir, key + ".json")
        if os.path.exists(path):
            return json.load(open(path))["reply"]
        t0 = time.time()
        if self.cfg["backend"] == "mock":
            reply = self._mock(stage)
        else:
            reply = self._openai(messages, params)
        json.dump({"reply": reply, "params": params, "seconds": round(time.time() - t0, 2),
                   "model": self.cfg.get("model")}, open(path, "w"), ensure_ascii=False, indent=1)
        return reply

    def _openai(self, messages, params):
        url = self.cfg["base_url"].rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        key_env = self.cfg.get("api_key_env")
        if key_env and os.environ.get(key_env):
            headers["Authorization"] = "Bearer " + os.environ[key_env]
        body = {"model": self.cfg["model"], "messages": messages, "temperature": params["temperature"],
                "max_tokens": params["max_tokens"], "seed": params["seed"]}
        last = None
        for attempt in range(5):
            try:
                r = requests.post(url, headers=headers, json=body, timeout=self.cfg.get("timeout_s", 600))
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"]
            except Exception as e:  # network hiccups, server restarts
                last = e
                time.sleep(5 * (attempt + 1))
        raise RuntimeError(f"LLM call failed after retries: {last}")

    def _mock(self, stage):
        """Mock replies: <mock_dir>/<stage>.txt, e.g. stage_a.txt, stage_b.txt, repair.txt."""
        p = os.path.join(self.cfg["mock_dir"], stage + ".txt")
        return open(p, encoding="utf-8").read()
