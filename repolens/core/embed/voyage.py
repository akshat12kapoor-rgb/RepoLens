"""Voyage AI embeddings (`voyage-code-3`) -- the recommended provider.

Code-tuned and asymmetric: documents and queries are encoded with different
`input_type` hints, which measurably helps retrieval over encoding both the
same way. Uses urllib rather than adding an HTTP dependency.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

import numpy as np

from repolens.core.embed.base import normalize

ENDPOINT = "https://api.voyageai.com/v1/embeddings"
MAX_BATCH = 128
MAX_RETRIES = 4


class VoyageEmbeddings:
    # A code-tuned transformer earns a full vote.
    default_weight = 1.0

    def __init__(self, model: str = "voyage-code-3", api_key: str | None = None,
                 dim: int = 1024):
        self.api_key = api_key or os.environ.get("VOYAGE_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("VOYAGE_API_KEY is not set")
        self.model_id = f"voyage/{model}"
        self._model = model
        self.dim = dim

    def _call(self, texts: list[str], input_type: str) -> np.ndarray:
        payload = json.dumps(
            {"input": texts, "model": self._model, "input_type": input_type,
             "output_dimension": self.dim}
        ).encode()
        req = urllib.request.Request(
            ENDPOINT, data=payload,
            headers={"Authorization": f"Bearer {self.api_key}",
                     "Content-Type": "application/json"},
        )
        for attempt in range(MAX_RETRIES):
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    body = json.loads(resp.read())
                break
            except urllib.error.HTTPError as exc:
                # 429 and 5xx are worth retrying; a 400 means the batch is bad.
                if exc.code not in (429, 500, 502, 503, 504) or attempt == MAX_RETRIES - 1:
                    raise
                time.sleep(2**attempt)
            except urllib.error.URLError:
                if attempt == MAX_RETRIES - 1:
                    raise
                time.sleep(2**attempt)
        ordered = sorted(body["data"], key=lambda d: d["index"])
        return normalize(np.asarray([d["embedding"] for d in ordered], dtype=np.float32))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        out = [self._call(texts[i : i + MAX_BATCH], "document")
               for i in range(0, len(texts), MAX_BATCH)]
        return np.vstack(out)

    def embed_query(self, text: str) -> np.ndarray:
        return self._call([text], "query")[0]
