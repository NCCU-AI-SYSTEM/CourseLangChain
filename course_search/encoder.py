"""The query encoder: contract.yaml's v4_embed_model, with the prefix the documents were not given.

CourseDataPrep (prep.v4.encoder) encodes the documents of the same model without a prefix;
queries get the e5 Instruct prefix. Device and precision come from course_search.device
(float16 on cuda, float32 on cpu).

From scheduling_test v5.0（2dd2834） src/retrievers/encoders.py, reduced to the model the
release ships and to queries.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EncoderSpec:
    name: str        # the name course_struct.db's embedding table uses
    hf_id: str
    query_prefix: str = ""
    max_len: int = 512


SPECS: dict[str, EncoderSpec] = {s.hf_id: s for s in [
    EncoderSpec("e5-large-instruct", "intfloat/multilingual-e5-large-instruct",
                query_prefix="Instruct: 根據學生的選課需求，找出內容符合的大學課程\nQuery: "),
]}


def spec_for(hf_id: str) -> EncoderSpec:
    if hf_id not in SPECS:
        raise ValueError(f"contract.yaml v4_embed_model {hf_id!r} has no query encoder spec in "
                         "course_search.encoder; add its query prefix together with the contract change")
    return SPECS[hf_id]


class Encoder:
    def __init__(self, spec: EncoderSpec, device: str, dtype: str):
        import torch
        from sentence_transformers import SentenceTransformer

        self.spec = spec
        self.model = SentenceTransformer(spec.hf_id, device=device,
                                         model_kwargs={"torch_dtype": getattr(torch, dtype)})
        self.model.max_seq_length = spec.max_len

    def encode_queries(self, queries: list[str], batch_size: int = 64) -> np.ndarray:
        return self.model.encode([self.spec.query_prefix + q for q in queries], batch_size=batch_size,
                                 normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
