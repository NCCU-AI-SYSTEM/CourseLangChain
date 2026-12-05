"""Qwen3-Reranker-0.6B: relevance = P("yes") at the answer token (Qwen3-Reranker model card).

Only loaded when course_search.device turns reranking on (cuda with enough free VRAM): on
CPU it takes about 8 s for the top 20. The v5 setting reranks the top 20 at 512 tokens; v5
measured the same quality as 1536 and 75 ms less (ROADMAP §7).

From scheduling_test v5.0（2dd2834） src/rerankers/models.py (QwenReranker only).
"""

from __future__ import annotations

INSTRUCTION = "根據學生的選課需求，判斷這門大學課程的內容是否符合學生想學的東西"


class QwenReranker:
    _PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
               "and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n"
               "<|im_start|>user\n")
    _SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(self, size: str = "0.6B", max_len: int = 512, batch_size: int = 8, device: str = "cuda"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        hf = f"Qwen/Qwen3-Reranker-{size}"
        self.name = f"qwen3-rerank-{size.lower()}"
        self.tok = AutoTokenizer.from_pretrained(hf, padding_side="left")
        dtype = torch.float16 if device == "cuda" else torch.float32  # fp16 matmuls are slow on CPU
        self.model = AutoModelForCausalLM.from_pretrained(hf, torch_dtype=dtype).to(device).eval()
        self.device = device
        self.yes = self.tok.convert_tokens_to_ids("yes")
        self.no = self.tok.convert_tokens_to_ids("no")
        self.max_len = max_len
        self.batch_size = batch_size
        self.torch = torch
        self.pre = self.tok.encode(self._PREFIX, add_special_tokens=False)
        self.suf = self.tok.encode(self._SUFFIX, add_special_tokens=False)

    def _encode(self, query: str, doc: str) -> list[int]:
        body = self.tok.encode(f"<Instruct>: {INSTRUCTION}\n<Query>: {query}\n<Document>: {doc}",
                               add_special_tokens=False)
        body = body[: self.max_len - len(self.pre) - len(self.suf)]
        return self.pre + body + self.suf

    def score(self, query: str, docs: list[str]) -> list[float]:
        torch = self.torch
        out: list[float] = []
        for i in range(0, len(docs), self.batch_size):
            ids = [self._encode(query, d) for d in docs[i:i + self.batch_size]]
            batch = self.tok.pad({"input_ids": ids}, padding=True, return_tensors="pt").to(self.device)
            with torch.no_grad():
                # only the last position is scored; logits_to_keep=1 avoids a (batch, seq, 151k) tensor
                logits = self.model(**batch, logits_to_keep=1).logits[:, -1, :]
            pair = torch.stack([logits[:, self.no], logits[:, self.yes]], dim=1).float()
            out.extend(torch.softmax(pair, dim=1)[:, 1].tolist())
        return out
