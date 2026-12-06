"""The search service: load one release once, then plan and search each query.

Startup refuses to serve when the release cannot be searched correctly:
- the stored documents (v4.doc.doc, the texts the vectors were built from, in catalogue order)
  do not hash to v4.meta embedding_text_hash: the catalogue loaded here is not the one the
  vectors are aligned with;
- the vectors' model (v4.meta embedding_hf_id) is not contract.yaml's v4_embed_model.

The reranker reads the stored texts too, not doc_text() recomputed from the rows: rows that tie
on week come back from PostgreSQL in another order than at build time, so the recomputed text
can differ (course_search.store).

The device and reranking choice (course_search.device) and its reason are logged and kept on
the instance (runtime) for the health check.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from dataclasses import dataclass

from course_search.device import Runtime, runtime as choose_runtime
from course_search.encoder import Encoder, spec_for
from course_search.identity import from_profile
from course_search.pipeline import Config, Hit, V4Search
from course_search.planner import Plan
from course_search.planner_open import plan_open
from course_search.profile import from_session_profile
from course_search.store import StructBundle, load_struct_pg

logger = logging.getLogger(__name__)


class ReleaseMismatch(RuntimeError):
    """The loaded v4 schema does not match this code or contract.yaml; refuse to serve."""


def text_hash(texts: list[str]) -> str:
    """Same as CourseDataPrep prep.v4.build_runtime.text_hash."""
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode("utf-8", "replace"))
    return h.hexdigest()[:16]


def check_release(bundle: StructBundle, model_name: str, hf_id: str, texts: list[str]) -> None:
    meta = bundle.meta
    stored_id = meta.get(f"embedding_hf_id:{model_name}")
    if stored_id != hf_id:
        raise ReleaseMismatch(f"v4 vectors are {stored_id!r}, contract.yaml v4_embed_model is {hf_id!r}")
    stored, here = meta.get(f"embedding_text_hash:{model_name}"), text_hash(texts)
    if stored != here:
        raise ReleaseMismatch(
            f"v4 document text hash {stored!r} differs from the loaded documents ({here!r}): the catalogue "
            "here is not the one the vectors were built for")


@dataclass
class Result:
    plan: Plan
    hits: list[Hit]
    notice: str          # e.g. 黃琴唐、徐漢陽 這學期沒開統計學 (named_teacher_missing)
    planner_error: str   # the planner reply failed; the search ran on the raw query and the rules


class CourseSearch:
    def __init__(self, bundle: StructBundle, search: V4Search, rt: Runtime, planner_model: str):
        self.bundle, self.search_impl, self.runtime, self.planner_model = bundle, search, rt, planner_model
        self.units = {c.course.unit for c in bundle.catalog if c.course.unit}
        self.pos = {c.course_id: i for i, c in enumerate(bundle.catalog)}
        self._lock = threading.Lock()   # V4Search keeps per-query state (timing, last_notice)

    @classmethod
    def load(cls, dsn: str, hf_id: str, planner_model: str, device: str = "auto", rerank: str = "auto",
             encoder=None, reranker=None) -> "CourseSearch":
        """encoder / reranker are for tests; normally they are built from the runtime choice."""
        rt = choose_runtime(device, rerank)
        logger.info("course_search runtime: %s", rt.reason)
        spec = spec_for(hf_id)
        bundle = load_struct_pg(dsn, embedding_models=(spec.name,))
        missing = [c.course_id for c in bundle.catalog if c.course_id not in bundle.doc_texts]
        if missing:
            raise ReleaseMismatch(f"{len(missing)} courses have no v4.doc row, e.g. {missing[:3]}")
        texts = [bundle.doc_texts[c.course_id] for c in bundle.catalog]
        check_release(bundle, spec.name, hf_id, texts)
        if encoder is None:
            encoder = Encoder(spec, rt.device, rt.dtype)
        if reranker is None and rt.rerank:
            from course_search.reranker import QwenReranker

            reranker = QwenReranker("0.6B", max_len=512, device=rt.device)
        search = V4Search(bundle.catalog, encoder, reranker, bundle.aspects,
                          doc_fn=lambda c: bundle.doc_texts[c.course_id], offerings=bundle.offerings,
                          doc_emb=bundle.embeddings[spec.name], aliases=bundle.aliases, assess=bundle.assess)
        logger.info("course_search loaded %d courses, semester %s", len(bundle.catalog),
                    bundle.meta.get("semester"))
        return cls(bundle, search, rt, planner_model)

    @property
    def aspects(self) -> dict[str, dict[str, float]]:
        return self.bundle.aspects

    def course(self, course_id: str):
        i = self.pos.get(course_id)
        return self.bundle.catalog[i] if i is not None else None

    def query(self, text: str, top_k: int = 10, profile: dict | None = None) -> Result:
        """profile: CourseLangChain's de-identified session profile, or None (no identity filter)."""
        t0 = time.monotonic()
        plan, res = plan_open(text, self.planner_model, self.units)
        # An endpoint that answers without JSON leaves res.error empty; it failed all the same.
        planner_error = "" if plan.ok else (res.error or "unparseable reply")
        if planner_error:   # the reason stays in the log; the student only sees 規劃器沒有回應
            logger.warning("planner failed after %.1fs, searching the raw query and rules: %s",
                           time.monotonic() - t0, planner_error)
        sp = from_session_profile(profile) if profile else None
        identity = None
        if sp is not None and self.bundle.units is not None and sp.major:
            try:
                identity = from_profile(sp, self.bundle.units)
            except ValueError as e:     # a major the unit table cannot place: search without it
                logger.warning("identity skipped: %s", e)
        cfg = Config(rerank=self.runtime.rerank)
        with self._lock:
            hits = self.search_impl.search(plan, text, top_k, cfg, profile=sp, identity=identity)
            notice = self.search_impl.last_notice
        return Result(plan, hits, notice, planner_error)
