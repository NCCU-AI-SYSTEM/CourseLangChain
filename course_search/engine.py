"""The search service: load one release once, then plan and search each query.

Startup refuses to serve when the release cannot be searched correctly:
- the stored documents (course_struct.doc.doc, the texts the vectors were built from, in catalogue order)
  do not hash to course_struct.meta embedding_text_hash: the catalogue loaded here is not the one the
  vectors are aligned with;
- the vectors' model (course_struct.meta embedding_hf_id) is not contract.yaml's embed_model.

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
from functools import cached_property
from dataclasses import dataclass, field, replace

from course_search.device import Runtime, runtime as choose_runtime
from course_search.encoder import Encoder, spec_for
from course_search.identity import from_profile
from course_search.catalog import teacher_names
from course_search.conditions import satisfies
from course_search.named_check import TeacherGuess, is_category, key as named_key, resolve_teacher, vet_named
from course_search.relevance import need_terms, on_topic, topic_in_name
from course_search import premise as premise_check
from course_search.pipeline import Config, Hit, SearchDiag, V4Search
from course_search.planner import Plan
from course_search.planner_open import plan_open
from course_search.premise import Premise
from course_search.profile import from_session_profile
from course_search.status import (NAMED_TEACHER_GUESSED, NAMED_TEACHER_MISSING, NAMED_TEACHER_UNCLEAR,
                                  nothing_but_the_teacher, reason_codes)
from course_search.store import StructBundle, load_struct_pg

logger = logging.getLogger(__name__)


class ReleaseMismatch(RuntimeError):
    """The loaded course_struct schema does not match this code or contract.yaml; refuse to serve."""


def text_hash(texts: list[str]) -> str:
    """Same as CourseDataPrep prep.struct.build_runtime.text_hash."""
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode("utf-8", "replace"))
    return h.hexdigest()[:16]


def check_release(bundle: StructBundle, model_name: str, hf_id: str, texts: list[str]) -> None:
    meta = bundle.meta
    stored_id = meta.get(f"embedding_hf_id:{model_name}")
    if stored_id != hf_id:
        raise ReleaseMismatch(f"release vectors are {stored_id!r}, contract.yaml embed_model is {hf_id!r}")
    stored, here = meta.get(f"embedding_text_hash:{model_name}"), text_hash(texts)
    if stored != here:
        raise ReleaseMismatch(
            f"document text hash {stored!r} differs from the loaded documents ({here!r}): the catalogue "
            "here is not the one the vectors were built for")


def check_semester(bundle: StructBundle, semester: str | None) -> None:
    """The release's semester (course_struct.meta) must be contract.yaml's: the premise check reads course_struct.course by
    SQL and has no semester column to filter on (pY 2026/12/06). semester None: not checked."""
    stored = bundle.meta.get("semester")
    if semester and stored != semester:
        raise ReleaseMismatch(f"the release holds semester {stored!r}, contract.yaml says {semester!r}")


class SearchFailed(RuntimeError):
    """The search after the planner failed. Carries the planner's reading (plan) so the CPU engine
    can answer the same request without asking the planner again; the original exception is
    __cause__ and the message is its message."""

    def __init__(self, plan: Plan):
        super().__init__()
        self.plan = plan

    def __str__(self) -> str:
        return str(self.__cause__) if self.__cause__ is not None else "search failed"


def _search(bundle: StructBundle, model_name: str, encoder, reranker) -> V4Search:
    return V4Search(bundle.catalog, encoder, reranker, bundle.aspects,
                    doc_fn=lambda c: bundle.doc_texts[c.course_id], offerings=bundle.offerings,
                    doc_emb=bundle.embeddings[model_name], aliases=bundle.aliases, assess=bundle.assess)


# a teaching language, not a subject; 英文 alone is a subject (英文寫作) unless a language condition is set
_LANG_TOPICS = frozenset({"英文授課", "英語授課", "全英語", "全英文", "全英語授課", "EMI", "emi", "中文授課"})
_LANG_WORDS = frozenset({"英文", "英語", "中文"})


def _is_language(term: str, has_lang_condition: bool) -> bool:
    return term in _LANG_TOPICS or (has_lang_condition and term in _LANG_WORDS)


@dataclass
class Result:
    plan: Plan
    hits: list[Hit]
    notice: str          # e.g. 黃琴唐、徐漢陽 這學期沒開統計學 (named_teacher_missing)
    codes: list[str] = field(default_factory=list)     # course_search.status reason codes
    premise: Premise | None = None                     # None when nothing was named
    diag: SearchDiag | None = None                     # the relaxation ladder's counts
    expansions: list[str] = field(default_factory=list)  # alias expansions searched with the topic
    teacher_guess: TeacherGuess | None = None          # 王老師 / 騰: the one-character teacher name
    topic: TopicCheck | None = None                    # topic_unmatched: the catalogue's on-topic courses


def _unknown_teacher(guess: TeacherGuess | None, premise: Premise | None) -> str | None:
    """The reason code when the teacher the student named does not exist this term, else None. guess:
    only a surname was left of the name; premise: the check of a full name."""
    if guess is not None:
        return NAMED_TEACHER_UNCLEAR if guess.chosen is None and not guess.candidates else None
    return NAMED_TEACHER_MISSING if premise is not None and premise.all_teachers_missing else None


@dataclass(frozen=True)
class TopicCheck:
    """No listed course has the topic words; the catalogue has `count` courses named with them (P0 follow-up (6))."""
    terms: list[str]
    count: int
    examples: list[tuple[str, str]]     # (name, time_raw) of the first few


class CourseSearch:
    def __init__(self, bundle: StructBundle, search: V4Search, rt: Runtime, planner_model: str, hf_id: str = "",
                 dsn: str | None = None, semester: str | None = None):
        """dsn: the release database, for the premise check; None checks against the catalogue only.
        semester: contract.yaml's (115-1); the premise SQL refuses a database holding another one."""
        self.bundle, self.search_impl, self.runtime, self.planner_model = bundle, search, rt, planner_model
        self.hf_id, self.dsn, self.semester = hf_id, dsn, semester
        self.units = {c.course.unit for c in bundle.catalog if c.course.unit}
        self.pos = {c.course_id: i for i, c in enumerate(bundle.catalog)}
        self._lock = threading.Lock()   # V4Search keeps per-query state (timing, last_notice)

    @classmethod
    def load(cls, dsn: str, hf_id: str, planner_model: str, device: str = "auto", rerank: str = "auto",
             encoder=None, reranker=None, semester: str | None = None) -> "CourseSearch":
        """encoder / reranker are for tests; normally they are built from the runtime choice.
        semester: contract.yaml's; a release of another semester is refused."""
        rt = choose_runtime(device, rerank)
        logger.info("course_search runtime: %s", rt.reason)
        spec = spec_for(hf_id)
        bundle = load_struct_pg(dsn, embedding_models=(spec.name,))
        missing = [c.course_id for c in bundle.catalog if c.course_id not in bundle.doc_texts]
        if missing:
            raise ReleaseMismatch(f"{len(missing)} courses have no course_struct.doc row, e.g. {missing[:3]}")
        texts = [bundle.doc_texts[c.course_id] for c in bundle.catalog]
        check_release(bundle, spec.name, hf_id, texts)
        check_semester(bundle, semester)
        if encoder is None:
            encoder = Encoder(spec, rt.device, rt.dtype)
        if reranker is None and rt.rerank:
            from course_search.reranker import QwenReranker

            reranker = QwenReranker("0.6B", max_len=512, device=rt.device)
        logger.info("course_search loaded %d courses, semester %s", len(bundle.catalog),
                    bundle.meta.get("semester"))
        return cls(bundle, _search(bundle, spec.name, encoder, reranker), rt, planner_model, hf_id, dsn, semester)

    def cpu_twin(self, encoder=None) -> "CourseSearch":
        """The same release searched on the CPU (float32, no reranking): the GPU engine's fallback.
        Shares this engine's bundle (catalogue, document vectors, aliases), so it needs no database
        and only adds a CPU copy of the query encoder. encoder is for tests."""
        rt = Runtime("cpu", "float32", False, "fallback for GPU failures: cpu, float32, rerank off")
        spec = spec_for(self.hf_id)
        if encoder is None:
            encoder = Encoder(spec, rt.device, rt.dtype)
        return CourseSearch(self.bundle, _search(self.bundle, spec.name, encoder, None), rt,
                            self.planner_model, self.hf_id, self.dsn, self.semester)

    @cached_property
    def named_keys(self) -> set[str]:
        """What a named course may be called: catalogue names and alias keys (course_search.named_check)."""
        return ({named_key(c.course.name) for c in self.bundle.catalog}
                | {named_key(a) for a in (getattr(self.search_impl, "aliases", None) or {})})

    @cached_property
    def teacher_set(self) -> set[str]:
        """Every teacher this term, one name each (co-taught fields split), for resolve_teacher. A
        teacher with only cancelled courses is left out: guessed, the teacher filter would leave 0."""
        return {t for c in self.bundle.catalog if not getattr(c, "cancelled", False)
                for t in teacher_names(c.course.teacher)}

    def _topic_check(self, plan: Plan, hits: list[Hit], expansions: list[str]) -> TopicCheck | None:
        """topic_unmatched: a topic, listed courses, none of them on it (course name or weekly topic),
        and the catalogue has courses named with it. Not said when:
        - the topic is only a category word (通識, 體育課): the conditions already handle it;
        - the catalogue has the words only in weekly topics or nowhere: the listed courses are often on
          the subject in other words (公職 -> 行政學, 寫程式 -> 程式設計) and the semantic search may
          be right. In the 114-2 run these were 9 of 11 fires, all wrong;
        - the topic is a teaching language (英文授課, or 英文 with a language condition): the planner
          left the condition in need (p16 LOW-2);
        - a course named with it meets every condition, only ranked past top_k (p16 LOW-1). Courses
          the hard filters drop (identity, already taken) are still counted: not checked here."""
        if not plan.need or plan.named_course or not hits:
            return None
        lang = "course_lang" in plan.cond.must or "course_lang" in plan.cond.must_not
        terms = [t for t in need_terms(plan.need) if not is_category(t) and not _is_language(t, lang)]
        if not terms:
            return None
        topical = replace(plan, need=" ".join(terms))
        if any(on_topic(c, topical, expansions) for c in (self.course(h.course_id) for h in hits) if c is not None):
            return None
        on = [c for c in self.bundle.catalog
              if not getattr(c, "cancelled", False) and topic_in_name(c, topical, expansions)]
        # one of them meets every condition but sits past top_k: the line would be false (p16 LOW-1)
        if not on or any(satisfies(c.meta, plan.cond) for c in on):
            return None
        return TopicCheck(terms, len(on), [(c.course.name, c.course.time_raw or "") for c in on[:3]])

    @property
    def aspects(self) -> dict[str, dict[str, float]]:
        return self.bundle.aspects

    def course(self, course_id: str):
        i = self.pos.get(course_id)
        return self.bundle.catalog[i] if i is not None else None

    def assessment(self, course_id: str):
        """The course's assessment items as the search reads them (course_search.assessment)."""
        i = self.pos.get(course_id)
        return self.search_impl.assess[i] if i is not None else None

    def plan(self, text: str) -> Plan:
        """The planner's reading of the sentence. Raises PlannerBusy / PlannerUnavailable
        (course_search.planner_gate) when the planner cannot give one: nothing is searched then."""
        plan, _ = plan_open(text, self.planner_model, self.units)
        return plan

    def query(self, text: str, top_k: int = 10, profile: dict | None = None,
              planned: Plan | None = None, on_plan=None) -> Result:
        """profile: CourseLangChain's de-identified session profile, or None (no identity filter).
        planned: the plan from an earlier attempt at this request; skips the planner.

        A planner failure is raised as is (PlannerFailure). A failure after the planner (identity,
        encoder, reranker: the GPU work) is raised as SearchFailed with the plan attached."""
        plan = planned if planned is not None else self.plan(text)
        # 統計課 is a topic: no named lookup, no premise check (production 2026/12/07)
        plan = vet_named(plan, text, self.named_keys)
        plan, guess = resolve_teacher(plan, self.teacher_set, text)
        # the progress display (tools.search_progress); never fails the search. Not again for a retry with
        # the same plan (GPU failure answered on the CPU): the student already saw the line.
        if on_plan is not None and planned is None:
            try:
                on_plan(plan)
            except Exception:  # noqa: BLE001
                logger.warning("on_plan callback failed", exc_info=True)
        premise = None
        if nothing_but_the_teacher(plan):
            # 周一騰老師的課: with no such teacher this term there is nothing to search by. Searching would
            # send cards of arbitrary courses (pF 2026/12/07), so nothing is listed. The planner may give
            # one character (騰) or the full name (周一騰, qwen on 84abc65).
            if guess is None:
                premise = self._premise(plan, None, [], None)
            unknown = _unknown_teacher(guess, premise)
            if unknown:
                codes = reason_codes(plan, 0, [], [unknown], query=text)
                return Result(plan, [], "", codes, premise, SearchDiag(), [], guess, None)
        try:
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
                diag = self.search_impl.last_diag
                expansions = list(getattr(self.search_impl, "last_expansions", []))
                named_course, forms, num = self.search_impl.named_target(plan)
        except Exception as e:
            raise SearchFailed(plan) from e
        premise = premise or self._premise(plan, named_course, forms, num)   # checked above: same answer
        teacher = [] if guess is None else [NAMED_TEACHER_GUESSED if guess.chosen else NAMED_TEACHER_UNCLEAR]
        topic = self._topic_check(plan, hits, expansions)
        codes = reason_codes(plan, len(hits), [d for d, _ in diag.steps],
                             teacher + (premise.codes() if premise else []), topic is not None, query=text)
        return Result(plan, hits, notice, codes, premise, diag, expansions, guess, topic)

    def _premise(self, plan: Plan, named_course, forms, num) -> Premise | None:
        """The premise check; a bug in it is logged and the search answers without it."""
        try:
            return premise_check.check(named_course, plan.named_teacher, forms, num, self.dsn, self.bundle.catalog,
                                       getattr(self, "semester", None))
        except Exception:  # noqa: BLE001
            logger.exception("premise check failed; answering without it")
            return None
