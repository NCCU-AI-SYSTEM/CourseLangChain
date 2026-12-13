"""Course search, v5 setting: structure first, then topic, then preferences.

    plan (open-field planner + rules, course_search.planner_open)
      -> hard conditions as a mask, relaxed one dimension at a time if too few survive
      -> identity (channels the student cannot take removed), named teacher as a mask,
         named course as an exact-name boost
      -> eligibility from the transcript (already passed / in progress removed)
      -> topic retrieval inside the mask: e5 dense, rerank top 20 when the runtime allows it
      -> preference re-scoring from review aspects and syllabus breakdowns

From scheduling_test v5.0（2dd2834） src/v4/pipeline.py. Not ported, because the v5 setting does
not use them (ROADMAP §7): the character BM25 run, HyPE, listwise reordering, the dual named
lookup, soft votes and the PgRanker hooks (dense ranking stays in memory, as v5 measured it).
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field, replace

import numpy as np

from course_search.conditions import check as check_cond
from course_search.access import Access, StudentIdentity, judge
from course_search.assessment import AssessmentProfile, profile_from, verdict
from course_search.catalog import CatalogCourse, clean_teachers, offering_teachers, teacher_match
from course_search.eligibility import Flag, check as check_elig
from course_search.offering import Offering
from course_search.planner import Plan
from course_search.profile import StudentProfile
from course_search.search_text import doc_text

# The relaxation ladder (P0-3, user 2026/12/06). unit is the one filter the LLM extracts (the
# planner's prefs only re-score and never empty a list), so it goes first; the rule-extracted
# conditions follow. Credits go before the GE category: 中文通識 2 學分 with only 3-credit 中文通識
# courses must keep 中文通識 and give up the credit count (2026/11/30, r136 / r224). The assessment
# item (不要期中考) goes before the time of day and the weekday: a course with a midterm can still be
# attended, one at another time may clash. A weekday bound to a time (slot: 週五下午3點以後沒課)
# gives up the time first and keeps the day, which the rules also put in weekday.
# The GE category (lmt_kind, and kind 通識 as kind_ge) goes after the time and the day (lead p8,
# 2026/12/07, P0 follow-up (3)): 星期一的外文通識 relaxed the category first and listed no 外文通識;
# a course outside the category does not count toward it, one on another day can still be taken.
# kind 體育 / 選修 / 必修 / 群修 keep their place before the credits. Hard filters (identity
# exclusion, eligibility blocks) and the named teacher are not on the ladder and are never relaxed.
RELAX_ORDER = ["unit", "kind", "point", "assessment", "slot", "hour_range", "weekday", "lmt_kind", "kind_ge",
               "course_lang"]
ASSESSMENT = "assessment"
# The dimensions that say what sort of course the student asked for. One that was relaxed still
# orders the list (MEDIUM-4, lead p8 2026/12/08).
CATEGORY_DIMS = ("kind", "lmt_kind", "kind_ge")



def _norm(s: str) -> str:
    return re.sub(r"[（(].*?[)）]|\s", "", s or "")


_NUM = re.compile(r"[（(]\s*([一二三四五六七八九十]+|\d+|[上下])\s*[)）]")


def _numbering(name: str | None) -> str | None:
    """'初會(一)' -> '一'; '統計學（二）' -> '二'; no numbering -> None."""
    m = _NUM.search(name or "")
    return m.group(1) if m else None


@dataclass
class Hit:
    course_id: str
    score: float
    matched: list[str] = field(default_factory=list)
    relaxed: list[str] = field(default_factory=list)
    flags: list[Flag] = field(default_factory=list)
    pref: float = 0.0
    offering: Offering | None = None
    access: Access | None = None
    violated: list[str] = field(default_factory=list)  # check() keys (must:point, not:hour_range) or "assessment"
    # Scores kept for the low-relevance judgment and the log (PR-B, 2026/12/07); score above stays
    # the ranking key. None when the step did not run: no encoder, or the course was not reranked.
    dense_cos: float | None = None     # e5 cosine with the query text
    dense_rank: int | None = None      # 0-based rank in the dense run, inside the condition mask
    rerank_prob: float | None = None   # Qwen3-Reranker yes-probability, 0..1 (rerank_k head only)
    named_exact: bool = False          # the named course itself, put first by name, not by meaning


@dataclass
class SearchDiag:
    """How the ladder went, for the student: counts are after the hard filters.

    total       courses in the catalogue
    hard        (filter, courses left) for each hard filter applied, in order: identity (channels the
                student cannot take), named_teacher, eligibility (already passed, time clash, grade)
    after_hard  left after them
    full        of those (of the named course's classes, for a named course), meeting every condition
    alone       per condition dimension, how many meet that one alone
    steps       (dimension relaxed, courses left) in ladder order; empty when nothing was relaxed.
                Never filled when the hard filters leave nothing: no condition is to blame then.
    funnel      (dimension, courses left) with the conditions applied one after another in FUNNEL_ORDER,
                counted like full (so the last count is full); for the progress display, not the search
    scope       courses the counts above start from when that is not after_hard (a named course's
                own classes); None otherwise
    """
    total: int = 0
    hard: list[tuple[str, int]] = field(default_factory=list)
    after_hard: int = 0
    full: int = 0
    alone: dict[str, int] = field(default_factory=dict)
    steps: list[tuple[str, int]] = field(default_factory=list)
    funnel: list[tuple[str, int]] = field(default_factory=list)
    scope: int | None = None


# The order the progress display narrows the list in (time first, as students say it). Display only:
# the search applies every condition at once and relaxes in RELAX_ORDER.
FUNNEL_ORDER = ["weekday", "slot", "hour_range", "course_lang", "point", "kind", "kind_ge", "lmt_kind", "unit",
                ASSESSMENT]


def _funnel(scope: np.ndarray, by_dim: dict[str, np.ndarray], dims: list[str]) -> list[tuple[str, int]]:
    """Courses left in scope after each condition, applied one after another; unknown dimensions last."""
    order = [d for d in FUNNEL_ORDER if d in dims] + [d for d in dims if d not in FUNNEL_ORDER]
    left, out = scope.copy(), []
    for d in order:
        left &= by_dim[d]
        out.append((d, int(left.sum())))
    return out


@dataclass
class Config:
    use_conditions: bool = True
    relax_min: int = 10
    use_named: bool = True
    use_dense: bool = True
    rerank: bool = True
    rerank_k: int = 20
    use_prefs: bool = True
    pref_weight: float = 0.3
    use_eligibility: bool = True
    merge_offerings: bool = True       # one hit per class (same name, teacher, time)
    named_skips_conditions: bool = True  # a named course is looked up, conditions do not filter it out
    use_assessment: bool = True        # 不要期中考 / 要有小考 from the syllabus evaluation text
    category_extra: int = 10           # candidates added to keep a relaxed category (at most this many)


class V4Search:
    def __init__(self, catalog: list[CatalogCourse], encoder=None, reranker=None,
                 aspects: dict[str, dict] | None = None, doc_fn=doc_text,
                 offerings: list[Offering] | None = None,
                 doc_emb: np.ndarray | None = None, aliases: dict[str, tuple[str, ...]] | None = None,
                 assess: dict[str, AssessmentProfile] | None = None):
        """doc_emb, aliases and assess come from the course_struct schema (course_search.store); without
        doc_emb the documents are encoded here and without assess the assessment falls back to
        the keyword scan."""
        self.cat = catalog
        self.offerings = offerings or []
        self.off_of = {cid: o for o in self.offerings for cid in o.course_ids}
        self.ids = [c.course_id for c in catalog]
        self.pos = {cid: i for i, cid in enumerate(self.ids)}
        self.texts = [doc_fn(c) for c in catalog]
        self.encoder = encoder
        self.demb = doc_emb if doc_emb is not None else (
            encoder.encode_docs(self.texts)[0] if encoder else None)
        self.reranker = reranker
        self.aspects = aspects or {}
        self.names = [_norm(c.course.name) for c in catalog]
        self.name_set = set(self.names)
        self.aliases = aliases or {}
        self.assess = [assess[c.course_id] if assess and c.course_id in assess
                       else profile_from([lbl for lbl, _ in c.grading.get("items", [])], c.course.evaluation)
                       for c in catalog]
        self.timing: dict[str, float] = {}
        self.last_notice = ""   # what the last search could not honour, for the student (r193)
        self.last_expansions: list[str] = []   # alias expansions of the last search's topic text
        self.last_diag = SearchDiag()

    def _expand(self, text: str) -> tuple[str, list[str]]:
        if not self.aliases:
            return text, []
        from course_search.store import expand_aliases

        return expand_aliases(text, self.aliases)

    def _is_named(self, i: int, forms: list[str], num: str | None) -> bool:
        """初會(一) matches 初級會計學(一), not 初級會計學(二)."""
        return any(f in self.names[i] for f in forms) and (num is None or _numbering(self.cat[i].course.name) == num)

    def _named_forms(self, named: str) -> list[str]:
        """Normalised names a named course may appear as: itself plus its alias expansions."""
        forms = [_norm(named)]
        forms += [_norm(n) for n in self.aliases.get(named.strip(), ())]
        forms += [_norm(n) for n in self._expand(named)[1]]
        return [f for f in dict.fromkeys(forms) if f]

    # ── masks ────────────────────────────────────────────────────────────────
    def _clauses(self, plan: Plan, cfg: Config) -> tuple[dict[str, np.ndarray], set[int]]:
        """Per clause (check() key, or "assessment"), which courses pass it; and the courses whose
        syllabus does not state the assessment. A syllabus that does not say passes: it stays in the
        pool and ranks last (user, 2026/10/19)."""
        n = len(self.cat)
        out: dict[str, np.ndarray] = {}
        if plan.cond.must or plan.cond.must_not:
            for i, c in enumerate(self.cat):
                for key, ok in check_cond(c.meta, plan.cond).items():
                    out.setdefault(key, np.ones(n, dtype=bool))[i] = ok
        unknown: set[int] = set()
        if cfg.use_assessment and (plan.assess_must or plan.assess_not):
            ok = np.ones(n, dtype=bool)
            for i in range(n):
                v = verdict(self.assess[i], plan.assess_must, plan.assess_not)
                ok[i] = v != "violate"
                if v == "unknown":
                    unknown.add(i)
            out[ASSESSMENT] = ok
        return out, unknown

    @staticmethod
    def _dim(key: str) -> str:
        return key.rpartition(":")[2]

    def _ladder(self, base: np.ndarray, clauses: dict[str, np.ndarray], dims: list[str],
                min_pool: int, scope: np.ndarray | None = None) -> tuple[np.ndarray, list[str], SearchDiag]:
        """Relax one dimension at a time, in RELAX_ORDER, until min_pool courses are left in scope
        (default: base, the courses that pass the hard filters) or nothing is left to relax.
        Dimensions outside RELAX_ORDER are never relaxed. The mask returned is over base; scope only
        decides when to stop (a named course counts its own classes, not the whole catalogue)."""
        scope = base if scope is None else scope
        by_dim = {d: np.logical_and.reduce([v for k, v in clauses.items() if self._dim(k) == d])
                  for d in dims}

        def pool(over: np.ndarray, active: list[str]) -> np.ndarray:
            m = over.copy()
            for d in active:
                m &= by_dim[d]
            return m

        active = list(dims)
        counted = pool(scope, active)
        diag = SearchDiag(total=len(self.cat), after_hard=int(base.sum()), full=int(counted.sum()),
                          alone={d: int((scope & by_dim[d]).sum()) for d in dims},
                          funnel=_funnel(scope, by_dim, dims),
                          scope=None if scope is base else int(scope.sum()))
        relaxed: list[str] = []
        while base.any() and counted.sum() < min_pool:
            d = next((x for x in RELAX_ORDER if x in active), None)
            if d is None:
                break
            active.remove(d)
            relaxed.append(d)
            counted = pool(scope, active)
            diag.steps.append((d, int(counted.sum())))
        return pool(base, active), relaxed, diag

    def _broken_categories(self, clauses: dict[str, np.ndarray], given_up: list[str]) -> np.ndarray:
        """Per course, how many of the relaxed category dimensions it does not meet."""
        broken = np.zeros(len(self.cat), dtype=int)
        for d in given_up:
            broken += ~np.logical_and.reduce([v for k, v in clauses.items() if self._dim(k) == d])
        return broken

    @staticmethod
    def _keeping(mask: np.ndarray, broken: np.ndarray, given_up: list[str], sim: np.ndarray | None,
                 cap: int) -> list[int]:
        """At most cap courses that keep a relaxed category, fewest broken first, then closest to the
        query. mask holds the hard filters and every condition still in force, so none of these
        gives up anything more than the ladder did."""
        if not given_up:
            return []
        keeps = np.flatnonzero(mask & (broken < len(given_up)))
        order = sorted(keeps, key=lambda i: (broken[i], -float(sim[i]) if sim is not None else 0.0))
        return [int(i) for i in order[:cap]]

    def _teacher_mask(self, name: str) -> np.ndarray | None:
        m = np.array([teacher_match(name, c.course.teacher) for c in self.cat])
        return m if m.any() else None

    def _named_from_need(self, plan: Plan) -> Plan:
        """need that is exactly one course's full name is also named_course when a teacher is named
        and named_course is empty: 統計學黃琴唐跟徐漢陽選誰 came back as need=統計學 (r193,
        2026/12/04), and _named_teachers then checks the teachers against that course. need stays:
        with need empty a named course skips the reranker, which dropped r193's nDCG@10 to 0.92.
        Without a named teacher the need stays a topic only: e4b puts 機器學習, 國際關係 or the
        course a student wants a substitute for in need too, and a named course skips conditions."""
        # 王小明老師 -> 王小明; 王老師 names nobody (pY r2 2026/12/07). Done here so the search and
        # named_target (the premise check) read the same teacher.
        cleaned = clean_teachers(plan.named_teacher) or None
        if cleaned != plan.named_teacher:
            plan = replace(plan, named_teacher=cleaned)
        if plan.named_course or not plan.named_teacher or not plan.need:
            return plan
        if _norm(plan.need) not in self.name_set:
            return plan
        return replace(plan, named_course=plan.need)

    def named_target(self, plan: Plan) -> tuple[str | None, list[str], str | None]:
        """(named course, the forms it may appear as, its number) as search() resolves them, for the
        premise check: a need that is a full course name next to a named teacher counts as named."""
        plan = self._named_from_need(plan)
        if not plan.named_course:
            return None, [], None
        return plan.named_course, self._named_forms(plan.named_course), _numbering(plan.named_course)

    def _named_teachers(self, plan: Plan) -> tuple[str, str]:
        """(teachers to filter by, notice for the student). With a named course too, a named
        teacher who does not teach it this term leaves the filter: 統計學黃琴唐跟徐漢陽選誰 returned
        their 法制史 and 土耳其文史專題 (r193, 2026/11/30). The check ignores conditions, since a
        condition does not make the teacher stop teaching the course. A need that is a full course
        name arrives here as named_course (_named_from_need)."""
        if not plan.named_course:
            return plan.named_teacher or "", ""
        forms = self._named_forms(plan.named_course)
        num = _numbering(plan.named_course)
        offered = [c.course.teacher for i, c in enumerate(self.cat) if self._is_named(i, forms, num)]
        if not offered:   # a course the catalog lacks: keep the teacher lookup as before
            return plan.named_teacher or "", ""
        have, missing = offering_teachers(plan.named_teacher or "", offered)
        notice = f"{'、'.join(missing)} 這學期沒開{plan.named_course}" if missing else ""
        return "、".join(have), notice

    # ── scoring ──────────────────────────────────────────────────────────────
    def _pref_score(self, cid: str, prefs: list[dict]) -> float:
        a = self.aspects.get(cid, {})
        vals = []
        for p in prefs:
            v = a.get(p["aspect"])
            if v is None:
                continue
            vals.append((3 - v) / 2 if p["want"] == "low" else (v - 3) / 2)
        return float(np.mean(vals)) if vals else 0.0

    def search(self, plan: Plan, raw_query: str, k: int = 10, cfg: Config = Config(),
               profile: StudentProfile | None = None, current: list[CatalogCourse] | None = None,
               identity: StudentIdentity | None = None) -> list[Hit]:
        plan = self._named_from_need(plan)
        t0 = time.time()
        n = len(self.cat)
        # hard filters first; the ladder counts what is left after them (P0-3)
        base = np.ones(n, dtype=bool)
        hard: list[tuple[str, int]] = []
        access: dict[tuple, Access] = {}
        if identity is not None and self.offerings:
            access = {o.key: judge(o, identity) for o in self.offerings}
            base &= np.array([not access[self.off_of[cid].key].excluded if cid in self.off_of else True
                              for cid in self.ids])
            hard.append(("identity", int(base.sum())))
        self.timing["access"] = time.time() - t0
        self.last_notice = ""
        by_teacher = False
        if cfg.use_named and plan.named_teacher:
            teachers, self.last_notice = self._named_teachers(plan)
            tm = self._teacher_mask(teachers) if teachers else None
            if tm is not None:
                base &= tm
                by_teacher = True
                hard.append(("named_teacher", int(base.sum())))
        elig: dict[int, list[Flag]] = {}
        if cfg.use_eligibility and profile:
            for i in np.flatnonzero(base):
                f = check_elig(self.cat[i], profile, current)
                if any(x.level == "block" for x in f):
                    base[i] = False
                elif f:
                    elig[i] = f
            hard.append(("eligibility", int(base.sum())))
        tc = time.time()
        clauses, unknown_assess = self._clauses(plan, cfg)
        skip_cond = (not cfg.use_conditions) or (cfg.named_skips_conditions and bool(plan.named_course))
        present = list(dict.fromkeys(self._dim(k) for k in clauses))
        # a named course is looked up, not filtered by conditions; the assessment item still applies
        dims = [d for d in present if d == ASSESSMENT or not skip_cond]
        # One teacher or one named course rarely has relax_min courses: relax only when none of
        # theirs meets the conditions (pY 2026/12/06), and count a named course's own classes.
        min_pool, scope = cfg.relax_min, None
        if by_teacher:
            min_pool = 1
        if plan.named_course and cfg.use_named:
            forms, num = self._named_forms(plan.named_course), _numbering(plan.named_course)
            own = np.array([self._is_named(i, forms, num) for i in range(n)]) & base
            if own.any():
                min_pool, scope = 1, own
        mask, relaxed, self.last_diag = self._ladder(base, clauses, dims, min_pool, scope)
        self.last_diag.hard = hard
        self.timing["cond"] = time.time() - tc
        self.timing["filter"] = time.time() - t0
        self.timing["encode"] = 0.0

        # 個經 -> also search 個體經濟學; aliases come only from reviews and hand seeds (user, 2026/11/01)
        text, self.last_expansions = self._expand(plan.need or plan.named_course or raw_query)
        t1 = time.time()
        runs = []
        qsim = None
        if cfg.use_dense and self.encoder is not None:
            te = time.time()
            qv = self.encoder.encode_queries([text])[0]
            self.timing["encode"] = time.time() - te
            qsim = self.demb @ qv
            runs.append(self._rank(qsim, mask))
        dense_rank = {i: r for r, i in enumerate(runs[0])} if runs else {}
        fused = self._rrf(runs) if runs else [int(i) for i in np.flatnonzero(mask)][:50]
        named = self._named_forms(plan.named_course) if cfg.use_named and plan.named_course else []
        num = _numbering(plan.named_course) if named else None
        if named:
            exact = [i for i in np.flatnonzero(mask) if self._is_named(i, named, num)]
            fused = list(dict.fromkeys([int(i) for i in exact] + fused))
        # courses of a relaxed category may sit outside the candidates: bring the closest ones in
        given_up = [d for d in relaxed if d in CATEGORY_DIMS]
        broken = self._broken_categories(clauses, given_up)
        extra = self._keeping(mask, broken, given_up, qsim, cfg.category_extra)
        fused = list(dict.fromkeys(fused + extra))
        self.timing["retrieve"] = time.time() - t1

        t2 = time.time()
        scores = {i: 1.0 / (r + 1) for r, i in enumerate(fused)}
        probs: dict[int, float] = {}
        head = list(dict.fromkeys(fused[:cfg.rerank_k] + extra))   # a course that may be listed first is scored too
        if cfg.rerank and self.reranker is not None and head and (plan.need or not plan.named_course):
            rs = self.reranker.score(text, [self.texts[i] for i in head])
            for i, s in zip(head, rs):
                probs[i] = float(s)
                scores[i] = 1.0 + s  # reranked head stays above the unreranked tail
            for i in head:
                if self._is_named(i, named, num):
                    scores[i] += 1.0
        self.timing["rerank"] = time.time() - t2
        t3 = time.time()
        prefs = plan.prefs if cfg.use_prefs else []
        hits = []
        # merging drops duplicates, and a relaxed category may lift a course from the tail
        keep = len(scores) if cfg.merge_offerings or given_up else max(k, cfg.rerank_k)
        for i in sorted(scores, key=lambda j: -scores[j])[:keep]:
            cid = self.ids[i]
            p = self._pref_score(cid, prefs) if prefs else 0.0
            matched = [key for key, ok in check_cond(self.cat[i].meta, plan.cond).items() if ok]
            flags = list(elig.get(i, []))
            if i in unknown_assess:
                flags.append(Flag("info", "assessment_unknown", "大綱未註明評分方式，無法確認是否符合"))
            if self.last_notice:
                flags.append(Flag("info", "named_teacher_missing", self.last_notice))
            violated = [key for key, ok in clauses.items() if not ok[i]]
            hits.append(Hit(cid, scores[i] + cfg.pref_weight * p, matched, relaxed, flags, p, violated=violated,
                            dense_cos=float(qsim[i]) if qsim is not None else None,
                            dense_rank=dense_rank.get(i), rerank_prob=probs.get(i),
                            named_exact=bool(named) and self._is_named(i, named, num)))
        # Courses meeting every condition the student gave rank first. They differ from the
        # mask only after relaxation or a named lookup that skipped the filter: 禮拜五晚上 2 學分
        # relaxes to 3-credit courses, and the two 2-credit ones must still come first (2026/11/02).
        # A course that breaks only the assessment item counts as relaxed too (violated has it).
        full = {h.course_id for h in hits if not h.violated}
        # syllabi that do not state the assessment rank after every clear match (user, 2026/10/19);
        # then the courses that keep a relaxed category, before the ones outside it
        lost = {self.ids[i]: int(broken[i]) for i in scores}
        hits.sort(key=lambda h: (h.course_id not in full,
                                 any(f.kind == "assessment_unknown" for f in h.flags),
                                 lost[h.course_id], -h.score))
        if cfg.merge_offerings and self.off_of:
            hits = self._merge(hits, access)
        self.timing["post"] = time.time() - t3
        self.timing["total"] = time.time() - t0
        return hits[:k]

    def _merge(self, hits: list[Hit], access: dict[tuple, Access]) -> list[Hit]:
        """Keep the best-scored code of each class; with an identity, show the channel that fits."""
        out, seen = [], set()
        for h in hits:
            off = self.off_of.get(h.course_id)
            if off is None:
                out.append(h)
                continue
            if off.key in seen:
                continue
            seen.add(off.key)
            a = access.get(off.key)
            out.append(replace(h, course_id=a.channel.course_id if a else h.course_id, offering=off, access=a))
        return out

    @staticmethod
    def _rank(scores: np.ndarray, mask: np.ndarray, k: int = 50) -> list[int]:
        s = np.where(mask, scores.astype(np.float64), -np.inf)
        kk = min(k, int(mask.sum()))
        if kk <= 0:
            return []
        idx = np.argpartition(-s, kk - 1)[:kk]
        return [int(i) for i in idx[np.argsort(-s[idx])]]

    @staticmethod
    def _rrf(runs: list[list[int]], k: int = 60) -> list[int]:
        acc: dict[int, float] = {}
        for r in runs:
            for rank, i in enumerate(r):
                acc[i] = acc.get(i, 0.0) + 1 / (k + rank + 1)
        return [i for i, _ in sorted(acc.items(), key=lambda x: -x[1])][:50]
