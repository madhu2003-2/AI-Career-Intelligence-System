"""
semantic_job_matcher.py

AI Career Intelligence System
--------------------------------
Semantic similarity between resume text and job descriptions using
Sentence Transformers.

This is a standalone AI component. It does NOT modify the existing
job-matching system yet.

What's here
    calculate_semantic_similarity(text1, text2)
        The original function, same signature. Now chunk-aware, cached,
        and no longer loads a model at import time.
    rank_jobs_for_resume(resume_text, jobs, ...)
        One resume vs many jobs. The resume is encoded once and all jobs
        are encoded in a single batch.
    explain_semantic_match(text1, text2, ...)
        The best-matching passage pairs, i.e. *why* two texts matched.
    to_semantic_score(...) / semantic_tier(...)
        0-100 score and High/Medium/Low tier, for use next to the other
        0-100 scores in the pipeline.
    SemanticMatcher
        The class behind all of the above, if you want your own instance
        (its own cache / chunk settings / encoder).

Setup
    pip install sentence-transformers

    Optional environment variables (read when the model is first loaded):
        SEMANTIC_MODEL_NAME       default: sentence-transformers/all-MiniLM-L6-v2
        SEMANTIC_MODEL_REVISION   pin an exact model revision (commit hash)
        SEMANTIC_DEVICE           e.g. "cpu" or "cuda"

Usage
    python semantic_job_matcher.py               # demo (loads the real model)
    python semantic_job_matcher.py --self-test   # offline logic tests, no model
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import logging
import math
import os
import re
import sys
import threading
from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Input bounds. Real resumes/job descriptions are a few thousand
# characters, so these only ever bite on garbage or hostile input.
MAX_TEXT_CHARS = 200_000
MAX_CHUNKS_PER_TEXT = 24
MAX_JOBS_PER_BATCH = 2_000

# all-MiniLM-L6-v2 reads at most 256 word pieces per input and silently
# drops the rest. Long texts are therefore split into overlapping chunks
# that are each embedded and then pooled. Chunk size is counted in WORDS
# (no tokenizer dependency); 120 words leaves headroom even for technical
# text that splits into ~2 word pieces per word.
CHUNK_WORDS = 120
CHUNK_OVERLAP_WORDS = 20

ENCODE_BATCH_SIZE = 32
CACHE_MAX_ENTRIES = 512

# 0-100 score conversion and tiers.
# NOTE: these are starting points, not calibrated values. Raw cosine
# similarity between real resume/job pairs should be inspected and these
# tuned before the tiers are used to make decisions.
SCORE_FLOOR = 0.0
SCORE_CEILING = 1.0
SEMANTIC_HIGH_THRESHOLD = 60.0
SEMANTIC_MEDIUM_THRESHOLD = 35.0


# ============================================================
# TEXT HELPERS
# ============================================================

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _prepare_text(text: Any, name: str) -> str:
    """Validate, cap and normalize one input text."""

    if not isinstance(text, str):
        raise TypeError(f"{name} must be a string.")

    # Length check first, so a huge input never reaches the regex.
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError(
            f"{name} is too long ({len(text)} characters; "
            f"the maximum is {MAX_TEXT_CHARS})."
        )

    cleaned = " ".join(_CONTROL_CHARS.sub(" ", text).split())

    if not cleaned:
        raise ValueError(f"{name} cannot be empty.")

    return cleaned


def _validate_chunk_params(
    chunk_words: int,
    overlap_words: int,
    max_chunks: int,
) -> None:
    if chunk_words < 1:
        raise ValueError("chunk_words must be at least 1.")

    if not 0 <= overlap_words < chunk_words:
        raise ValueError(
            "overlap_words must be at least 0 and less than chunk_words."
        )

    if max_chunks < 1:
        raise ValueError("max_chunks must be at least 1.")


def split_into_chunks(
    text: str,
    *,
    chunk_words: int = CHUNK_WORDS,
    overlap_words: int = CHUNK_OVERLAP_WORDS,
    max_chunks: int = MAX_CHUNKS_PER_TEXT,
) -> list[str]:
    """
    Split text into overlapping word-window chunks.

    A text that fits in one window is returned as a single chunk. The
    last chunk always ends at the last word (no tiny trailing chunk).
    At most max_chunks chunks are returned; anything beyond that is
    dropped with a warning.
    """

    _validate_chunk_params(chunk_words, overlap_words, max_chunks)

    words = text.split()

    if not words:
        return []

    if len(words) <= chunk_words:
        return [" ".join(words)]

    step = chunk_words - overlap_words
    chunks: list[str] = []
    start = 0
    truncated = False

    while True:
        end = start + chunk_words
        chunks.append(" ".join(words[start:end]))

        if end >= len(words):
            break

        if len(chunks) >= max_chunks:
            truncated = True
            break

        start += step

    if truncated:
        logger.warning(
            "Text has more than %d chunks; only the first %d are used.",
            max_chunks,
            max_chunks,
        )

    return chunks


def _validate_optional_positive_int(value: Any, name: str) -> None:
    if value is None:
        return

    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer.")

    if value < 1:
        raise ValueError(f"{name} must be at least 1.")


# ============================================================
# SCORING
# ============================================================

def _clamp_cosine(value: float) -> float:
    """Cosine similarity is in [-1, 1]; float error can nudge it past."""

    return max(-1.0, min(1.0, value))


def to_semantic_score(
    similarity: float,
    *,
    floor: float = SCORE_FLOOR,
    ceiling: float = SCORE_CEILING,
) -> float:
    """
    Map a cosine similarity to a 0-100 score.

    similarity <= floor -> 0, similarity >= ceiling -> 100, linear in
    between. The defaults (0.0 and 1.0) are simply "cosine as a
    percentage"; tune floor/ceiling once you've looked at real scores.
    """

    if math.isnan(similarity):
        raise ValueError("similarity cannot be NaN.")

    if ceiling <= floor:
        raise ValueError("ceiling must be greater than floor.")

    scaled = (similarity - floor) / (ceiling - floor)

    return round(max(0.0, min(1.0, scaled)) * 100.0, 2)


def semantic_tier(score: float) -> str:
    """High / Medium / Low tier for a 0-100 semantic score."""

    if score >= SEMANTIC_HIGH_THRESHOLD:
        return "High"

    if score >= SEMANTIC_MEDIUM_THRESHOLD:
        return "Medium"

    return "Low"


def _pooled(matrix: np.ndarray) -> np.ndarray:
    """Mean-pool chunk embeddings into one unit vector for the text."""

    vector = matrix.mean(axis=0)
    norm = float(np.linalg.norm(vector))

    if norm == 0.0:
        return np.zeros_like(vector)

    return vector / norm


# ============================================================
# MODEL LOADING (lazy, cached, thread-safe)
# ============================================================

_model: Any = None
_model_lock = threading.Lock()


def _load_sentence_transformer() -> Any:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "sentence-transformers is required for semantic matching. "
            "Install it with: pip install sentence-transformers"
        ) from exc

    name = os.environ.get("SEMANTIC_MODEL_NAME", "").strip() or MODEL_NAME

    kwargs: dict[str, Any] = {}

    # Pinning a revision stops a later change to the model repository
    # from silently changing what gets loaded.
    revision = os.environ.get("SEMANTIC_MODEL_REVISION", "").strip()
    if revision:
        kwargs["revision"] = revision

    device = os.environ.get("SEMANTIC_DEVICE", "").strip()
    if device:
        kwargs["device"] = device

    # trust_remote_code is deliberately left at its default (False):
    # this module never needs to execute code shipped with a model.
    logger.info(
        "Loading semantic model: %s%s",
        name,
        f" (revision {revision})" if revision else "",
    )

    model = SentenceTransformer(name, **kwargs)

    logger.info("Semantic model loaded: %s", name)

    return model


def get_model() -> Any:
    """
    Return the shared SentenceTransformer, loading it on first use.

    Nothing is downloaded or loaded at import time.
    """

    global _model

    if _model is None:
        with _model_lock:
            if _model is None:
                _model = _load_sentence_transformer()

    return _model


# ============================================================
# SEMANTIC MATCHER
# ============================================================

class SemanticMatcher:
    """
    Chunk-aware, cached semantic matcher.

    encoder:
        Anything with SentenceTransformer's .encode(...) interface.
        Defaults to the shared model from get_model() (loaded lazily).

    Embeddings are cached in memory by a hash of the normalized text
    (LRU, at most cache_size entries; 0 disables caching). Use
    clear_cache() to drop them.
    """

    def __init__(
        self,
        encoder: Any = None,
        *,
        cache_size: int = CACHE_MAX_ENTRIES,
        chunk_words: int = CHUNK_WORDS,
        overlap_words: int = CHUNK_OVERLAP_WORDS,
        max_chunks: int = MAX_CHUNKS_PER_TEXT,
    ) -> None:

        if not isinstance(cache_size, int) or isinstance(cache_size, bool):
            raise TypeError("cache_size must be an integer.")

        if cache_size < 0:
            raise ValueError("cache_size cannot be negative.")

        _validate_chunk_params(chunk_words, overlap_words, max_chunks)

        self._encoder = encoder
        self._cache_size = cache_size
        self._chunk_words = chunk_words
        self._overlap_words = overlap_words
        self._max_chunks = max_chunks

        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._cache_lock = threading.Lock()

    # --------------------------------------------------------
    # internals
    # --------------------------------------------------------

    def _get_encoder(self) -> Any:
        return self._encoder if self._encoder is not None else get_model()

    def _chunk(self, text: str) -> list[str]:
        return split_into_chunks(
            text,
            chunk_words=self._chunk_words,
            overlap_words=self._overlap_words,
            max_chunks=self._max_chunks,
        )

    def _encode(self, chunks: list[str]) -> np.ndarray:
        vectors = self._get_encoder().encode(
            chunks,
            batch_size=ENCODE_BATCH_SIZE,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        matrix = np.asarray(vectors, dtype=np.float32)

        if matrix.ndim != 2 or matrix.shape[0] != len(chunks):
            raise RuntimeError(
                "Encoder returned an unexpected embedding shape."
            )

        if not np.all(np.isfinite(matrix)):
            raise RuntimeError(
                "Encoder returned non-finite embedding values."
            )

        return matrix

    def _embed_many(self, texts: Sequence[str]) -> list[np.ndarray]:
        """
        Chunk-embedding matrices for already-prepared texts, in order.

        Cached texts are reused; every uncached text is encoded together
        in ONE encoder call (duplicates within the batch are encoded
        once).
        """

        keys = [
            hashlib.sha256(text.encode("utf-8")).hexdigest()
            for text in texts
        ]

        resolved: dict[str, np.ndarray] = {}
        missing: dict[str, str] = {}

        with self._cache_lock:
            for key, text in zip(keys, texts):
                if key in resolved or key in missing:
                    continue

                cached = self._cache.get(key)

                if cached is None:
                    missing[key] = text
                else:
                    self._cache.move_to_end(key)
                    resolved[key] = cached

        if missing:
            chunk_lists = {
                key: self._chunk(text) for key, text in missing.items()
            }

            flat = [
                chunk
                for chunks in chunk_lists.values()
                for chunk in chunks
            ]

            everything = self._encode(flat)

            fresh: dict[str, np.ndarray] = {}
            offset = 0

            for key, chunks in chunk_lists.items():
                count = len(chunks)
                # .copy() so a cache entry doesn't pin the whole batch
                # matrix in memory through a view.
                block = everything[offset:offset + count].copy()
                block.flags.writeable = False
                fresh[key] = block
                offset += count

            resolved.update(fresh)

            if self._cache_size > 0:
                with self._cache_lock:
                    for key, block in fresh.items():
                        self._cache[key] = block
                        self._cache.move_to_end(key)

                    while len(self._cache) > self._cache_size:
                        self._cache.popitem(last=False)

        return [resolved[key] for key in keys]

    # --------------------------------------------------------
    # public API
    # --------------------------------------------------------

    def clear_cache(self) -> None:
        with self._cache_lock:
            self._cache.clear()

    def similarity(self, text1: str, text2: str) -> float:
        """
        Cosine similarity (-1..1) between two texts.

        Long texts are split into chunks, embedded, and mean-pooled, so
        the whole text counts instead of only its first ~256 word pieces.
        Texts short enough for one chunk behave exactly as before.
        """

        prepared1 = _prepare_text(text1, "text1")
        prepared2 = _prepare_text(text2, "text2")

        matrix1, matrix2 = self._embed_many([prepared1, prepared2])

        return _clamp_cosine(
            float(np.dot(_pooled(matrix1), _pooled(matrix2)))
        )

    def match(self, text1: str, text2: str) -> dict[str, Any]:
        """similarity() plus the 0-100 score and tier."""

        similarity = self.similarity(text1, text2)
        score = to_semantic_score(similarity)

        return {
            "similarity": round(similarity, 4),
            "semantic_score": score,
            "semantic_tier": semantic_tier(score),
        }

    def rank_jobs(
        self,
        resume_text: str,
        jobs: Iterable[Any],
        *,
        text_key: str = "description",
        id_key: str = "job_id",
        title_key: str = "job_title",
        top_k: Optional[int] = None,
        min_similarity: Optional[float] = None,
    ) -> list[dict[str, Any]]:
        """
        Rank jobs by semantic similarity to one resume, best first.

        jobs: dicts (description read from text_key) or plain strings.
        Jobs that are malformed or have an empty/oversized description
        are skipped with a warning instead of failing the whole batch.
        The input jobs are never modified.

        Returns one dict per ranked job:
            rank, job_id, job_title, similarity, semantic_score,
            semantic_tier
        """

        resume = _prepare_text(resume_text, "resume_text")

        if isinstance(jobs, (str, bytes, Mapping)):
            raise TypeError(
                "jobs must be an iterable of job dicts or strings."
            )

        _validate_optional_positive_int(top_k, "top_k")

        if min_similarity is not None:
            if (
                not isinstance(min_similarity, (int, float))
                or isinstance(min_similarity, bool)
            ):
                raise TypeError("min_similarity must be a number.")

            if not -1.0 <= min_similarity <= 1.0:
                raise ValueError(
                    "min_similarity must be between -1 and 1."
                )

        job_list = list(itertools.islice(jobs, MAX_JOBS_PER_BATCH + 1))

        if len(job_list) > MAX_JOBS_PER_BATCH:
            logger.warning(
                "Received more than %d jobs; only the first %d are ranked.",
                MAX_JOBS_PER_BATCH,
                MAX_JOBS_PER_BATCH,
            )
            job_list = job_list[:MAX_JOBS_PER_BATCH]

        candidates: list[tuple[int, Any, Any, str]] = []

        for index, job in enumerate(job_list):

            if isinstance(job, str):
                raw_text, job_id, title = job, index, None
            elif isinstance(job, Mapping):
                raw_text = job.get(text_key)
                job_id = job.get(id_key, index)
                title = job.get(title_key)
            else:
                logger.warning(
                    "Skipping job at position %d: unsupported type %s.",
                    index,
                    type(job).__name__,
                )
                continue

            try:
                prepared = _prepare_text(raw_text, "job description")
            except (TypeError, ValueError) as exc:
                # Log the reason, never the text itself.
                logger.warning("Skipping job %r: %s", job_id, exc)
                continue

            candidates.append((index, job_id, title, prepared))

        if not candidates:
            return []

        matrices = self._embed_many(
            [resume] + [candidate[3] for candidate in candidates]
        )

        resume_vector = _pooled(matrices[0])

        scored: list[tuple[int, Any, Any, float]] = []

        for (index, job_id, title, _), matrix in zip(
            candidates, matrices[1:]
        ):
            similarity = _clamp_cosine(
                float(np.dot(resume_vector, _pooled(matrix)))
            )

            if min_similarity is not None and similarity < min_similarity:
                continue

            scored.append((index, job_id, title, similarity))

        # Best similarity first; ties keep the caller's input order.
        scored.sort(key=lambda row: (-row[3], row[0]))

        if top_k is not None:
            scored = scored[:top_k]

        results: list[dict[str, Any]] = []

        for rank, (_, job_id, title, similarity) in enumerate(
            scored, start=1
        ):
            score = to_semantic_score(similarity)

            results.append(
                {
                    "rank": rank,
                    "job_id": job_id,
                    "job_title": title,
                    "similarity": round(similarity, 4),
                    "semantic_score": score,
                    "semantic_tier": semantic_tier(score),
                }
            )

        return results

    def explain_match(
        self,
        text1: str,
        text2: str,
        *,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        """
        The best-matching passage pairs between two texts.

        Picks the most similar (text1 passage, text2 passage) pair, then
        the best pair among the passages not yet used, and so on, so the
        returned passages are distinct. A text short enough for one chunk
        is returned whole.
        """

        if not isinstance(top_k, int) or isinstance(top_k, bool):
            raise TypeError("top_k must be an integer.")

        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        prepared1 = _prepare_text(text1, "text1")
        prepared2 = _prepare_text(text2, "text2")

        chunks1 = self._chunk(prepared1)
        chunks2 = self._chunk(prepared2)

        matrix1, matrix2 = self._embed_many([prepared1, prepared2])

        if (
            matrix1.shape[0] != len(chunks1)
            or matrix2.shape[0] != len(chunks2)
        ):
            raise RuntimeError("Chunk and embedding counts do not match.")

        similarities = matrix1 @ matrix2.T
        working = similarities.astype(np.float64, copy=True)

        picks: list[dict[str, Any]] = []

        for _ in range(min(top_k, working.shape[0], working.shape[1])):
            i, j = np.unravel_index(int(np.argmax(working)), working.shape)

            picks.append(
                {
                    "similarity": round(
                        _clamp_cosine(float(similarities[i, j])), 4
                    ),
                    "text1_passage": chunks1[i],
                    "text2_passage": chunks2[j],
                }
            )

            working[i, :] = -np.inf
            working[:, j] = -np.inf

        return picks


# ============================================================
# MODULE-LEVEL API (shared default matcher)
# ============================================================

_default_matcher: Optional[SemanticMatcher] = None
_default_matcher_lock = threading.Lock()


def get_default_matcher() -> SemanticMatcher:
    """The shared matcher used by the module-level functions below."""

    global _default_matcher

    if _default_matcher is None:
        with _default_matcher_lock:
            if _default_matcher is None:
                _default_matcher = SemanticMatcher()

    return _default_matcher


def calculate_semantic_similarity(
    text1: str,
    text2: str,
) -> float:
    """
    Calculate semantic similarity between two pieces of text.

    Returns:
        float:
            Cosine similarity score.
    """

    return get_default_matcher().similarity(text1, text2)


def rank_jobs_for_resume(
    resume_text: str,
    jobs: Iterable[Any],
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """See SemanticMatcher.rank_jobs."""

    return get_default_matcher().rank_jobs(resume_text, jobs, **kwargs)


def explain_semantic_match(
    text1: str,
    text2: str,
    *,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """See SemanticMatcher.explain_match."""

    return get_default_matcher().explain_match(text1, text2, top_k=top_k)


# ============================================================
# OFFLINE SELF-TEST (no model, no network)
# ============================================================

class _HashingEncoder:
    """
    Deterministic bag-of-words stand-in for SentenceTransformer.

    Used only by the offline self-test so the logic in this module can be
    checked without downloading a model. It is NOT a semantic model:
    texts score as similar only when they share words. max_words emulates
    a model that silently ignores everything past its input limit.
    """

    def __init__(self, dim: int = 256, max_words: Optional[int] = None):
        self.dim = dim
        self.max_words = max_words
        self.calls = 0
        self.texts_encoded = 0

    def encode(
        self,
        sentences: Sequence[str],
        batch_size: int = 32,
        convert_to_numpy: bool = True,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:

        self.calls += 1
        self.texts_encoded += len(sentences)

        rows = []

        for sentence in sentences:
            vector = np.zeros(self.dim, dtype=np.float32)
            words = re.findall(r"[a-z0-9]+", sentence.lower())

            if self.max_words is not None:
                words = words[: self.max_words]

            for word in words:
                digest = hashlib.sha256(word.encode("utf-8")).digest()
                vector[int.from_bytes(digest[:4], "big") % self.dim] += 1.0

            if normalize_embeddings:
                norm = float(np.linalg.norm(vector))
                if norm > 0:
                    vector /= norm

            rows.append(vector)

        return np.stack(rows)


def self_test() -> None:
    """
    Offline logic tests using a stand-in encoder.

    These check chunking, caching, ranking, scoring and validation. They
    do NOT measure how good the real model's similarities are.
    """

    def check(condition: bool, message: str) -> None:
        # Explicit raise rather than `assert`, so the checks still run
        # under `python -O`.
        if not condition:
            raise AssertionError(message)

    def expect_error(exc_type: type, func: Any, *args: Any, **kw: Any):
        try:
            func(*args, **kw)
        except exc_type:
            return
        raise AssertionError(
            f"expected {exc_type.__name__} from {getattr(func, '__name__', func)}"
        )

    # ---- text preparation ------------------------------------

    check(
        _prepare_text("  a \x00 b\n\tc ", "t") == "a b c",
        "whitespace/control characters were not normalized",
    )
    expect_error(TypeError, _prepare_text, None, "t")
    expect_error(TypeError, _prepare_text, 123, "t")
    expect_error(ValueError, _prepare_text, "   \n ", "t")
    expect_error(ValueError, _prepare_text, "x" * (MAX_TEXT_CHARS + 1), "t")

    # ---- chunking --------------------------------------------

    words = [f"w{i}" for i in range(500)]
    text = " ".join(words)
    chunks = split_into_chunks(text, chunk_words=120, overlap_words=20)

    check(len(chunks) == 5, f"expected 5 chunks, got {len(chunks)}")
    check(
        all(len(c.split()) <= 120 for c in chunks),
        "a chunk exceeded chunk_words",
    )
    check(
        chunks[0].split()[100:] == chunks[1].split()[:20],
        "consecutive chunks should overlap by overlap_words",
    )
    check(
        chunks[-1].split()[-1] == "w499",
        "last chunk must reach the end of the text",
    )
    check(
        split_into_chunks("short text") == ["short text"],
        "short text should stay a single chunk",
    )
    check(
        len(split_into_chunks(text, chunk_words=10, overlap_words=0,
                              max_chunks=3)) == 3,
        "max_chunks was not enforced",
    )
    expect_error(ValueError, split_into_chunks, "a b", chunk_words=0)
    expect_error(
        ValueError, split_into_chunks, "a b", chunk_words=10, overlap_words=10
    )
    expect_error(ValueError, split_into_chunks, "a b", overlap_words=-1)
    expect_error(ValueError, split_into_chunks, "a b", max_chunks=0)

    # ---- scoring ---------------------------------------------

    check(to_semantic_score(0.5) == 50.0, "0.5 should score 50")
    check(to_semantic_score(-0.3) == 0.0, "negative should clamp to 0")
    check(to_semantic_score(1.2) == 100.0, "above 1 should clamp to 100")
    check(
        to_semantic_score(0.5, floor=0.2, ceiling=0.8) == 50.0,
        "floor/ceiling rescale is wrong",
    )
    expect_error(ValueError, to_semantic_score, 0.5, floor=1.0, ceiling=1.0)
    expect_error(ValueError, to_semantic_score, float("nan"))
    check(semantic_tier(60.0) == "High", "60 should be High")
    check(semantic_tier(59.99) == "Medium", "59.99 should be Medium")
    check(semantic_tier(35.0) == "Medium", "35 should be Medium")
    check(semantic_tier(34.99) == "Low", "34.99 should be Low")

    # ---- similarity ------------------------------------------

    resume = (
        "business analyst sql data analysis etl reporting jira tableau "
        "data migration requirement analysis"
    )
    related = (
        "senior business analyst sql data analysis etl reporting "
        "requirements jira data migration"
    )
    unrelated = (
        "graphic designer photoshop illustrator branding logo design "
        "visual communication"
    )

    matcher = SemanticMatcher(encoder=_HashingEncoder())

    related_score = matcher.similarity(resume, related)
    unrelated_score = matcher.similarity(resume, unrelated)

    check(
        related_score > unrelated_score + 0.2,
        f"related ({related_score:.3f}) should clearly beat "
        f"unrelated ({unrelated_score:.3f})",
    )
    check(
        abs(matcher.similarity(resume, resume) - 1.0) < 1e-5,
        "identical texts should score ~1.0",
    )
    check(
        abs(
            matcher.similarity(resume, related)
            - matcher.similarity(related, resume)
        ) < 1e-6,
        "similarity should be symmetric",
    )
    expect_error(TypeError, matcher.similarity, None, resume)
    expect_error(ValueError, matcher.similarity, resume, "  ")

    # ---- long text: the tail must count ----------------------
    #
    # The stand-in encoder ignores everything past 200 words, like a
    # model with an input limit. A single huge chunk loses the tail;
    # chunking keeps it.

    filler = " ".join(f"filler{i}" for i in range(400))
    tail = "sql etl tableau jira reporting migration " * 5
    long_resume = filler + " " + tail
    tail_job = "sql etl tableau jira reporting migration"

    chunked = SemanticMatcher(
        encoder=_HashingEncoder(max_words=200),
        chunk_words=100,
        overlap_words=10,
    )
    single_chunk = SemanticMatcher(
        encoder=_HashingEncoder(max_words=200),
        chunk_words=100_000,
        overlap_words=0,
    )

    chunked_score = chunked.similarity(long_resume, tail_job)
    single_score = single_chunk.similarity(long_resume, tail_job)

    check(
        chunked_score > single_score + 0.05,
        f"chunking should see the tail (chunked={chunked_score:.3f}, "
        f"single={single_score:.3f})",
    )

    # ---- cache -----------------------------------------------

    encoder = _HashingEncoder()
    cached = SemanticMatcher(encoder=encoder)

    cached.similarity(resume, related)
    check(encoder.calls == 1, "both texts should share one encode call")
    check(encoder.texts_encoded == 2, "expected exactly 2 chunks encoded")

    cached.similarity(resume, related)
    cached.similarity(resume, resume)
    check(encoder.calls == 1, "cached texts must not be re-encoded")

    small = SemanticMatcher(encoder=_HashingEncoder(), cache_size=2)
    small.similarity("alpha beta", "gamma delta")
    small.similarity("epsilon zeta", "eta theta")
    check(len(small._cache) == 2, "cache should be capped at cache_size")

    no_cache = SemanticMatcher(encoder=_HashingEncoder(), cache_size=0)
    no_cache.similarity(resume, related)
    check(len(no_cache._cache) == 0, "cache_size=0 should not cache")

    cached.clear_cache()
    check(len(cached._cache) == 0, "clear_cache should empty the cache")

    expect_error(ValueError, SemanticMatcher, cache_size=-1)
    expect_error(TypeError, SemanticMatcher, cache_size=True)

    # ---- rank_jobs -------------------------------------------

    rank_encoder = _HashingEncoder()
    ranker = SemanticMatcher(encoder=rank_encoder)

    jobs = [
        {"job_id": 101, "job_title": "Graphic Designer",
         "description": unrelated},
        {"job_id": 102, "job_title": "Senior BA", "description": related},
        {"job_id": 103, "job_title": "Empty", "description": "   "},
        "not a dict but a description " + related,
        42,
    ]
    snapshot = repr(jobs)

    ranked = ranker.rank_jobs(resume, jobs)

    check(
        [r["job_id"] for r in ranked] == [102, 3, 101],
        f"unexpected ranking: {[r['job_id'] for r in ranked]}",
    )
    check(
        [r["rank"] for r in ranked] == [1, 2, 3],
        "ranks should be consecutive from 1",
    )
    check(ranked[0]["job_title"] == "Senior BA", "job_title not carried over")
    check(
        all(0.0 <= r["semantic_score"] <= 100.0 for r in ranked),
        "semantic_score out of range",
    )
    check(repr(jobs) == snapshot, "rank_jobs modified its input")
    check(
        rank_encoder.calls == 1,
        "resume and all jobs should be encoded in a single call",
    )

    ranker.rank_jobs(resume, jobs)
    check(rank_encoder.calls == 1, "second ranking should be fully cached")

    check(
        len(ranker.rank_jobs(resume, jobs, top_k=1)) == 1,
        "top_k should limit results",
    )

    midpoint = (related_score + unrelated_score) / 2
    filtered = ranker.rank_jobs(resume, jobs, min_similarity=midpoint)
    check(
        101 not in [r["job_id"] for r in filtered]
        and 102 in [r["job_id"] for r in filtered],
        "min_similarity did not filter correctly",
    )

    check(
        ranker.rank_jobs(resume, [{"description": ""}]) == [],
        "no valid jobs should give an empty list",
    )
    expect_error(TypeError, ranker.rank_jobs, resume, "a string")
    expect_error(TypeError, ranker.rank_jobs, resume, {"job_id": 1})
    expect_error(ValueError, ranker.rank_jobs, resume, jobs, top_k=0)
    expect_error(TypeError, ranker.rank_jobs, resume, jobs, top_k=True)
    expect_error(
        ValueError, ranker.rank_jobs, resume, jobs, min_similarity=2.0
    )

    # ---- explain_match ---------------------------------------

    passages = chunked.explain_match(long_resume, tail_job, top_k=2)

    check(
        len(passages) == 1,
        "one job chunk can only pair with one resume passage",
    )
    check(
        "sql" in passages[0]["text1_passage"],
        "best passage should be the tail that mentions sql",
    )
    check(passages[0]["similarity"] > 0.3, "best passage similarity too low")

    two_way = SemanticMatcher(
        encoder=_HashingEncoder(), chunk_words=10, overlap_words=0
    )
    doc_a = " ".join(f"aa{i}" for i in range(10)) + " " + " ".join(
        f"bb{i}" for i in range(10)
    )
    doc_b = " ".join(f"bb{i}" for i in range(10)) + " " + " ".join(
        f"aa{i}" for i in range(10)
    )
    pairs = two_way.explain_match(doc_a, doc_b, top_k=2)
    check(len(pairs) == 2, "expected two passage pairs")
    check(
        pairs[0]["text1_passage"] != pairs[1]["text1_passage"]
        and pairs[0]["text2_passage"] != pairs[1]["text2_passage"],
        "passage pairs should be distinct",
    )
    check(
        all(p["similarity"] > 0.99 for p in pairs),
        "each half should match its counterpart",
    )
    expect_error(ValueError, chunked.explain_match, resume, related, top_k=0)
    expect_error(TypeError, chunked.explain_match, resume, related, top_k=True)

    print("Self-test passed.")


# ============================================================
# DEMO / CLI
# ============================================================

def run_demo() -> None:
    """The original demo, extended. Loads the real model."""

    resume_text = """
    Experienced Business Analyst with strong knowledge of
    SQL, data analysis, ETL, reporting, Jira and Tableau.
    Worked on data migration, requirement analysis and
    business process improvement.
    """

    related_job = """
    Looking for a Senior Business Analyst with experience in
    SQL, data analysis, ETL, reporting, business requirements,
    Jira and data migration.
    """

    unrelated_job = """
    We are looking for a graphic designer with experience in
    Photoshop, Illustrator, branding, logo design and visual
    communication.
    """

    print("=" * 70)
    print("LOADING SEMANTIC AI MODEL")
    print("=" * 70)

    get_model()

    print("Model loaded successfully.")

    print("\n" + "=" * 70)
    print("SEMANTIC SIMILARITY TEST")
    print("=" * 70)

    matcher = get_default_matcher()

    related = matcher.match(resume_text, related_job)
    unrelated = matcher.match(resume_text, unrelated_job)

    for label, result in (
        ("Resume vs Related Job", related),
        ("Resume vs Unrelated Job", unrelated),
    ):
        print(f"\n{label}")
        print(f"Cosine Similarity : {result['similarity']:.4f}")
        print(f"Semantic Score    : {result['semantic_score']:.2f}")
        print(f"Semantic Tier     : {result['semantic_tier']}")

    print("\n" + "=" * 70)
    print("RANKING (one resume vs several jobs)")
    print("=" * 70)

    ranked = matcher.rank_jobs(
        resume_text,
        [
            {"job_id": 1, "job_title": "Senior Business Analyst",
             "description": related_job},
            {"job_id": 2, "job_title": "Graphic Designer",
             "description": unrelated_job},
        ],
    )

    for row in ranked:
        print(
            f"{row['rank']}. {row['job_title']:<26} "
            f"similarity={row['similarity']:.4f}  "
            f"score={row['semantic_score']:.2f}  [{row['semantic_tier']}]"
        )

    print("\n" + "=" * 70)
    print("BEST MATCHING PASSAGES")
    print("=" * 70)

    for pair in matcher.explain_match(resume_text, related_job, top_k=1):
        print(f"Similarity : {pair['similarity']:.4f}")
        print(f"Resume     : {pair['text1_passage']}")
        print(f"Job        : {pair['text2_passage']}")

    print("\n" + "=" * 70)
    print("TEST COMPLETED")
    print("=" * 70)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Semantic resume/job similarity."
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run the offline logic tests (no model download).",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if args.self_test:
        self_test()
        return 0

    try:
        run_demo()
    except RuntimeError as exc:
        logger.error("%s", exc)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())