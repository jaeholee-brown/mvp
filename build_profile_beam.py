#!/usr/bin/env python3
"""
build_profile_beam.py

Copy of build_profile that writes beam-specific outputs so existing files stay intact.

Outputs (to --outdir, default: ./data):

- pos_model_beam.json
    {
      "initial": {tag: prob, ...},
      "bigram": {prev_tag: {tag: prob, ...}, ...},
      "length_hist": {str(length): prob, ...}
    }

- words_by_pos_beam.json
    {
      "NOUN": ["heart", "world", ...],
      "VERB": ["eat", "burn", ...],
      ...
    }

- rank_windows_beam.json  (if --estimate-rank-windows is used and score_candidates_with_llm is implemented)
    {
      "NOUN": {
        "low_rank": 5,
        "high_rank": 14,
        "quantiles": {"0.25": 5, "0.50": 8, "0.75": 14}
      },
      ...
    }
"""

import argparse
import collections
import json
import os
import random
import statistics
import time
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Tuple, Iterable, Optional, Set

import spacy
try:
    from openai import OpenAI
except ImportError as e:  # pragma: no cover
    OpenAI = None
    _IMPORT_ERROR = e
else:
    _IMPORT_ERROR = None

# Lazy-init global client so you can reuse this module from other scripts.
_LLM_CLIENT: Optional["OpenAI"] = None
_VERBOSE = os.getenv("BUILD_PROFILE_VERBOSE", "").lower() in {"1", "true", "yes"}
_LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT_SECONDS", "90"))
_LLM_BATCH_SIZE = max(1, int(os.getenv("LLM_BATCH_SIZE", "256")))
_LLM_MAX_WORKERS = max(1, int(os.getenv("LLM_MAX_WORKERS", "8")))

logging.basicConfig(
    level=logging.DEBUG if _VERBOSE else logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

try:
    import numpy as np
except ImportError:
    np = None  # We'll fall back to pure Python quantiles if needed.


# -----------------------------
# Utility
# -----------------------------


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def load_lines(path: str) -> List[str]:
    """Load non-empty, stripped lines from a UTF-8 text file."""
    lines: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                lines.append(line)
    return lines


def save_json(obj, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=True)


def chunked(seq: List[str], size: int) -> Iterable[List[str]]:
    """Yield successive chunks from seq of length <= size."""
    for i in range(0, len(seq), size):
        yield seq[i : i + size]


# -----------------------------
# POS tagging and mapping
# -----------------------------


COARSE_TAGS: Set[str] = {
    "ADJ",
    "ADP",
    "ADV",
    "AUX",
    "CCONJ",
    "DET",
    "INTJ",
    "NOUN",
    "NUM",
    "PART",
    "PRON",
    "PROPN",
    "PUNCT",
    "SCONJ",
    "SYM",
    "VERB",
    "X",
}


def to_coarse_pos(spacy_pos: str) -> str:
    """
    Map spaCy's coarse POS tag to our coarse tag set.

    For now we mostly keep spaCy's POS as-is, but we collapse some rare types into OTHER.
    """
    if spacy_pos not in COARSE_TAGS:
        return "OTHER"
    if spacy_pos in {"INTJ", "SYM", "X"}:
        return "OTHER"
    return spacy_pos


SUFFIX_PARTS = {"'s", "’s", "n't", "n’t"}


def merge_suffix_parts(tokens: List[str], pos: List[str]) -> Tuple[List[str], List[str]]:
    """
    Merge possessive/negation clitics (spaCy PART) into the previous token and
    keep the previous POS tag.
    """
    merged_tokens: List[str] = []
    merged_pos: List[str] = []

    for tok, tag in zip(tokens, pos):
        if merged_tokens and tok.lower() in SUFFIX_PARTS:
            merged_tokens[-1] = merged_tokens[-1] + tok
            # POS stays as previous tag; skip adding a new tag
            continue

        merged_tokens.append(tok)
        merged_pos.append(tag)

    return merged_tokens, merged_pos


def tag_corpus(
    nlp, lines: List[str], max_lines: Optional[int] = None
) -> List[Dict[str, List[str]]]:
    """
    POS-tag each line using spaCy, returning a list of dicts:
        {"tokens": [...], "pos": [...]}
    """
    if max_lines is not None:
        lines = lines[:max_lines]

    tagged: List[Dict[str, List[str]]] = []

    for doc in nlp.pipe(lines, batch_size=64):
        tokens = [t.text for t in doc if not t.is_space]
        pos = [to_coarse_pos(t.pos_) for t in doc if not t.is_space]

        tokens, pos = merge_suffix_parts(tokens, pos)

        if tokens:
            tagged.append({"tokens": tokens, "pos": pos})

    return tagged


# -----------------------------
# POS pattern model (line-by-line)
# -----------------------------


def build_pos_model(tagged_lines: List[Dict[str, List[str]]]) -> Dict:
    """
    Build:
      - P_initial(tag)
      - P(tag_t | tag_{t-1}) bigram model
      - distribution of line lengths (in tokens)
    """
    initial_counts: collections.Counter = collections.Counter()
    bigram_counts: Dict[str, collections.Counter] = collections.defaultdict(
        collections.Counter
    )
    length_counts: collections.Counter = collections.Counter()

    for line in tagged_lines:
        pos_seq = line["pos"]
        if not pos_seq:
            continue

        # Length
        length_counts[len(pos_seq)] += 1

        # Initial tag
        initial_counts[pos_seq[0]] += 1

        # Bigrams
        for prev, cur in zip(pos_seq[:-1], pos_seq[1:]):
            bigram_counts[prev][cur] += 1

    # Normalize to probabilities with simple Laplace smoothing
    initial_total = sum(initial_counts.values())
    all_tags = sorted({tag for line in tagged_lines for tag in line["pos"]})

    initial_probs: Dict[str, float] = {}
    for tag in all_tags:
        initial_probs[tag] = (initial_counts[tag] + 1.0) / (initial_total + len(all_tags))

    bigram_probs: Dict[str, Dict[str, float]] = {}
    for prev_tag in all_tags:
        counts = bigram_counts.get(prev_tag, collections.Counter())
        total = sum(counts.values())
        if total == 0:
            # If we never saw this prev_tag, back off to uniform over tags
            bigram_probs[prev_tag] = {t: 1.0 / len(all_tags) for t in all_tags}
        else:
            bigram_probs[prev_tag] = {}
            for cur_tag in all_tags:
                bigram_probs[prev_tag][cur_tag] = (counts[cur_tag] + 1.0) / (
                    total + len(all_tags)
                )

    length_total = sum(length_counts.values())
    length_hist = {
        str(L): count / length_total for L, count in length_counts.items()
    }

    model = {
        "initial": initial_probs,
        "bigram": bigram_probs,
        "length_hist": length_hist,
    }
    return model


# -----------------------------
# Wordlists per POS (corpus ∪ lexicon)
# -----------------------------


def load_lexicon_tsv(path: str) -> Dict[str, Set[str]]:
    """
    Load a simple TSV lexicon: word \t pos
    Returns dict[pos] = set(words).
    """
    by_pos: Dict[str, Set[str]] = collections.defaultdict(set)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            word, pos = parts[0].strip(), parts[1].strip()
            if not word or not pos:
                continue
            by_pos[pos].add(word)
    return by_pos


def build_words_by_pos(
    tagged_lines: List[Dict[str, List[str]]],
    lexicon_path: Optional[str] = None,
    lowercase: bool = True,
) -> Dict[str, List[str]]:
    """
    Build wordlists per POS from:
      - corpus tokens
      - optional external lexicon TSV (word \t pos).
    """
    by_pos: Dict[str, Set[str]] = collections.defaultdict(set)

    # From corpus
    for line in tagged_lines:
        for tok, pos in zip(line["tokens"], line["pos"]):
            w = tok.lower() if lowercase else tok
            by_pos[pos].add(w)

    # From external lexicon
    if lexicon_path is not None and os.path.exists(lexicon_path):
        lex_by_pos = load_lexicon_tsv(lexicon_path)
        for pos, words in lex_by_pos.items():
            for w in words:
                by_pos[pos].add(w.lower() if lowercase else w)

    # Convert sets to sorted lists for stability
    out: Dict[str, List[str]] = {}
    for pos, words in by_pos.items():
        out[pos] = sorted(words)

    return out


# -----------------------------
# Rank windows per POS (empirical rarity)
# -----------------------------


def default_quantiles(values: List[float], qs: Iterable[float]) -> List[float]:
    """
    Compute quantiles with numpy if available, else using sorted list and interpolation='nearest'-ish.
    """
    if not values:
        return [None for _ in qs]

    sorted_vals = sorted(values)

    if np is not None:
        q_array = np.quantile(sorted_vals, list(qs), method="nearest")
        return [float(x) for x in q_array.tolist()]
    else:
        result: List[float] = []
        n = len(sorted_vals)
        for q in qs:
            # nearest-rank method
            idx = int(round(q * (n - 1)))
            idx = max(0, min(n - 1, idx))
            result.append(float(sorted_vals[idx]))
        return result


def expand_rank_window(
    low_rank: int, high_rank: int, total_candidates: int, min_size: int = 7
) -> Tuple[int, int]:
    """
    Ensure the rank window spans at least `min_size` ranks, without exceeding the available
    number of candidates.
    """
    if total_candidates <= 0:
        return low_rank, high_rank

    low = max(1, low_rank)
    high = max(low, min(total_candidates, high_rank))
    min_size = max(1, min_size)

    # If we have fewer total candidates than the minimum, just use the full range.
    if total_candidates <= min_size:
        return 1, total_candidates

    current_size = high - low + 1
    if current_size >= min_size:
        return low, high

    needed = min_size - current_size
    space_down = low - 1
    space_up = total_candidates - high

    # First try to expand symmetrically.
    expand_down = min(space_down, (needed + 1) // 2)
    expand_up = min(space_up, needed - expand_down)

    low -= expand_down
    high += expand_up

    # If still short, keep expanding using remaining room (favoring upward expansion first).
    current_size = high - low + 1
    remaining = min_size - current_size

    if remaining > 0:
        extra_up = min(space_up - expand_up, remaining)
        high += extra_up
        remaining -= extra_up

    if remaining > 0:
        extra_down = min(space_down - expand_down, remaining)
        low -= extra_down

    return low, high


# -----------------------------
# LLM scoring (rank windows)
# -----------------------------


def _get_llm_client():
    """
    Return a singleton OpenAI-compatible client for scoring.
    Uses OPENAI_API_KEY or LLM_API_KEY, and optional LLM_API_BASE_URL.
    """
    global _LLM_CLIENT

    if _LLM_CLIENT is not None:
        if _VERBOSE:
            logger.debug("Reusing cached LLM client")
        return _LLM_CLIENT

    if OpenAI is None:
        raise RuntimeError(
            "openai Python client is not installed. Run `pip install openai`."
        ) from _IMPORT_ERROR

    api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Set LLM_API_KEY or OPENAI_API_KEY in your environment "
            "before calling score_candidates_with_llm."
        )

    base_url = os.getenv("LLM_API_BASE_URL")  # e.g. https://api.fireworks.ai/inference/v1
    if _VERBOSE:
        logger.debug("Initializing LLM client with base_url=%s", base_url or "<default>")
    if base_url:
        _LLM_CLIENT = OpenAI(api_key=api_key, base_url=base_url)
    else:
        _LLM_CLIENT = OpenAI(api_key=api_key)

    return _LLM_CLIENT


def _score_single_candidate_with_completions(
    prefix: str,
    candidate: str,
    *,
    model: str,
    separator: str = " ",
    max_retries: int = 3,
    retry_backoff: float = 1.5,
) -> Optional[float]:
    """
    Legacy-style scoring for models that support the /completions endpoint.
    """
    client = _get_llm_client()

    prefix = prefix or ""
    if prefix and not prefix.endswith(separator):
        full_text = prefix + separator + candidate
    else:
        full_text = prefix + candidate

    last_exc: Optional[Exception] = None

    for attempt in range(max_retries):
        try:
            if _VERBOSE:
                logger.debug(
                    "Calling LLM completions for candidate=%s (timeout=%ss)",
                    candidate,
                    _LLM_TIMEOUT,
                )
            completion = client.completions.create(
                model=model,
                prompt=full_text,
                max_tokens=1,
                temperature=0.0,
                echo=True,
                logprobs=1,
                n=1,
                stream=False,
                timeout=_LLM_TIMEOUT,
            )

            choice = completion.choices[0]
            lp = choice.logprobs

            if lp is None or lp.token_logprobs is None or lp.tokens is None:
                return None

            tokens = lp.tokens
            token_logprobs = lp.token_logprobs
            text_offsets = lp.text_offset
            echoed_text = choice.text

            if not echoed_text.endswith(candidate):
                idx = echoed_text.rfind(candidate)
                if idx == -1:
                    return None
                candidate_start = idx
                candidate_end = idx + len(candidate)
            else:
                candidate_end = len(echoed_text)
                candidate_start = candidate_end - len(candidate)

            total_logprob = 0.0
            any_token = False

            for tok, lp_val, offset in zip(tokens, token_logprobs, text_offsets):
                if lp_val is None:
                    continue

                span_start = offset
                span_end = offset + len(tok)

                if span_end <= candidate_start:
                    continue
                if span_start >= candidate_end:
                    continue

                total_logprob += lp_val
                any_token = True

            return total_logprob if any_token else None

        except Exception as exc:  # pragma: no cover - network / provider dependent
            last_exc = exc
            if _VERBOSE:
                logger.warning(
                    "Error scoring candidate %s (attempt %d/%d): %s",
                    candidate,
                    attempt + 1,
                    max_retries,
                    exc,
                )
            if attempt + 1 >= max_retries:
                raise RuntimeError(
                    f"Failed to score candidate {candidate!r} after {max_retries} attempts"
                ) from last_exc
            time.sleep(retry_backoff ** attempt)

    return None


def _score_batch_with_completions(
    prefix: str,
    candidates: List[str],
    *,
    model: str,
    separator: str = " ",
) -> Dict[str, float]:
    """
    Score a batch of candidates with a single /completions call using the prompt-list feature.
    """
    client = _get_llm_client()
    prompts: List[str] = []
    full_texts: List[str] = []
    for cand in candidates:
        prefix_safe = prefix or ""
        if prefix_safe and not prefix_safe.endswith(separator):
            ft = prefix_safe + separator + cand
        else:
            ft = prefix_safe + cand
        prompts.append(ft)
        full_texts.append(ft)

    if _VERBOSE:
        logger.debug(
            "Batch scoring %d candidates with model=%s (timeout=%ss)",
            len(candidates),
            model,
            _LLM_TIMEOUT,
        )

    completion = client.completions.create(
        model=model,
        prompt=prompts,
        max_tokens=1,
        temperature=0.0,
        echo=True,
        logprobs=1,
        n=1,
        stream=False,
        timeout=_LLM_TIMEOUT,
    )

    scores: Dict[str, float] = {}
    for cand, ft, choice in zip(candidates, full_texts, completion.choices):
        lp = _extract_logprob_from_choice(choice, cand, full_text=ft)
        if lp is not None:
            scores[cand] = lp
    if _VERBOSE:
        logger.debug(
            "Batch scored %d/%d candidates", len(scores), len(candidates)
        )
    return scores


def _extract_logprob_from_choice(
    choice,
    candidate: str,
    *,
    full_text: str,
) -> Optional[float]:
    """
    Extract summed logprob of the candidate suffix from a completion choice.
    """
    lp = choice.logprobs
    if lp is None or lp.token_logprobs is None or lp.tokens is None:
        return None

    tokens = lp.tokens
    token_logprobs = lp.token_logprobs
    text_offsets = lp.text_offset
    echoed_text = choice.text if hasattr(choice, "text") else full_text

    if not echoed_text.endswith(candidate):
        idx = echoed_text.rfind(candidate)
        if idx == -1:
            return None
        candidate_start = idx
        candidate_end = idx + len(candidate)
    else:
        candidate_end = len(echoed_text)
        candidate_start = candidate_end - len(candidate)

    total_logprob = 0.0
    any_token = False

    for tok, lp_val, offset in zip(tokens, token_logprobs, text_offsets):
        if lp_val is None:
            continue

        span_start = offset
        span_end = offset + len(tok)

        if span_end <= candidate_start:
            continue
        if span_start >= candidate_end:
            continue

        total_logprob += lp_val
        any_token = True

    return total_logprob if any_token else None


def score_candidates_with_llm(
    prefix: str,
    candidate_words: List[str],
    *,
    model: Optional[str] = None,
    separator: str = " ",
) -> Dict[str, float]:
    """
    Score a list of candidate words under an external LLM using logprobs.

    Args:
        prefix:
            The text *before* the candidate position, e.g. "I will eat my".
            (No trailing space required; we'll add one if needed.)
        candidate_words:
            List of candidate completions (words or short phrases).
        model:
            Completion-style model that supports `echo=True` + `logprobs`.
            If None, read from LLM_SCORING_MODEL env var.
        separator:
            String inserted between prefix and candidate (default: single space).

    Returns:
        Dict mapping candidate string -> logprob (float, natural log).
        Candidates that could not be scored are omitted.
    """
    if not candidate_words:
        return {}

    model_name = model or os.getenv("LLM_SCORING_MODEL")
    if not model_name:
        raise RuntimeError(
            "You must pass `model=` or set LLM_SCORING_MODEL in the environment.\n"
            "It should be a *completions* model that supports `echo` + `logprobs`."
        )

    scores: Dict[str, float] = {}

    # Build batches
    batches = list(chunked(candidate_words, _LLM_BATCH_SIZE))
    if _VERBOSE:
        logger.info(
            "Scoring %d candidates with model=%s; batches: %d (batch size<=%d, workers=%d)",
            len(candidate_words),
            model_name,
            len(batches),
            _LLM_BATCH_SIZE,
            _LLM_MAX_WORKERS,
        )
    total_batches = len(batches)
    completed_batches = 0
    next_progress = 5  # percent
    

    def process_batch(batch: List[str]) -> Dict[str, float]:
        last_exc: Optional[Exception] = None
        for attempt in range(3):
            try:
                return _score_batch_with_completions(
                    prefix,
                    batch,
                    model=model_name,
                    separator=separator,
                )
            except Exception as exc:  # pragma: no cover - network dependent
                last_exc = exc
                if _VERBOSE:
                    logger.warning(
                        "Error scoring batch (size=%d) attempt %d/3: %s",
                        len(batch),
                        attempt + 1,
                        exc,
                    )
                if attempt + 1 >= 3:
                    raise
                time.sleep(1.5 ** attempt)
        raise last_exc  # should be unreachable

    def log_progress(batch_size: int) -> None:
        nonlocal completed_batches, next_progress
        completed_batches += 1
        pct = int((completed_batches * 100) / total_batches) if total_batches else 100
        if pct >= next_progress:
            logger.info(
                "Progress: %d/%d batches (~%d%%) completed; last batch size=%d",
                completed_batches,
                total_batches,
                pct,
                batch_size,
            )
            next_progress += 5

    if _LLM_MAX_WORKERS > 1 and len(batches) > 1:
        with ThreadPoolExecutor(max_workers=_LLM_MAX_WORKERS) as executor:
            future_map = {executor.submit(process_batch, b): b for b in batches}
            for future in as_completed(future_map):
                batch_scores = future.result()
                scores.update(batch_scores)
                if _VERBOSE:
                    log_progress(len(future_map[future]))
    else:
        for batch in batches:
            batch_scores = process_batch(batch)
            scores.update(batch_scores)
            if _VERBOSE:
                log_progress(len(batch))

    return scores


def estimate_rank_windows(
    tagged_lines: List[Dict[str, List[str]]],
    words_by_pos: Dict[str, List[str]],
    max_samples_per_pos: int = 60,
    max_candidates_per_pos: int = 80,
    random_seed: int = 42,
) -> Dict[str, Dict]:
    """
    For each POS tag T:

      - Sample up to max_samples_per_pos token occurrences of T in the corpus.
      - For each, compute the rank of the *true* word among the candidate words_by_pos[T]
        when scored as next word via score_candidates_with_llm(prefix, candidates).
      - Collect these ranks and compute quantiles, then define a rank window like [25%, 75%].
      - If the resulting window would be narrower than 7 ranks, expand it (bounded by the
        total number of candidates for that POS) to avoid deterministic sampling.

    Returns:
      {
        T: {
          "low_rank": int,
          "high_rank": int,
          "quantiles": {
            "0.25": int,
            "0.50": int,
            "0.75": int
          }
        },
        ...
      }
    """
    random.seed(random_seed)

    # Collect positions by POS
    positions_by_pos: Dict[str, List[Tuple[int, int]]] = collections.defaultdict(list)
    for line_idx, line in enumerate(tagged_lines):
        for token_idx, pos in enumerate(line["pos"]):
            positions_by_pos[pos].append((line_idx, token_idx))

    rank_windows: Dict[str, Dict] = {}

    for pos_tag, positions in positions_by_pos.items():
        if pos_tag not in words_by_pos:
            continue

        if not positions:
            continue

        total_candidates_for_pos = len(words_by_pos[pos_tag])
        if total_candidates_for_pos == 0:
            continue

        # Sample positions
        if len(positions) > max_samples_per_pos:
            sampled_positions = random.sample(positions, max_samples_per_pos)
        else:
            sampled_positions = positions

        # Candidate words for this POS
        candidates = list(words_by_pos[pos_tag])
        if not candidates:
            continue

        if len(candidates) > max_candidates_per_pos:
            candidates = random.sample(candidates, max_candidates_per_pos)

        ranks: List[int] = []

        if _VERBOSE:
            logger.info(
                "Estimating ranks for POS=%s with %d samples and %d candidates",
                pos_tag,
                len(sampled_positions),
                len(candidates),
            )

        for (line_idx, token_idx) in sampled_positions:
            line = tagged_lines[line_idx]
            tokens = line["tokens"]
            target_word = tokens[token_idx]
            prefix_tokens = tokens[:token_idx]

            # Skip if no prefix (beginning of line) – you *can* include these if your scorer handles it.
            prefix = " ".join(prefix_tokens).strip()
            if not prefix:
                continue

            # Ensure target_word is in candidates; if not, we can add it temporarily.
            # Use lowercase normalization to match our words_by_pos building.
            target_lower = target_word.lower()
            if target_lower not in candidates:
                candidates_plus = candidates + [target_lower]
            else:
                candidates_plus = candidates

            # Score
            scores = score_candidates_with_llm(prefix, candidates_plus)
            # Filter to those we actually have scores for and sort
            valid_items = [(w, s) for (w, s) in scores.items() if w in candidates_plus]
            if not valid_items:
                continue

            valid_items.sort(key=lambda x: x[1], reverse=True)  # higher logprob = better

            # Build a mapping word -> rank (1-based)
            rank_map: Dict[str, int] = {}
            for rank, (w, _) in enumerate(valid_items, start=1):
                rank_map[w] = rank

            # We want the rank of the true word (lowercased)
            if target_lower not in rank_map:
                # If we don't have a rank (e.g., scoring failed), skip this sample
                continue

            ranks.append(rank_map[target_lower])

        if not ranks:
            if _VERBOSE:
                logger.info("No ranks computed for POS=%s (skipping)", pos_tag)
            continue

        q25, q50, q75 = default_quantiles(ranks, [0.25, 0.5, 0.75])
        # Convert to ints
        q25_i = int(round(q25))
        q50_i = int(round(q50))
        q75_i = int(round(q75))

        # Define window: [q25, q75]
        low_rank = max(1, q25_i)
        high_rank = max(low_rank, q75_i)

        # Expand narrow windows to avoid deterministic sampling when possible.
        low_rank, high_rank = expand_rank_window(
            low_rank, high_rank, total_candidates_for_pos, min_size=7
        )

        rank_windows[pos_tag] = {
            "low_rank": low_rank,
            "high_rank": high_rank,
            "quantiles": {
                "0.25": q25_i,
                "0.50": q50_i,
                "0.75": q75_i,
            },
        }

    return rank_windows


# -----------------------------
# CLI
# -----------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build stylistic profile (POS model, wordlists, rank windows) from a poetry corpus."
    )
    p.add_argument(
        "--poems",
        type=str,
        default="data/poems_raw.txt",
        help="Path to raw poems text file (one line per poem line).",
    )
    p.add_argument(
        "--lexicon",
        type=str,
        default=None,
        help="Optional path to external lexicon TSV (word<TAB>pos).",
    )
    p.add_argument(
        "--outdir",
        type=str,
        default="data",
        help="Output directory for JSON profiles.",
    )
    p.add_argument(
        "--max-lines",
        type=int,
        default=None,
        help="Optional max number of lines to use from the corpus (for debugging).",
    )
    p.add_argument(
        "--no-rank-windows",
        action="store_true",
        help="If set, skip estimating rank windows (no LLM calls needed).",
    )
    p.add_argument(
        "--max-samples-per-pos",
        type=int,
        default=128,
        help="Max number of token occurrences per POS for rank estimation.",
    )
    p.add_argument(
        "--max-candidates-per-pos",
        type=int,
        default=256,
        help="Max candidate words per POS when scoring ranks.",
    )
    p.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Random seed for sampling positions and candidates.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dir(args.outdir)

    if _VERBOSE:
        logger.info("Verbose logging enabled (BUILD_PROFILE_VERBOSE=1)")

    print(f"Loading poems from {args.poems} ...")
    lines = load_lines(args.poems)
    print(f"Loaded {len(lines)} non-empty lines.")

    print("Loading spaCy model (en_core_web_sm) ...")
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        raise RuntimeError(
            "spaCy model 'en_core_web_sm' is not installed. "
            "Install it with: python -m spacy download en_core_web_sm"
        )

    print("Tagging corpus with POS ...")
    tagged_lines = tag_corpus(nlp, lines, max_lines=args.max_lines)
    print(f"Tagged {len(tagged_lines)} lines.")

    # Build POS model
    print("Building POS pattern model ...")
    pos_model = build_pos_model(tagged_lines)
    pos_model_path = os.path.join(args.outdir, "pos_model_beam.json")
    save_json(pos_model, pos_model_path)
    print(f"Wrote POS model to {pos_model_path}")

    # Build words_by_pos
    if args.lexicon is not None and not os.path.exists(args.lexicon):
        print(f"Warning: lexicon file {args.lexicon} does not exist. Ignoring it.")
        lexicon_path = None
    else:
        lexicon_path = args.lexicon

    print("Building wordlists per POS ...")
    words_by_pos = build_words_by_pos(tagged_lines, lexicon_path=lexicon_path)
    words_by_pos_path = os.path.join(args.outdir, "words_by_pos_beam.json")
    save_json(words_by_pos, words_by_pos_path)
    print(f"Wrote wordlists to {words_by_pos_path}")

    # Optionally estimate rank windows (requires implementing score_candidates_with_llm)
    if args.no_rank_windows:
        print("Skipping rank window estimation (as requested by --no-rank-windows).")
    else:
        print(
            "Estimating rank windows per POS using external LLM (you must implement score_candidates_with_llm)."
        )
        rank_windows = estimate_rank_windows(
            tagged_lines,
            words_by_pos,
            max_samples_per_pos=args.max_samples_per_pos,
            max_candidates_per_pos=args.max_candidates_per_pos,
            random_seed=args.random_seed,
        )
        rank_windows_path = os.path.join(args.outdir, "rank_windows_beam.json")
        save_json(rank_windows, rank_windows_path)
        print(f"Wrote rank windows to {rank_windows_path}")


if __name__ == "__main__":
    main()

'''
python3 build_profile_beam.py \
  --poems data/poems_raw.txt \
  --lexicon data/lexicon.tsv \
  --outdir data
'''
