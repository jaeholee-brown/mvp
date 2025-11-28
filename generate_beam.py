#!/usr/bin/env python3
"""
generate_beam.py

Beam-search variant of the generator that keeps the top-K partial lines
rather than making greedy token-level choices.

Uses:
  - A POS pattern model (pos_model.json)
  - Wordlists per POS (words_by_pos.json)
  - Optional empirical rank windows per POS (rank_windows.json)
  - An external LLM (via score_candidates_with_llm from build_profile.py)

Typical usage:

    python3 generate_beam.py \
        --num-lines 3 \
        --pos-model data/pos_model_beam.json \
        --words-by-pos data/words_by_pos_beam.json \
        --rank-windows data/rank_windows_beam.json \
        --beam-size 5 \
        --beam-pick argmax \
        --model babbage-002 >> generated_poem_beam.txt

Environment variables:

    LLM_API_KEY / OPENAI_API_KEY
    LLM_API_BASE_URL      (optional; for non-OpenAI-compatible endpoints)
    LLM_SCORING_MODEL     (default model if --model not passed)

You must have score_candidates_with_llm implemented in build_profile.py.
"""

import argparse
import json
import math
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from build_profile import score_candidates_with_llm  # reuse scoring logic


# -----------------------------
# JSON utilities
# -----------------------------


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# -----------------------------
# Sampling utilities
# -----------------------------


def sample_from_distribution(dist: Dict[str, float], rng: random.Random) -> str:
    """
    Sample a key from a categorical distribution given as {key: prob}.
    Assumes probs sum to ~1; we normalize just in case.
    """
    keys = list(dist.keys())
    if not keys:
        raise ValueError("Cannot sample from empty distribution.")

    probs = [max(0.0, float(dist[k])) for k in keys]
    total = sum(probs)
    if total <= 0.0:
        # fallback to uniform
        probs = [1.0] * len(keys)
        total = float(len(keys))

    r = rng.random() * total
    cum = 0.0
    for k, p in zip(keys, probs):
        cum += p
        if r <= cum:
            return k
    return keys[-1]


def sample_line_length(
    length_hist: Dict[str, float],
    rng: random.Random,
    min_len: Optional[int] = None,
    max_len: Optional[int] = None,
) -> int:
    """
    Sample a line length from length_hist (string keys), optionally constrained.
    """
    if not length_hist:
        # Fallback to something reasonable
        return 5

    # Filter by min/max if provided
    filtered = {}
    for k, p in length_hist.items():
        try:
            L = int(k)
        except ValueError:
            continue
        if (min_len is not None and L < min_len) or (max_len is not None and L > max_len):
            continue
        filtered[L] = float(p)

    if not filtered:
        # No lengths in range; ignore constraints
        filtered = {int(k): float(v) for k, v in length_hist.items()}

    total = sum(filtered.values())
    if total <= 0.0:
        # Fallback uniform
        keys = list(filtered.keys())
        return rng.choice(keys)

    r = rng.random() * total
    cum = 0.0
    for L, p in sorted(filtered.items()):
        cum += p
        if r <= cum:
            return L
    return max(filtered.keys())


def sample_pos_sequence(
    pos_model: Dict,
    length: int,
    rng: random.Random,
    prev_tag: Optional[str] = None,
) -> List[str]:
    """
    Sample a POS sequence of a given length using:
      - initial distribution (or bigram from prev_tag if provided)
      - bigram transitions
    """
    if length <= 0:
        return []

    initial = pos_model.get("initial", {})
    bigram = pos_model.get("bigram", {})

    if not initial:
        raise ValueError("POS model has no 'initial' distribution.")
    if not bigram:
        raise ValueError("POS model has no 'bigram' distributions.")

    # Sample first tag, optionally conditioned on previous line's final tag
    first_dist = bigram.get(prev_tag, initial) if prev_tag is not None else initial
    tag1 = sample_from_distribution(first_dist, rng)
    seq = [tag1]

    # Sample the rest
    for _ in range(1, length):
        prev = seq[-1]
        trans = bigram.get(prev)
        if not trans:
            # Fallback to initial distribution if we never saw prev
            trans = initial
        next_tag = sample_from_distribution(trans, rng)
        seq.append(next_tag)

    return seq


# -----------------------------
# Candidate selection utilities
# -----------------------------


def apply_rank_window(
    scores: Dict[str, float],
    rank_window: Optional[Tuple[int, int]],
    default_top_k: int,
    rank_expansion: int,
) -> Dict[str, float]:
    """
    Given {candidate: logprob}, restrict to a subset based on rank_window.

    If rank_window is not None:
        - Sort candidates by logprob (desc).
        - Keep candidates whose rank ∈ [low, high].
        - If that set is empty, expand the window by up to `rank_expansion`.
    Else:
        - Keep top `default_top_k` candidates.

    Returns a *filtered* scores dict.
    """
    if not scores:
        return {}

    sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    n = len(sorted_items)

    if rank_window is None:
        # Simple top-k
        k = min(default_top_k, n)
        return dict(sorted_items[:k])

    low, high = rank_window
    low = max(1, int(low))
    high = max(low, int(high))

    # Try increasing window up to rank_expansion if necessary
    for extra in range(rank_expansion + 1):
        cur_low = max(1, low - extra)
        cur_high = min(n, high + extra)

        selected = {
            cand: lp
            for rank, (cand, lp) in enumerate(sorted_items, start=1)
            if cur_low <= rank <= cur_high
        }

        if selected:
            return selected

    # If we still have nothing, fallback to top-k
    k = min(default_top_k, n)
    return dict(sorted_items[:k])


@dataclass
class BeamItem:
    tokens: List[str]
    score: float


# -----------------------------
# Line generation
# -----------------------------


def _fallback_candidates(
    words_by_pos: Dict[str, List[str]],
    pos_tag: str,
    rng: random.Random,
) -> List[str]:
    """Pick a candidate set for the POS or fall back to any known word."""
    candidates = words_by_pos.get(pos_tag, [])
    if candidates:
        return candidates

    all_words_flat = [w for words in words_by_pos.values() for w in words]
    if not all_words_flat:
        return []
    return all_words_flat


def _build_prefix(global_prefix: str, tokens: Sequence[str], separator: str) -> str:
    local_prefix = separator.join(tokens).strip()
    if global_prefix:
        return global_prefix if not local_prefix else global_prefix + "\n" + local_prefix
    return local_prefix


def _select_from_beam(beam: List[BeamItem], rng: random.Random, temperature: float) -> BeamItem:
    """Sample a final beam item with weights ∝ exp(score / temperature)."""
    if not beam:
        raise ValueError("Cannot pick from empty beam.")
    if len(beam) == 1 or temperature <= 0.0:
        return max(beam, key=lambda x: x.score)

    scores = [item.score for item in beam]
    max_score = max(scores)
    weights = [math.exp((s - max_score) / temperature) for s in scores]
    total = sum(weights)
    if total <= 0.0:
        return max(beam, key=lambda x: x.score)

    r = rng.random() * total
    cum = 0.0
    for item, w in zip(beam, weights):
        cum += w
        if r <= cum:
            return item
    return beam[-1]


def generate_line_beam(
    pos_model: Dict,
    words_by_pos: Dict[str, List[str]],
    rank_windows: Optional[Dict[str, Dict]],
    *,
    model: Optional[str],
    rng: random.Random,
    line_length: Optional[int],
    min_len: Optional[int],
    max_len: Optional[int],
    default_top_k: int,
    rank_expansion: int,
    beam_size: int,
    beam_pick: str,
    beam_temperature: float,
    max_candidates_per_pos: int,
    separator: str,
    prev_pos_tag: Optional[str] = None,
    global_prefix: str = "",
) -> Tuple[str, List[str]]:
    """
    Generate a single line using beam search over word choices.
    """
    length_hist = pos_model.get("length_hist", {})
    L = line_length if line_length is not None else sample_line_length(
        length_hist, rng, min_len=min_len, max_len=max_len
    )
    pos_seq = sample_pos_sequence(pos_model, L, rng, prev_tag=prev_pos_tag)

    beam: List[BeamItem] = [BeamItem(tokens=[], score=0.0)]

    for pos_tag in pos_seq:
        new_beam: List[BeamItem] = []

        for item in beam:
            candidates = _fallback_candidates(words_by_pos, pos_tag, rng)
            if not candidates:
                continue

            if max_candidates_per_pos is not None and len(candidates) > max_candidates_per_pos:
                candidates = rng.sample(candidates, max_candidates_per_pos)

            prefix = _build_prefix(global_prefix, item.tokens, separator)
            scores = score_candidates_with_llm(prefix, candidates, model=model, separator=separator)

            if not scores:
                # If scoring fails, keep moving with a random candidate and zero incremental score.
                chosen = rng.choice(candidates)
                new_beam.append(
                    BeamItem(tokens=item.tokens + [chosen], score=item.score)
                )
                continue

            rw: Optional[Tuple[int, int]] = None
            if rank_windows is not None:
                rw_entry = rank_windows.get(pos_tag)
                if rw_entry is not None:
                    low_rank = rw_entry.get("low_rank")
                    high_rank = rw_entry.get("high_rank")
                    if low_rank is not None and high_rank is not None:
                        rw = (int(low_rank), int(high_rank))

            filtered_scores = apply_rank_window(
                scores,
                rank_window=rw,
                default_top_k=default_top_k,
                rank_expansion=rank_expansion,
            )

            if not filtered_scores:
                chosen = rng.choice(candidates)
                new_beam.append(
                    BeamItem(tokens=item.tokens + [chosen], score=item.score)
                )
                continue

            for cand, lp in filtered_scores.items():
                new_beam.append(
                    BeamItem(tokens=item.tokens + [cand], score=item.score + lp)
                )

        if not new_beam:
            # No expansion possible; return what we have.
            break

        # Keep top-K by cumulative score.
        new_beam.sort(key=lambda x: x.score, reverse=True)
        beam = new_beam[: max(1, beam_size)]

    if not beam:
        return "", pos_seq

    if beam_pick == "sample":
        final_item = _select_from_beam(beam, rng, temperature=beam_temperature)
    else:
        final_item = max(beam, key=lambda x: x.score)

    return separator.join(final_item.tokens), pos_seq


# -----------------------------
# CLI
# -----------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate poetry lines using POS patterns, rank windows, and an external LLM."
    )

    p.add_argument(
        "--pos-model",
        type=str,
        default="data/pos_model_beam.json",
        help="Path to pos_model.json.",
    )
    p.add_argument(
        "--words-by-pos",
        type=str,
        default="data/words_by_pos_beam.json",
        help="Path to words_by_pos.json.",
    )
    p.add_argument(
        "--rank-windows",
        type=str,
        default=None,
        help="Optional path to rank_windows.json. "
             "If not provided or missing tags, falls back to top-k.",
    )
    p.add_argument(
        "--model",
        type=str,
        default=None,
        help="Completion-style LLM model name for scoring. "
             "If omitted, uses LLM_SCORING_MODEL env var.",
    )
    p.add_argument(
        "--num-lines",
        type=int,
        default=5,
        help="Number of lines to generate.",
    )
    p.add_argument(
        "--line-length",
        type=int,
        default=None,
        help="If set, fix line length to this number of tokens. "
             "Otherwise sample from length_hist in pos_model.json.",
    )
    p.add_argument(
        "--min-length",
        type=int,
        default=None,
        help="Minimum line length when sampling from length_hist.",
    )
    p.add_argument(
        "--max-length",
        type=int,
        default=None,
        help="Maximum line length when sampling from length_hist.",
    )
    p.add_argument(
        "--default-top-k",
        type=int,
        default=10,
        help="If no rank window for a POS, restrict to top-k candidates by logprob.",
    )
    p.add_argument(
        "--rank-expansion",
        type=int,
        default=5,
        help="Max amount to expand rank windows up/down if they yield no candidates.",
    )
    p.add_argument(
        "--beam-size",
        type=int,
        default=5,
        help="Number of partial lines to keep after each expansion step.",
    )
    p.add_argument(
        "--beam-pick",
        type=str,
        choices=["argmax", "sample"],
        default="argmax",
        help="How to choose the final line from the completed beam.",
    )
    p.add_argument(
        "--beam-temperature",
        type=float,
        default=0.2,
        help="Temperature for sampling among completed beam lines when --beam-pick=sample.",
    )
    p.add_argument(
        "--max-candidates-per-pos",
        type=int,
        default=256,
        help="Max number of candidate words per POS to score at each position "
             "(subsampled if more). Controls API cost.",
    )
    p.add_argument(
        "--separator",
        type=str,
        default=" ",
        help="Token separator to use when building prefixes and lines.",
    )
    p.add_argument(
        "--random-seed",
        type=int,
        default=123,
        help="Random seed for reproducibility.",
    )

    return p.parse_args()


def main() -> None:
    args = parse_args()

    rng = random.Random(args.random_seed)

    # Load models
    pos_model = load_json(args.pos_model)
    words_by_pos = load_json(args.words_by_pos)

    rank_windows = None
    if args.rank_windows is not None and os.path.exists(args.rank_windows):
        rank_windows = load_json(args.rank_windows)
    elif args.rank_windows is not None:
        print(f"Warning: rank_windows file {args.rank_windows} not found. "
              f"Proceeding without rank windows.")

    model_name = args.model or os.getenv("LLM_SCORING_MODEL")
    if not model_name:
        raise RuntimeError(
            "No model specified. Pass --model or set LLM_SCORING_MODEL in the environment."
        )

    context_text = ""
    prev_pos_tag: Optional[str] = None

    for _ in range(args.num_lines):
        line, pos_seq = generate_line_beam(
            pos_model=pos_model,
            words_by_pos=words_by_pos,
            rank_windows=rank_windows,
            model=model_name,
            rng=rng,
            line_length=args.line_length,
            min_len=args.min_length,
            max_len=args.max_length,
            default_top_k=args.default_top_k,
            rank_expansion=args.rank_expansion,
            beam_size=args.beam_size,
            beam_pick=args.beam_pick,
            beam_temperature=args.beam_temperature,
            max_candidates_per_pos=args.max_candidates_per_pos,
            separator=args.separator,
            prev_pos_tag=prev_pos_tag,
            global_prefix=context_text,
        )
        print(line)

        # Update context for next line
        if pos_seq:
            prev_pos_tag = pos_seq[-1]
        context_text = line if not context_text else context_text + "\n" + line


if __name__ == "__main__":
    main()

'''
python3 generate_beam.py \
    --num-lines 5 \
    --pos-model data/pos_model_beam.json \
    --words-by-pos data/words_by_pos_beam.json \
    --rank-windows data/rank_windows_beam.json \
    --beam-size 5 \
    --beam-pick sample \
    --model davinci-002 >> generated_poem_beam.txt
'''
