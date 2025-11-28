#!/usr/bin/env python3
"""
annotate_corpus.py

Tag the poetry corpus with POS tags using the same spaCy-based pipeline
as build_profile.py, and print the annotations for quick inspection.
"""

import argparse
import json
from typing import List

import spacy

from build_profile import load_lines, tag_corpus


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Annotate the corpus with POS tags and print the result."
    )
    parser.add_argument(
        "--poems",
        type=str,
        default="data/poems_raw.txt",
        help="Path to raw poems text file (one line per poem line).",
    )
    parser.add_argument(
        "--max-lines",
        type=int,
        default=None,
        help="Optional max number of lines to tag (useful for quick checks).",
    )
    parser.add_argument(
        "--json-lines",
        action="store_true",
        help="If set, print each annotated line as a JSON object.",
    )
    return parser.parse_args()


SUFFIX_PARTS = {"'s", "’s", "n't", "n’t"}


def merge_suffix_parts(tokens: List[str], pos: List[str]) -> tuple[List[str], List[str]]:
    """
    Merge possessive/negation clitics into the preceding token and keep the
    preceding POS (avoid PART on "'s"/"n't").
    """
    merged_tokens: List[str] = []
    merged_pos: List[str] = []

    for tok, tag in zip(tokens, pos):
        if merged_tokens and tok.lower() in SUFFIX_PARTS:
            merged_tokens[-1] = merged_tokens[-1] + tok
            # POS stays as whatever the previous token was
            continue

        merged_tokens.append(tok)
        merged_pos.append(tag)

    return merged_tokens, merged_pos


def format_pairs(tokens: List[str], pos: List[str]) -> str:
    """Format token/POS pairs as a single string for readability."""
    return " ".join(f"{tok}/{p}" for tok, p in zip(tokens, pos))


def main() -> None:
    args = parse_args()

    lines = load_lines(args.poems)
    print(f"Loaded {len(lines)} lines from {args.poems}")

    print("Loading spaCy model (en_core_web_sm) ...")
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError as exc:
        raise RuntimeError(
            "spaCy model 'en_core_web_sm' is not installed. "
            "Install it with: python -m spacy download en_core_web_sm"
        ) from exc

    print("Tagging corpus ...")
    tagged = tag_corpus(nlp, lines, max_lines=args.max_lines)
    print(f"Tagged {len(tagged)} lines. Annotations:")

    for idx, (original, ann) in enumerate(zip(lines, tagged), start=1):
        tokens, pos = merge_suffix_parts(ann["tokens"], ann["pos"])

        if args.json_lines:
            print(
                json.dumps(
                    {
                        "line_number": idx,
                        "text": original,
                        "tokens": tokens,
                        "pos": pos,
                    },
                    ensure_ascii=False,
                )
            )
        else:
            pairs = format_pairs(tokens, pos)
            print(f"{idx}: {original}")
            print(f"   {pairs}")


if __name__ == "__main__":
    main()
