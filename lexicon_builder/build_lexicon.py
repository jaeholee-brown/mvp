import glob
import csv
from pathlib import Path

# Point this to the folder containing *.conllu
UD_DIR = Path(__file__).parent

# Map UD UPOS -> your tagset (collapse "weird" stuff into OTHER)
upos_to_lex = {
    "NOUN": "NOUN",
    "VERB": "VERB",
    "ADJ": "ADJ",
    "ADV": "ADV",
    "PRON": "PRON",
    "DET": "DET",
    "ADP": "ADP",
    "CCONJ": "CCONJ",
    "SCONJ": "SCONJ",
    "PART": "PART",
    "PROPN": "PROPN",
    "NUM": "NUM",
    "PUNCT": "PUNCT",
    # Extras in UD we don't have explicit tags for:
    "AUX": "OTHER",
    "INTJ": "OTHER",
    "SYM": "OTHER",
    "X": "OTHER",
}

pairs = set()  # (word, pos)

for path in UD_DIR.glob("*.conllu"):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            cols = line.split("\t")
            if "-" in cols[0] or "." in cols[0]:
                # Skip multiword tokens / empty nodes
                continue
            form = cols[1]
            upos = cols[3]

            if upos == "_" or upos not in upos_to_lex:
                continue

            word = form.lower()
            pos = upos_to_lex[upos]
            pairs.add((word, pos))

# Write lexicon.tsv
with open("lexicon.tsv", "w", encoding="utf-8", newline="") as out_f:
    writer = csv.writer(out_f, delimiter="\t")
    writer.writerow(["word", "pos"])
    for word, pos in sorted(pairs):
        writer.writerow([word, pos])
