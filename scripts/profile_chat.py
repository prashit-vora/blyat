"""Count usable turns without printing player messages."""
from collections import Counter
from statistics import median


def profile(rows):
    labels, languages, lengths = Counter(), Counter(), []
    for row in rows:
        kept = 0
        for turn in row["turns"]:
            labels[turn["label"]] += 1
            languages[turn["lang"]] += 1
            if turn["lang"] in ("en", "neutral") and turn["label"] in ("none", "banter"):
                kept += bool(turn["text"].strip())
        lengths.append(kept)
    return dict(matches=len(lengths), labels=dict(labels), languages=dict(languages),
                retained=sum(lengths), median_retained=median(lengths) if lengths else 0)


if __name__ == "__main__":
    from datasets import load_dataset
    train = load_dataset("facedev0/cs2-chat-toxicity-5m", split="train", streaming=True)
    print(profile(train.take(1000)))
