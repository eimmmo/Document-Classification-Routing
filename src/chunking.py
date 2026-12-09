"""Split long text into chunks and combine the chunk predictions.

The models were trained on texts of about 30 to 70 words, so a long document is
split into chunks of that size, every chunk is classified, and the results are
combined: the label is decided by majority vote, and the confidence is the mean
probability of that label over all chunks (so chunks that disagree lower it).
"""
from collections import Counter

CHUNK_WORDS = 60
MIN_TAIL_WORDS = 20


def split_into_chunks(text: str, chunk_words: int = CHUNK_WORDS,
                        min_tail: int = MIN_TAIL_WORDS) -> list:
    """Split text into chunks of about `chunk_words` words.

    A short last piece (fewer than `min_tail` words) is merged into the previous
    chunk, so no chunk is too short to classify. Text that is short enough stays
    in a single chunk.
    """
    words = str(text).split()
    if not words:
        return []
    if len(words) <= chunk_words + min_tail:
        return [" ".join(words)]
    chunks = [words[i:i + chunk_words] for i in range(0, len(words), chunk_words)]
    if len(chunks) > 1 and len(chunks[-1]) < min_tail:
        chunks[-2].extend(chunks.pop())
    return [" ".join(c) for c in chunks]


def aggregate(probas, classes) -> dict:
    """Combine chunk probabilities into one decision.

    probas: one row per chunk, one column per class (same order as `classes`).
    Returns label, confidence, agreement, votes and the mean probability per class.
    """
    classes = [str(c) for c in classes]
    rows = [list(map(float, r)) for r in probas]
    if not rows:
        raise ValueError("No chunks to aggregate.")
    n = len(rows)
    mean = [sum(r[j] for r in rows) / n for j in range(len(classes))]
    chunk_labels = [classes[max(range(len(classes)), key=lambda j: r[j])] for r in rows]
    votes = Counter(chunk_labels)
    top = max(votes.values())
    tied = [c for c in classes if votes.get(c, 0) == top]
    label = max(tied, key=lambda c: mean[classes.index(c)])
    return {
        "label": label,
        "confidence": mean[classes.index(label)],
        "agreement": votes[label] / n,
        "votes": {c: votes.get(c, 0) for c in classes},
        "mean_probabilities": dict(zip(classes, mean)),
        "chunk_labels": chunk_labels,
    }