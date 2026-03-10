"""WER scoring module using jiwer 3.x process_words() API."""

import jiwer

_WORD_TO_DIGIT = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
}


class DigitNorm(jiwer.AbstractTransform):
    """Convert spelled-out numbers one–ten to their digit equivalents."""

    def process_string(self, s: str) -> str:
        return " ".join(_WORD_TO_DIGIT.get(w, w) for w in s.split())


_transforms = jiwer.Compose([
    jiwer.ToLowerCase(),
    jiwer.RemovePunctuation(),
    jiwer.Strip(),
    DigitNorm(),
    jiwer.ReduceToListOfListOfWords(),
])


def score_sample(reference: str, hypothesis: str, sample_name: str = "") -> dict:
    """Score a single reference/hypothesis pair.

    Returns a dict with:
        sample            - sample_name argument
        wer               - Word Error Rate (float 0.0-1.0+)
        ref_word_count    - number of words in reference
        insertions        - insertion count
        deletions         - deletion count
        substitutions     - substitution count
        missed_positions  - 1-indexed list of ref word positions deleted or substituted
    """
    out = jiwer.process_words(
        reference,
        hypothesis,
        reference_transform=_transforms,
        hypothesis_transform=_transforms,
    )

    ref_words = _transforms([reference])[0]

    missed_positions = []
    for chunk in out.alignments[0]:
        if chunk.type in ("delete", "substitute"):
            for i in range(chunk.ref_start_idx, chunk.ref_end_idx):
                missed_positions.append(i + 1)  # 1-indexed

    hyp_words = _transforms([hypothesis])[0]

    # Build alignment diff: shows ref word → hyp word for each alignment chunk
    alignment_diff = []
    for chunk in out.alignments[0]:
        if chunk.type == "equal":
            continue
        elif chunk.type == "substitute":
            for ri, hi in zip(
                range(chunk.ref_start_idx, chunk.ref_end_idx),
                range(chunk.hyp_start_idx, chunk.hyp_end_idx),
            ):
                alignment_diff.append(f'"{ref_words[ri]}"→"{hyp_words[hi]}"')
        elif chunk.type == "delete":
            for ri in range(chunk.ref_start_idx, chunk.ref_end_idx):
                alignment_diff.append(f'∅ "{ref_words[ri]}"')
        elif chunk.type == "insert":
            for hi in range(chunk.hyp_start_idx, chunk.hyp_end_idx):
                alignment_diff.append(f'+ "{hyp_words[hi]}"')

    return {
        "sample": sample_name,
        "wer": out.wer,
        "ref_word_count": len(ref_words),
        "insertions": out.insertions,
        "deletions": out.deletions,
        "substitutions": out.substitutions,
        "missed_positions": missed_positions,
        "alignment_diff": alignment_diff,
        "ref_text": " ".join(ref_words),
        "hyp_text": " ".join(hyp_words),
    }


def print_table(results: list) -> None:
    """Print a formatted WER results table to stdout."""
    header = f"{'Sample':<15} {'WER':>8} {'Words':>7}  Errors"
    print(header)
    print("-" * 60)
    for r in results:
        diff = ", ".join(r.get("alignment_diff", [])) or "none"
        print(f"{r['sample']:<15} {r['wer']:>7.1%} {r['ref_word_count']:>7}  {diff}")