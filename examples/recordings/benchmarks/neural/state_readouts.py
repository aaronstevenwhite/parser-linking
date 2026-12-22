"""Causal memory-load, revision and retrieval measures for recording events."""

from __future__ import annotations

import math


NATIVE_HELD = ("parser_held_pending_age", "parser_held_mover_age")
NATIVE_OFFSET = (
    "parser_entropy_reduction",
    "parser_attachment_revision",
    "parser_head_retrieval_distance",
    "parser_argument_retrieval_distance",
)
NATIVE_CONTROLS = ("parser_restart", "parser_revision_available")

# Recorded parser inputs use word indices for their clock. Retrieval distances
# are consequently in words, including for the backend fields named 'seconds'.
NATIVE_MEASURES = {
    NATIVE_HELD[0]: ("post_queue_word_age", "previous_word", "word-sum"),
    NATIVE_HELD[1]: ("post_mover_word_age", "previous_word", "word-sum"),
    NATIVE_OFFSET[0]: ("entropy_reduction", "current_word", "nats"),
    NATIVE_OFFSET[1]: ("previous_scan_attachment_jsd", "current_word", "nats"),
    NATIVE_OFFSET[2]: ("overt_head_retrieval_age_seconds", "current_word", "word-sum"),
    NATIVE_OFFSET[3]: ("overt_argument_retrieval_age_seconds", "current_word", "word-sum"),
    NATIVE_CONTROLS[0]: ("parser_restart", "current_word", "indicator"),
    NATIVE_CONTROLS[1]: ("previous_scan_attachment_jsd present", "current_word", "indicator"),
}


def native_readouts(rows):
    """Read one sentence's observed-prefix rows, including observed restarts.

    The lagged ages describe the preceding successful post-scan frontier. A
    restart revealed by the current scan only affects subsequent held values.
    Failed scans have no resulting frontier and reset the held ages to zero.
    """
    held = dict.fromkeys(NATIVE_HELD, 0.0)
    for row in rows:
        live = not row["parse_failure"]
        revision = row["previous_scan_attachment_jsd"]
        values = {
            **held,
            "parser_restart": float(row["parser_restart"]),
            "parser_revision_available": float(revision is not None),
        }
        for name in NATIVE_OFFSET:
            value = row[NATIVE_MEASURES[name][0]]
            if live and (name != "parser_attachment_revision" or revision is not None):
                if value is None:
                    raise ValueError(f"Missing {name} for a successful FeatureMG scan.")
                values[name] = float(value)
            else:
                values[name] = 0.0
        held = {
            name: float(row[NATIVE_MEASURES[name][0]]) if live else 0.0
            for name in NATIVE_HELD
        }
        if not all(math.isfinite(v) for v in (*values.values(), *held.values())):
            raise ValueError("Nonfinite native FeatureMG readout.")
        yield values


HISTORY_HELD = ("parser_recent_operations",)
HISTORY_OFFSET = ("parser_depth_retreat", "parser_update_innovation")
HISTORY_INPUTS = (
    "parser_failed", "parser_merge_count", "parser_move_count",
    "parser_parse_depth", "parser_update_nll",
)
HISTORY_HALF_LIFE_WORDS = 2.0


def history_readouts(words, rows, columns):
    """Return held and offset matrices in HISTORY_HELD and HISTORY_OFFSET order.

    The held quantity sums past expected Merge and Move counts with exponential
    decay and a two-word half-life. At offset, depth retreat is the positive
    drop in expected scan depth from the preceding scan. Update innovation is
    the signed current update NLL minus its exponentially weighted past mean,
    initialized at the first successful scan. The two differences are zero at
    an initial scan. Sentence boundaries, gaps in the word sequence, and failed
    scans end accumulation. Each call describes one recording in word order.
    """
    import numpy as np

    rows = np.asarray(rows, dtype=np.float64)
    if rows.shape != (len(words), len(columns)) or len(set(columns)) != len(columns):
        raise ValueError("Readout rows and distinct column names must match the word table.")
    selected = rows[:, [columns.index(name) for name in HISTORY_INPUTS]]
    if not np.isfinite(selected).all():
        raise ValueError("Nonfinite input to parser history.")
    held = np.zeros((len(words), len(HISTORY_HELD)))
    after = np.zeros((len(words), len(HISTORY_OFFSET)))
    decay = 0.5 ** (1 / HISTORY_HALF_LIFE_WORDS)
    work = 0.0
    last_depth = None
    mean_update = 0.0
    last_word = None
    for index, (word, row) in enumerate(zip(words, selected, strict=True)):
        if last_word is not None and (
            word.sentence_id != last_word.sentence_id
            or word.position_in_sentence != last_word.position_in_sentence + 1
        ):
            work = 0.0
            last_depth = None
        last_word = word
        failed, merge, move, depth, update = row
        held[index, 0] = work
        if failed:
            work = 0.0
            last_depth = None
            continue
        if last_depth is None:
            mean_update = update
        else:
            after[index] = max(0.0, last_depth - depth), update - mean_update
            mean_update = decay * mean_update + (1 - decay) * update
        last_depth = depth
        work = decay * work + merge + move
    if not (np.isfinite(held).all() and np.isfinite(after).all()):
        raise ValueError("Nonfinite derived parser history.")
    return held, after
