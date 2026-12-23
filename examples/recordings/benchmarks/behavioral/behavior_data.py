"""Map public word-level experiments to compact local Layers recordings."""

from collections import Counter, defaultdict
import csv
from datetime import UTC, datetime
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import didactic.api as dx
from lairs.records._generated.acquisition import Participant, Session
from lairs.records._generated.expression import Expression
from lairs.records._generated.media import Media
from lairs.store import Repository
import numpy as np

from examples.recordings.benchmarks.shared.public_recordings import (
    _NATURAL,
    _PROVO_EYE,
    _PROVO_NORMS,
    _number,
    _sentence_indices,
    fetch,
    table,
)
from examples.recordings.benchmarks.shared.layers_artifacts import artifact_fields, verify_artifact
from examples.recordings.benchmarks.shared.layers_recordings import _feature_values, _features, _license

AUTHORITY = "did:web:example.invalid:parser-linking-benchmark"
SOURCE = {
    "spr": (
        (
            "natural-stories-tokens.tsv",
            f"{_NATURAL}/all_stories.tok",
            "0e4e9bd4708aaa01d8bea342696bb83cedff679c09184545483f6f3f4ba8aca3",
        ),
        (
            "natural-stories-rts.tsv",
            f"{_NATURAL}/processed_RTs.tsv",
            "208ee6c451f3827734d5b2de32b91e2cf3bd76aa177c412cb426373fa7d50b22",
        ),
    ),
    "eye": (
        (
            "provo-norms.csv",
            _PROVO_NORMS,
            "965fb72eab55f51e08fc1b5622638b85b1085976ff513e2a7bee4adbbd4e6489",
        ),
        (
            "provo-eye.csv",
            _PROVO_EYE,
            "38aedcb29bc9171009916eb2bcc2375729f104a2a1005c64a563da94b611b9e7",
        ),
    ),
}
STORIES = {
    "spr": {"validation": [9], "assessment": [2, 10]},
    "eye": {
        "validation": [5, 15, 25, 35, 45, 55],
        "assessment": [2, 10, 20, 30, 40, 50],
    },
}
LICENSE = {"spr": "CC-BY-NC-SA-4.0", "eye": "CC-BY-4.0"}
TASK = {"spr": "self-paced-reading", "eye": "reading"}
PREFIX = {"spr": "natural-stories", "eye": "provo"}
EVENT_COLUMNS = ("run_id", "word_id", "word", "sentence_id", "position_in_sentence")


class StimulusWord(dx.Model):
    run: str
    ordinal: int
    form: str
    sentence: str
    within: int

    @property
    def item(self) -> int:
        return int(self.run.rsplit("-", 1)[1])


def read_words(path: Path) -> list[StimulusWord]:
    return [
        StimulusWord(
            run=row["run_id"],
            ordinal=int(row["word_id"]),
            form=row["word"],
            sentence=row["sentence_id"],
            within=int(row["position_in_sentence"]),
        )
        for row in table(path)
    ]


def _natural_words(source: Path):
    by_item = defaultdict(dict)
    for row in table(source):
        by_item[int(row["item"])][int(row["zone"])] = row["word"]
    for item, words in sorted(by_item.items()):
        ordered = sorted(words.items())
        coordinates = _sentence_indices([word for _, word in ordered])
        for (ordinal, form), (sentence, within) in zip(
            ordered, coordinates, strict=True
        ):
            yield StimulusWord(
                run=f"natural-stories-{item}",
                ordinal=ordinal,
                form=form,
                sentence=sentence,
                within=within,
            )


def _provo_words(source: Path):
    norms = defaultdict(dict)
    passages = {}
    for row in table(source, ",", "macroman"):
        item = int(row["Text_ID"])
        passages[item] = row["Text"]
        norms[item][int(row["Word_Number"])] = row["Sentence_Number"]

    for item, passage in sorted(passages.items()):
        forms = passage.split()
        if item == 36:
            # The printed dash has no entry in the interest-area table.
            if forms[23] != "—":
                raise ValueError("Provo text 36 has an unexpected dash coordinate.")
            forms.pop(23)
        missing_area = {3: 45, 13: 19}.get(item, len(forms) + 1)
        previous_sentence = None
        current_sentence = "1"
        sequence = 0
        for ordinal, form in enumerate(forms, 1):
            anchor = ordinal + int(ordinal >= missing_area)
            current_sentence = norms[item].get(anchor, current_sentence)
            sequence = sequence + 1 if current_sentence == previous_sentence else 1
            previous_sentence = current_sentence
            yield StimulusWord(
                run=f"provo-{item}",
                ordinal=anchor,
                form=form,
                sentence=current_sentence,
                within=sequence,
            )


def _normalized_word(text: str) -> str:
    return "".join(char for char in text.casefold() if char.isalnum())


def _response_word_matches(corpus: str, source: str, stimulus: StimulusWord) -> bool:
    if corpus == "spr":
        return source == stimulus.form
    if (stimulus.item, stimulus.ordinal) == (25, 45):
        return source.strip() == "0.9" and stimulus.form.strip() == "90%"
    return _normalized_word(source) == _normalized_word(stimulus.form)


def _reader_bucket(corpus: str, name: str, prior_readers: set[str]) -> int:
    key = f"parser-linking-behavior-v1/{corpus}/{name}".encode()
    bucket = int(sha256(key).hexdigest()[:16], 16) % 10
    return 6 if name in prior_readers and bucket >= 8 else bucket


def _load_responses(corpus: str, source: Path, words: list[StimulusWord]):
    word_index = {(w.item, w.ordinal): i for i, w in enumerate(words)}
    raw_readers = {}
    original_readers = set()
    rows = []
    rejected = Counter()
    is_reading = corpus == "spr"
    separator = "\t" if is_reading else ","
    item_column, word_column, reader_column = (
        ("item", "zone", "WorkerId")
        if is_reading
        else ("Text_ID", "Word_Number", "Participant_ID")
    )
    for row in table(source, separator):
        item, ordinal = _number(row[item_column]), _number(row[word_column])
        if item is None or ordinal is None:
            rejected["missing_word_coordinate"] += 1
            continue
        if item != int(item) or ordinal != int(ordinal):
            raise ValueError("Response table contains a noninteger word coordinate.")
        reader = row[reader_column]
        if item == 1 and len(original_readers) < 2:
            original_readers.add(reader)
        index = word_index.get((int(item), int(ordinal)))
        if index is None:
            raise ValueError(f"Item {item}, word {ordinal} has no stimulus coordinate.")
        if not _response_word_matches(
            corpus, row["word" if is_reading else "Word"], words[index]
        ):
            if is_reading:
                raise ValueError(
                    f"Reading time and text differ at item {item}, word {ordinal}."
                )
            rejected["word_coordinate_mismatch"] += 1
            continue
        if is_reading:
            duration = _number(row["RT"])
            if duration is None or duration <= 0:
                rejected["invalid_duration"] += 1
                continue
            a, b, when = duration / 1000, np.nan, np.nan
        else:
            skip = _number(row["IA_SKIP"])
            if skip not in (0, 1):
                rejected["invalid_fixation_indicator"] += 1
                continue
            first_fixation = _number(row["IA_FIRST_FIXATION_TIME"])
            gaze = _number(row["IA_FIRST_RUN_DWELL_TIME"])
            a = 1 - skip
            b = gaze / 1000 if skip == 0 and gaze is not None and gaze > 0 else np.nan
            when = (
                first_fixation / 1000
                if skip == 0 and first_fixation is not None and first_fixation >= 0
                else np.nan
            )
        reader_index = raw_readers.setdefault(reader, len(raw_readers))
        rows.append((reader_index, index, a, b, when))
    if not rows or rejected["word_coordinate_mismatch"] > 0.01 * len(rows):
        raise ValueError("The source observations do not align to the words.")
    rows.sort(key=lambda row: row[:2])
    observations = np.asarray(rows, dtype=np.float64)
    people = observations[:, 0].astype(np.int32)
    stimuli = observations[:, 1].astype(np.int32)
    if np.any((people[1:] == people[:-1]) & (stimuli[1:] == stimuli[:-1])):
        raise ValueError(
            "More than one presentation of a word was recorded for a reader."
        )
    groups = np.asarray(
        [_reader_bucket(corpus, reader, original_readers) for reader in raw_readers],
        dtype=np.int8,
    )
    arrays = {
        "participants": people,
        "stimuli": stimuli,
        "y_a": observations[:, 2],
        "y_b": observations[:, 3],
        "time_s": observations[:, 4],
        "groups": groups,
    }
    if corpus == "spr":
        for first, last, _, _ in _run_ranges(words, arrays):
            positions = [words[index].ordinal for index in stimuli[first:last]]
            present = next(
                (
                    offset
                    for offset, position in enumerate(positions)
                    if position != offset + 1
                ),
                last - first,
            )
            arrays["time_s"][first : first + present] = np.cumsum(
                arrays["y_a"][first : first + present]
            )
    return arrays, dict(rejected)


def _story_ref(corpus: str, item: int) -> str:
    return _ref(corpus, "expression.expression", f"story-{item}")


def _ref(corpus: str, collection: str, key: str) -> str:
    return f"at://{AUTHORITY}/pub.layers.{collection}/{corpus}-{key}"


def _run_ranges(words: list[StimulusWord], data: dict):
    items = np.asarray([word.item for word in words])[data["stimuli"]]
    readers = data["participants"]
    changes = (
        np.flatnonzero((items[:-1] != items[1:]) | (readers[:-1] != readers[1:])) + 1
    )
    edges = np.r_[0, changes, len(items)]
    for start, stop in zip(edges[:-1], edges[1:], strict=True):
        yield int(start), int(stop), int(readers[start]), int(items[start])


def _record(corpus: str, stage: Path, words: list[StimulusWord], data: dict):
    models = {
        "acquisition.participant": Participant,
        "acquisition.session": Session,
        "expression.expression": Expression,
        "media.media": Media,
    }
    created = datetime.now(UTC).isoformat()
    records = {}

    def put(collection, key, **value):
        payload = {"createdAt": created, **value}
        models[collection].model_validate_json(json.dumps(payload, allow_nan=False))
        ref = _ref(corpus, collection, key)
        records[ref] = {"$type": f"pub.layers.{collection}", **payload}
        return ref

    licensing = _license(LICENSE[corpus])
    references = {}
    for role, source, path in zip(
        ("stimulus", "response", "protocol"),
        (*SOURCE[corpus], None),
        ("events.tsv", "responses.npz", "split.json"),
        strict=True,
    ):
        source_ref = None
        if source is not None:
            _, url, digest = source
            source_ref = put(
                "media.media",
                f"{role}-source",
                kind="document",
                externalUri=url,
                contentDigest={"algorithm": "sha256", "value": digest},
                licensing=licensing,
            )
        references[role] = put(
            "media.media",
            role,
            kind="document",
            title=f"Behavior benchmark {role}",
            **(
                {"parentMediaRef": source_ref, "licensing": licensing}
                if source_ref
                else {}
            ),
            **artifact_fields(stage, stage / path),
        )
    stories = defaultdict(list)
    for word in words:
        stories[word.item].append(word.form)
    for item, tokens in stories.items():
        put(
            "expression.expression",
            f"story-{item}",
            id=f"{PREFIX[corpus]}-{item}",
            kind="transcript",
            text=" ".join(tokens),
            mediaRef=references["stimulus"],
            sourceUrl=SOURCE[corpus][0][1],
            languages=["en"],
            features=_features(
                {"item": item, "stimulus_table_ref": references["stimulus"]}
            ),
        )
    for reader, bucket in enumerate(data["groups"]):
        put(
            "acquisition.participant",
            f"reader-{reader}",
            participantId=f"reader-{reader}",
            species="homo-sapiens",
            consent={
                "status": "not-reported",
                "scope": "not-reported",
                "identifiability": "pseudonymous",
            },
            features=_features({"split_bucket": int(bucket)}),
        )
    for start, stop, reader, item in _run_ranges(words, data):
        run_id = f"reader-{reader}-story-{item}"
        put(
            "acquisition.session",
            run_id,
            sessionId=run_id,
            participantRefs=[
                _ref(corpus, "acquisition.participant", f"reader-{reader}")
            ],
            task=TASK[corpus],
            clock="session-start",
            features=_features(
                {"clock_origin": "first reveal" if corpus == "spr" else "passage onset"}
            ),
            streams=[
                {
                    "uuid": {"value": role},
                    "streamRole": stream,
                    "mediaRef": references[role],
                }
                for role, stream in (
                    ("stimulus", "stimulus"),
                    ("response", "primary" if corpus == "spr" else "gaze"),
                )
            ],
            runs=[
                {
                    "uuid": {"value": run_id},
                    "runIndex": 0,
                    "features": _features(
                        {
                            "story_ref": _story_ref(corpus, item),
                            "response_start_row": start,
                            "response_stop_row": stop,
                        }
                    ),
                }
            ],
        )
    repo = Repository.init(stage / "lairs")
    repo.save_many_raw(records.items())
    commit = repo.commit("Map the public behavioral benchmark to Layers")
    (stage / "behavior.json").write_text(
        json.dumps({"schema": 1, "corpus": corpus, "commit": commit}, indent=2) + "\n",
        encoding="utf-8",
    )
    return commit


def prepare_benchmark(corpus: str, directory: Path, cache: Path) -> str:
    """Map pinned public sources into typed Layers records and SHA-256 artifacts."""
    sources = [fetch(cache, *record) for record in SOURCE[corpus]]
    words = list(
        _natural_words(sources[0]) if corpus == "spr" else _provo_words(sources[0])
    )
    data, rejected = _load_responses(corpus, sources[1], words)
    if directory.exists():
        raise FileExistsError(f"Choose a new output directory: {directory}")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".behavior-import-", dir=directory.parent) as tmp:
        stage = Path(tmp) / "data"
        stage.mkdir()
        with (stage / "events.tsv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, delimiter="\t")
            writer.writerow(EVENT_COLUMNS)
            writer.writerows(
                (w.run, w.ordinal, w.form, w.sentence, w.within) for w in words
            )
        np.savez_compressed(stage / "responses.npz", **data)
        (stage / "split.json").write_text(
            json.dumps(
                {
                    "items": STORIES[corpus],
                    "reader_buckets": {
                        "train": list(range(6)),
                        "validation": [6, 7],
                        "assessment": [8, 9],
                    },
                    "excluded_response_rows": rejected,
                    "units": {
                        "y_a": "second" if corpus == "spr" else "binary",
                        "y_b": "second",
                    },
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        commit = _record(corpus, stage, words, data)
        stage.rename(directory)
    return commit


def read_benchmark(directory: Path):
    """Read the committed stimulus, response array, protocol, and trial ranges."""
    index = json.loads((directory / "behavior.json").read_text(encoding="utf-8"))
    corpus = index["corpus"]
    if index["schema"] != 1 or corpus not in STORIES:
        raise ValueError("Unsupported behavior benchmark.")
    records = Repository.open(directory / "lairs").content_at(index["commit"])
    paths = {
        role: verify_artifact(directory, records[_ref(corpus, "media.media", role)])
        for role in ("stimulus", "response", "protocol")
    }
    words = read_words(paths["stimulus"])
    with np.load(paths["response"], allow_pickle=False) as columns:
        data = {name: columns[name] for name in columns.files}
    for start, stop, reader, item in _run_ranges(words, data):
        identity = f"reader-{reader}-story-{item}"
        acquisition = records[_ref(corpus, "acquisition.session", identity)]
        run = acquisition["runs"][0]
        attrs = _feature_values(run)
        if attrs != {
            "response_start_row": str(start),
            "response_stop_row": str(stop),
            "story_ref": _story_ref(corpus, item),
        }:
            raise ValueError(
                f"Committed trial {identity} disagrees with packed observations."
            )
    protocol = json.loads(paths["protocol"].read_text(encoding="utf-8"))
    return corpus, words, data, protocol, paths["stimulus"], index["commit"]
