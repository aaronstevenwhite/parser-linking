"""Store recordings on their acquisition clocks in a local Layers repository."""

from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterable


@dataclass(frozen=True)
class Word:
    word_id: str
    word: str
    onset_s: float
    duration_s: float
    sentence_id: str
    position_in_sentence: int
    features: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Observation:
    observation_id: str
    time_s: float | None
    value: float
    word_id: str | None
    channel: str
    status: str = "observed"


@dataclass(frozen=True)
class Recording:
    run_id: str
    modality: str
    clock: str
    source_url: str
    response_url: str
    license: str
    words: list[Word]
    observations: list[Observation]
    unit: str
    sample_hz: float | None = None
    source_response_license: str | None = None


_LOCAL_AUTHORITY = "did:web:example.invalid:parser-linking"
_ANNOTATION_LIMIT = 256
_TASK = {
    "spr": "self-paced-reading",
    "eye": "reading",
    "eeg": "naturalistic-listening",
    "meg": "naturalistic-listening",
    "fmri": "naturalistic-listening",
}
_SIGNAL_TYPE = {"eeg": "EEG", "meg": "MEGGRADAXIAL", "fmri": "MISC", "eye": "EYEGAZE"}
_SIGNAL_MODALITY = {"eye": "eye-tracking", "eeg": "eeg", "meg": "meg", "fmri": "fmri"}


def _validate(run: Recording) -> None:
    if re.fullmatch(r"[a-zA-Z0-9._-]{1,90}", run.run_id) is None:
        raise ValueError("The run ID must be a restricted identifier.")
    if run.modality not in _TASK or not run.words or not run.observations:
        raise ValueError(f"{run.run_id} requires a modality, stimulus, and response.")
    if run.sample_hz is not None and not (
        math.isfinite(run.sample_hz) and run.sample_hz > 0
    ):
        raise ValueError(f"{run.run_id} has an invalid sampling rate.")
    words = {}
    previous = 0.0
    for row in run.words:
        if (
            row.word_id in words
            or not row.word
            or not math.isfinite(row.onset_s)
            or not math.isfinite(row.duration_s)
            or row.onset_s < previous
            or row.duration_s < 0
            or row.position_in_sentence < 1
        ):
            raise ValueError(
                f"{run.run_id} has an invalid stimulus row at {row.word_id}."
            )
        words[row.word_id] = row
        previous = row.onset_s
    observed = set()
    for row in run.observations:
        if (
            row.observation_id in observed
            or (row.word_id is not None and row.word_id not in words)
            or (
                row.time_s is not None
                and (not math.isfinite(row.time_s) or row.time_s < 0)
            )
            or (
                row.time_s is None
                and (row.word_id is None or run.sample_hz is not None)
            )
            or not math.isfinite(row.value)
        ):
            raise ValueError(
                f"{run.run_id} has an invalid response row at {row.observation_id}."
            )
        observed.add(row.observation_id)


def _features(values: dict) -> dict:
    return {
        "entries": [{"key": key, "value": str(value)} for key, value in values.items()]
    }


def _feature_values(model: dict) -> dict[str, str]:
    return {
        entry["key"]: entry["value"]
        for entry in model.get("features", {}).get("entries", [])
    }


def _span(start: float, end: float, session: str, media: str) -> dict:
    return {
        "start": round(start * 1_000),
        "ending": round(end * 1_000),
        "startNanos": round(start * 1_000_000_000),
        "endingNanos": round(end * 1_000_000_000),
        "scope": {"sessionRef": session, "mediaRef": media},
    }


def _license(spdx: str) -> dict:
    return {"licenses": [{"spdx": spdx, "appliesTo": "whole"}]}


def _make_records(run: Recording, created: str) -> tuple[dict, dict]:
    records = {}

    def uri(collection: str, name: str) -> str:
        return f"at://{_LOCAL_AUTHORITY}/pub.layers.{collection}/{run.run_id}-{name}"

    def put(collection: str, name: str, **data) -> str:
        ref = uri(collection, name)
        records[ref] = {
            "$type": f"pub.layers.{collection}",
            "createdAt": created,
            **data,
        }
        return ref

    session = uri("acquisition.session", "session")
    stimulus = put(
        "media.media",
        "stimulus",
        kind="document",
        externalUri=run.source_url,
        sessionRef=session,
        stream={"recordRef": session, "objectId": {"value": "stimulus"}},
        licensing=_license(run.license),
    )
    participant = put(
        "acquisition.participant",
        "reader",
        participantId=run.run_id,
        species="homo-sapiens",
        consent={
            "status": "not-reported",
            "scope": "not-reported",
            "identifiability": "pseudonymous",
        },
    )
    source_response = put(
        "media.media",
        "response-source",
        kind="document",
        title="Released recording file",
        externalUri=run.response_url,
        licensing=_license(run.source_response_license or run.license),
    )
    response_fields = {}
    if run.sample_hz is not None:
        channels = sorted({row.channel for row in run.observations})
        response_fields["signal"] = {
            "modality": _SIGNAL_MODALITY[run.modality],
            "format": "tsv",
            "samplingFrequencyMilliHz": round(1000 * run.sample_hz),
            "channelCount": len(channels),
            "recordingType": "continuous",
            "channels": [
                {
                    "uuid": {"value": f"channel-{i}"},
                    "name": name,
                    "type": _SIGNAL_TYPE[run.modality],
                    "unit": run.unit,
                }
                for i, name in enumerate(channels)
            ],
        }
    response = put(
        "media.media",
        "response",
        kind="signal",
        parentMediaRef=source_response,
        sessionRef=session,
        stream={"recordRef": session, "objectId": {"value": "response"}},
        licensing=_license(run.source_response_license or run.license),
        **response_fields,
    )
    role = {"spr": "primary", "eye": "gaze"}.get(run.modality, "neural")
    response_stream = {
        "uuid": {"value": "response"},
        "streamRole": role,
        "mediaRef": response,
    }
    if run.sample_hz is not None:
        first_sample = min(
            row.time_s for row in run.observations if row.time_s is not None
        )
        response_stream["offsetNanos"] = round(first_sample * 1e9)
    put(
        "acquisition.session",
        "session",
        sessionId=run.run_id,
        participantRefs=[participant],
        task=_TASK[run.modality],
        clock="session-start",
        features=_features({"clock_origin": run.clock}),
        streams=[
            {
                "uuid": {"value": "stimulus"},
                "streamRole": "stimulus",
                "mediaRef": stimulus,
            },
            response_stream,
        ],
    )
    expression = put(
        "expression.expression",
        "text",
        id=run.run_id,
        kind="transcript",
        text=" ".join(row.word for row in run.words),
        mediaRef=stimulus,
        sourceUrl=run.source_url,
        languages=["en"],
    )

    def layer(name: str, kind: str, annotations: list[dict], **fields) -> list[str]:
        return [
            put(
                "annotation.annotationLayer",
                f"{name}-{start // _ANNOTATION_LIMIT}",
                expression=expression,
                sessionRef=session,
                kind=kind,
                subkind=name,
                sourceMethod="converted",
                annotations=annotations[start : start + _ANNOTATION_LIMIT],
                **fields,
            )
            for start in range(0, len(annotations), _ANNOTATION_LIMIT)
        ]

    tokenizations = []
    word_metadata = []
    byte = 0
    token_indices = {}
    segmentations = []
    word_layers = []
    for i, row in enumerate(run.words):
        offset = byte + len(row.word.encode("utf-8"))
        part = i // _ANNOTATION_LIMIT
        token_index = i % _ANNOTATION_LIMIT
        tokenization = f"words-{part}"
        token_indices[row.word_id] = part, token_index
        tokenizations.append(
            {
                "tokenIndex": token_index,
                "text": row.word,
                "textSpan": {"byteStart": byte, "byteEnd": offset},
                "temporalSpan": _span(
                    row.onset_s, row.onset_s + row.duration_s, session, stimulus
                ),
            }
        )
        word_metadata.append(
            {
                "uuid": {"value": f"word-{i}"},
                "tokenIndex": token_index,
                "label": "stimulus-word",
                "features": _features(
                    {
                        **row.features,
                        "word_id": row.word_id,
                        "sentence_id": row.sentence_id,
                        "position_in_sentence": row.position_in_sentence,
                    }
                ),
            }
        )
        if len(tokenizations) == _ANNOTATION_LIMIT or i == len(run.words) - 1:
            segmentations.append(
                put(
                    "segmentation.segmentation",
                    f"words-{part}",
                    expression=expression,
                    tokenizations=[
                        {
                            "uuid": {"value": tokenization},
                            "kind": "custom",
                            "tokens": tokenizations,
                        }
                    ],
                )
            )
            word_layers.append(
                layer(
                    f"word-identity-{part}",
                    "token-tag",
                    word_metadata,
                    tokenizationId={"value": tokenization},
                    mediaRefs=[stimulus],
                )[0]
            )
            tokenizations = []
            word_metadata = []
        byte = offset + 1

    response_annotations = []
    for i, row in enumerate(run.observations):
        annotation = {
            "uuid": {"value": f"response-{i}"},
            "label": row.channel,
            "value": str(row.value),
            "features": _features(
                {
                    "observation_id": row.observation_id,
                    "status": row.status,
                    "unit": {"fixated": "binary", "gaze_duration": "second"}.get(
                        row.channel, run.unit
                    ),
                    **({"word_id": row.word_id} if row.word_id else {}),
                }
            ),
        }
        if row.time_s is not None:
            annotation["anchor"] = {
                "temporalSpan": _span(row.time_s, row.time_s, session, response)
            }
        else:
            part, index = token_indices[row.word_id]
            annotation["anchor"] = {
                "tokenRef": {
                    "tokenizationId": {"value": f"words-{part}"},
                    "tokenIndex": index,
                }
            }
        response_annotations.append(annotation)
    observations = layer(
        "observations", "span", response_annotations, mediaRefs=[response]
    )
    metadata = {
        key: value
        for key, value in asdict(run).items()
        if key not in {"words", "observations"}
    }
    return records, {
        **metadata,
        "session": session,
        "participant": participant,
        "stimulus": stimulus,
        "source_response": source_response,
        "response": response,
        "segmentations": segmentations,
        "word_layers": word_layers,
        "observation_layers": observations,
    }


def _write_tsvs(directory: Path, recordings: Iterable[Recording]) -> None:
    word_fields = [
        "run_id",
        "word_id",
        "onset_s",
        "duration_s",
        "word",
        "sentence_id",
        "position_in_sentence",
        "features",
    ]
    obs_fields = [
        "run_id",
        "observation_id",
        "time_s",
        "value",
        "word_id",
        "channel",
        "status",
    ]
    with (
        (directory / "events.tsv").open("w", encoding="utf-8", newline="") as events,
        (directory / "observations.tsv").open(
            "w", encoding="utf-8", newline=""
        ) as observations,
    ):
        word_writer = csv.DictWriter(events, delimiter="\t", fieldnames=word_fields)
        obs_writer = csv.DictWriter(observations, delimiter="\t", fieldnames=obs_fields)
        word_writer.writeheader()
        obs_writer.writeheader()
        for run in recordings:
            for word in run.words:
                row = asdict(word)
                row["features"] = json.dumps(
                    word.features, ensure_ascii=False, sort_keys=True
                )
                word_writer.writerow({"run_id": run.run_id, **row})
            for obs in run.observations:
                obs_writer.writerow({"run_id": run.run_id, **asdict(obs)})


def write_layers(directory: Path, recordings: Iterable[Recording]) -> str:
    """Validate the generated Layers models, then commit a local snapshot."""
    from lairs.records._generated.acquisition import Participant, Session
    from lairs.records._generated.annotation import AnnotationLayer
    from lairs.records._generated.expression import Expression
    from lairs.records._generated.media import Media
    from lairs.records._generated.segmentation import Segmentation
    from lairs.store import Repository

    directory = directory.resolve()
    if directory.exists():
        raise FileExistsError(f"Choose a new output directory: {directory}")
    directory.parent.mkdir(parents=True, exist_ok=True)
    models = {
        "pub.layers.acquisition.participant": Participant,
        "pub.layers.acquisition.session": Session,
        "pub.layers.annotation.annotationLayer": AnnotationLayer,
        "pub.layers.expression.expression": Expression,
        "pub.layers.media.media": Media,
        "pub.layers.segmentation.segmentation": Segmentation,
    }
    recordings = list(recordings)
    if not recordings or len({run.run_id for run in recordings}) != len(recordings):
        raise ValueError("Provide a nonempty set of recordings with unique run IDs.")
    with TemporaryDirectory(prefix=".layer-import-", dir=directory.parent) as scratch:
        stage = Path(scratch) / "dataset"
        repo = Repository.init(stage / "lairs")
        created = datetime.now(UTC).isoformat()
        index = []
        for run in recordings:
            _validate(run)
            records, meta = _make_records(run, created)
            for value in records.values():
                model = models[value["$type"]]
                model.model_validate_json(
                    json.dumps(
                        {key: item for key, item in value.items() if key != "$type"}
                    )
                )
            repo.save_many_raw(records.items())
            index.append(meta)
        commit = repo.commit("Import aligned recordings")
        (stage / "recording.json").write_text(
            json.dumps(
                {"schema": 1, "lairs_commit": commit, "runs": index},
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        _write_tsvs(stage, read_layers(stage))
        stage.rename(directory)
    return commit


def read_layers(directory: Path) -> list[Recording]:
    """Read the stimulus and response values committed to the Lairs repository."""
    from lairs.store import Repository

    index = json.loads((directory / "recording.json").read_text(encoding="utf-8"))
    if index["schema"] != 1:
        raise ValueError("Unsupported recording index version.")
    repo = Repository.open(directory / "lairs")
    content = repo.content_at(index["lairs_commit"])

    def get(ref: str) -> dict:
        record = content.get(ref)
        if not isinstance(record, dict):
            raise ValueError(f"The Lairs snapshot is missing {ref}.")
        return record

    runs = []
    for entry in index["runs"]:
        run = {**entry}
        segmentations = run.pop("segmentations")
        word_layers = run.pop("word_layers")
        response_layers = run.pop("observation_layers")
        for key in (
            "session",
            "participant",
            "stimulus",
            "response",
            "source_response",
        ):
            if key in run:
                get(run.pop(key))
        words = []
        for segmentation, word_layer in zip(segmentations, word_layers, strict=True):
            tokens = get(segmentation)["tokenizations"][0]["tokens"]
            annotations = get(word_layer)["annotations"]
            for token, annotation in zip(tokens, annotations, strict=True):
                if token["tokenIndex"] != annotation["tokenIndex"]:
                    raise ValueError(
                        "The Layers token and word identity have different indexes."
                    )
                span = token["temporalSpan"]
                features = _feature_values(annotation)
                words.append(
                    Word(
                        features.pop("word_id"),
                        token["text"],
                        span["startNanos"] / 1e9,
                        (span["endingNanos"] - span["startNanos"]) / 1e9,
                        features.pop("sentence_id"),
                        int(features.pop("position_in_sentence")),
                        features,
                    )
                )
        responses = []
        for ref in response_layers:
            for annotation in get(ref)["annotations"]:
                features = _feature_values(annotation)
                span = annotation["anchor"].get("temporalSpan")
                responses.append(
                    Observation(
                        features["observation_id"],
                        None if span is None else span["startNanos"] / 1e9,
                        float(annotation["value"]),
                        features.get("word_id"),
                        annotation["label"],
                        features["status"],
                    )
                )
        recording = Recording(**run, words=words, observations=responses)
        _validate(recording)
        runs.append(recording)
    return runs
