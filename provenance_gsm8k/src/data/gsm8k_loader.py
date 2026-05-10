from dataclasses import dataclass
from typing import Any, Optional

from datasets import Dataset, load_dataset

from provenance_gsm8k.src.utils.metrics import infer_answer_verifier, parse_gold_answer


@dataclass
class Gsm8kSample:
    sample_id: int
    question: str
    answer_raw: str
    gold_answer: str
    dataset_name: str
    verifier_name: str


def _normalize_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _join_question_parts(parts: list[str]) -> str:
    return " ".join(part for part in parts if part).strip()


def _split_question_field_spec(question_field: str) -> list[str]:
    spec = str(question_field).strip()
    if not spec:
        return []
    for delimiter in ("+", "|", ","):
        if delimiter in spec:
            return [part.strip() for part in spec.split(delimiter) if part.strip()]
    return [spec]


def _resolve_question_text(row: dict[str, Any], question_field: str) -> str:
    fields = _split_question_field_spec(question_field)
    if len(fields) > 1:
        combined = _join_question_parts([_normalize_text(row.get(field)) for field in fields])
        if combined:
            return combined

    direct = _normalize_text(row.get(question_field))
    if direct:
        # SVAMP stores the problem body separately from the question. When a config
        # points only at "Question", auto-upgrade to the concatenated form if present.
        concat = _normalize_text(row.get("question_concat"))
        if (
            question_field.lower() == "question"
            and concat
            and len(concat) > len(direct)
            and concat.endswith(direct)
        ):
            return concat
        return direct

    concat = _normalize_text(row.get("question_concat"))
    if concat:
        return concat

    body = _normalize_text(row.get("Body"))
    question = _normalize_text(row.get("Question"))
    if body or question:
        return _join_question_parts([body, question])

    return ""


def load_dataset_flexible(dataset_name: str, split: str, dataset_config: Optional[str]) -> Dataset:
    if dataset_config:
        return load_dataset(dataset_name, dataset_config, split=split)
    try:
        return load_dataset(dataset_name, split=split)
    except Exception:
        return load_dataset(dataset_name, "main", split=split)


def load_gsm8k_samples(
    dataset_name: str,
    dataset_config: Optional[str],
    split: str,
    limit: int = 0,
    num_shards: int = 1,
    shard_idx: int = 0,
    question_field: str = "question",
    answer_field: str = "answer",
) -> list[Gsm8kSample]:
    ds = load_dataset_flexible(dataset_name, split, dataset_config)
    if limit and limit > 0:
        ds = ds.select(range(min(limit, len(ds))))

    ds = ds.add_column("_orig_idx", list(range(len(ds))))
    if num_shards > 1:
        ds = ds.shard(num_shards=num_shards, index=shard_idx, contiguous=True)

    samples: list[Gsm8kSample] = []
    for row in ds:
        q = _resolve_question_text(row, question_field)
        raw = row.get(answer_field, "")
        verifier_name = infer_answer_verifier(dataset_name=dataset_name, answer_text=str(raw))
        samples.append(
            Gsm8kSample(
                sample_id=int(row.get("_orig_idx", len(samples))),
                question=str(q),
                answer_raw=str(raw),
                gold_answer=parse_gold_answer(raw, verifier=verifier_name, dataset_name=dataset_name),
                dataset_name=str(dataset_name),
                verifier_name=verifier_name,
            )
        )
    return samples
