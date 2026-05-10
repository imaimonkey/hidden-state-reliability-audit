from __future__ import annotations

import argparse
import copy
import os
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from provenance_gsm8k.src.collect.reuse import write_collect_cache_record
from provenance_gsm8k.src.data.gsm8k_loader import load_gsm8k_samples
from provenance_gsm8k.src.model.runner import ModelRunner
from provenance_gsm8k.src.utils.io import load_yaml, save_json, save_jsonl, save_pickle
from provenance_gsm8k.src.utils.metrics import (
    classify_error_type,
    entropy_from_logits,
    margin_from_logits,
    numeric_equal,
    parse_final_answer,
)
from provenance_gsm8k.src.utils.seed import set_seed


def _anchor_prefix(response: str, anchor_phrase: str) -> str:
    if anchor_phrase in response:
        at = response.rfind(anchor_phrase)
        return response[: at + len(anchor_phrase)]
    trimmed = response.strip()
    if trimmed.endswith(anchor_phrase):
        return trimmed
    return f"{trimmed}\n{anchor_phrase}"


def _find_mid_anchor_position(tokenizer, prompt: str, response: str) -> tuple[int, int, list[int]]:
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    resp_ids = tokenizer.encode(response, add_special_tokens=False)
    if not resp_ids:
        return max(0, len(prompt_ids) - 1), 0, resp_ids

    tokens = tokenizer.convert_ids_to_tokens(resp_ids)
    rel = None
    for i, tok in enumerate(tokens):
        if any(ch.isdigit() for ch in tok) or any(sym in tok for sym in ["+", "-", "*", "/", "="]):
            rel = i
            break
    if rel is None:
        rel = max(0, len(resp_ids) // 2)

    # Position t indexes the token whose state predicts token t+1.
    abs_pos = min(len(prompt_ids) + rel, len(prompt_ids) + len(resp_ids) - 1)
    return abs_pos, rel, resp_ids


def _extract_hidden_and_scalars(
    pack,
    token_pos: int,
    layer_indices: list[int],
    answer_score: dict[str, Any] | None,
    hidden_dtype: str,
    topk: int,
) -> dict[str, Any]:
    seq_len = pack.logits.shape[1]
    token_pos = int(max(0, min(seq_len - 1, token_pos)))

    logits = pack.logits[0, token_pos].detach().float().cpu().numpy()
    s1 = margin_from_logits(logits)
    s2 = entropy_from_logits(logits)
    s3 = None if answer_score is None else answer_score.get("answer_prob_mean")
    s3_logprob_mean = None if answer_score is None else answer_score.get("answer_logprob_mean")
    s3_logprob_sum = None if answer_score is None else answer_score.get("answer_logprob_sum")
    s3_token_count = None if answer_score is None else answer_score.get("token_count")

    hidden = {}
    np_dtype = np.float16 if hidden_dtype == "float16" else np.float32
    for layer in layer_indices:
        hs = pack.hidden_states[layer + 1][0, token_pos].detach().cpu().to(torch.float32).numpy().astype(np_dtype)
        hidden[f"layer_{layer}"] = hs

    out = {
        "position": token_pos,
        "s1_margin": float(s1),
        "s2_entropy": float(s2),
        "s3_answer_prob": (None if s3 is None else float(s3)),
        "s3_answer_logprob_mean": (None if s3_logprob_mean is None else float(s3_logprob_mean)),
        "s3_answer_logprob_sum": (None if s3_logprob_sum is None else float(s3_logprob_sum)),
        "s3_answer_token_count": (None if s3_token_count is None else int(s3_token_count)),
        "hidden": hidden,
    }

    if topk and topk > 0:
        k = min(int(topk), logits.shape[0])
        idx = np.argpartition(logits, -k)[-k:]
        idx = idx[np.argsort(logits[idx])[::-1]]
        out["logits_topk"] = {
            "token_ids": idx.astype(int).tolist(),
            "logits": logits[idx].astype(float).tolist(),
        }

    return out


def collect_hidden(cfg: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    set_seed(int(cfg.get("seed", 42)))

    samples = load_gsm8k_samples(
        dataset_name=cfg["dataset"]["name"],
        dataset_config=cfg["dataset"].get("config"),
        split=cfg["dataset"]["split"],
        limit=int(cfg["dataset"].get("limit", 0)),
        num_shards=int(cfg["dataset"].get("num_shards", 1)),
        shard_idx=int(cfg["dataset"].get("shard_idx", 0)),
        question_field=str(cfg["dataset"].get("question_field", "question")),
        answer_field=str(cfg["dataset"].get("answer_field", "answer")),
    )
    if not samples:
        raise RuntimeError("No samples loaded from GSM8K")

    runner = ModelRunner(cfg)
    collect_cfg = cfg["collect"]
    anchor_phrase = cfg["prompt"].get("anchor_phrase", "Therefore, the answer is ")
    layer_indices = runner.auto_layers(
        auto_layers_count=int(collect_cfg.get("auto_layers_count", 3)),
        layer_indices=list(collect_cfg.get("layer_indices", [])),
    )

    print(f"[collect] samples={len(samples)} layers={layer_indices} device={runner.device} dtype={runner.dtype}")

    max_new_tokens = int(collect_cfg.get("max_new_tokens", 256))
    active_layers = copy.deepcopy(layer_indices)
    records: list[dict[str, Any]] = []
    light_rows: list[dict[str, Any]] = []

    for i, sample in enumerate(tqdm(samples, desc="collect_hidden"), start=1):
        prompt = runner.build_prompt(
            sample.question,
            verifier=sample.verifier_name,
            dataset_name=sample.dataset_name,
        )

        tried_fallback = False
        while True:
            try:
                text, _ = runner.generate(
                    prompt=prompt,
                    max_new_tokens=max_new_tokens,
                    do_sample=bool(collect_cfg.get("do_sample", False)),
                    temperature=float(collect_cfg.get("temperature", 0.0)),
                    top_p=float(collect_cfg.get("top_p", 1.0)),
                    top_k=int(collect_cfg.get("top_k", 50)),
                )

                pred = parse_final_answer(text, verifier=sample.verifier_name, dataset_name=sample.dataset_name)
                correct = numeric_equal(
                    pred,
                    sample.gold_answer,
                    verifier=sample.verifier_name,
                    dataset_name=sample.dataset_name,
                )
                err_type = "OK" if correct else classify_error_type(
                    pred,
                    sample.gold_answer,
                    text,
                    verifier=sample.verifier_name,
                    dataset_name=sample.dataset_name,
                )

                # Final anchor forward pass.
                final_prefix = _anchor_prefix(text, anchor_phrase)
                final_answer_score = runner.score_continuation(prompt + final_prefix, sample.gold_answer)
                final_pack = runner.forward_text(prompt + final_prefix)
                final_pos = final_pack.logits.shape[1] - 1
                final_data = _extract_hidden_and_scalars(
                    pack=final_pack,
                    token_pos=final_pos,
                    layer_indices=active_layers,
                    answer_score=final_answer_score,
                    hidden_dtype=collect_cfg.get("hidden_dtype", "float16"),
                    topk=int(collect_cfg.get("save_topk_logits", 0)),
                )

                anchors = {"final": final_data}

                # Mid anchor forward pass on full generated response.
                if bool(collect_cfg.get("include_mid_anchor", True)):
                    full_pack = runner.forward_text(prompt + text)
                    mid_pos, mid_rel, _ = _find_mid_anchor_position(runner.tokenizer, prompt, text)
                    mid_data = _extract_hidden_and_scalars(
                        pack=full_pack,
                        token_pos=mid_pos,
                        layer_indices=active_layers,
                        answer_score=None,
                        hidden_dtype=collect_cfg.get("hidden_dtype", "float16"),
                        topk=0,
                    )
                    mid_data["rel_position_in_response"] = int(mid_rel)
                    anchors["mid"] = mid_data

                row = {
                    "sample_id": int(sample.sample_id),
                    "question": sample.question,
                    "dataset_name": sample.dataset_name,
                    "verifier_name": sample.verifier_name,
                    "gold_answer": sample.gold_answer,
                    "final_answer": pred,
                    "correct": bool(correct),
                    "error_type": err_type,
                    "generated_text": text,
                    "anchor_phrase": anchor_phrase,
                    "anchors": anchors,
                    "scalars": {
                        "s1_margin_final": float(final_data["s1_margin"]),
                        "s2_entropy_final": float(final_data["s2_entropy"]),
                        "s3_answer_prob_final": (
                            None if final_data["s3_answer_prob"] is None else float(final_data["s3_answer_prob"])
                        ),
                        "s3_answer_logprob_mean_final": (
                            None
                            if final_data["s3_answer_logprob_mean"] is None
                            else float(final_data["s3_answer_logprob_mean"])
                        ),
                        "s3_answer_logprob_sum_final": (
                            None
                            if final_data["s3_answer_logprob_sum"] is None
                            else float(final_data["s3_answer_logprob_sum"])
                        ),
                    },
                }

                if "mid" in anchors:
                    row["scalars"]["s1_margin_mid"] = float(anchors["mid"]["s1_margin"])
                    row["scalars"]["s2_entropy_mid"] = float(anchors["mid"]["s2_entropy"])
                    row["scalars"]["s3_answer_prob_mid"] = (
                        None if anchors["mid"]["s3_answer_prob"] is None else float(anchors["mid"]["s3_answer_prob"])
                    )
                    row["scalars"]["s3_answer_logprob_mean_mid"] = (
                        None
                        if anchors["mid"]["s3_answer_logprob_mean"] is None
                        else float(anchors["mid"]["s3_answer_logprob_mean"])
                    )
                    row["scalars"]["s3_answer_logprob_sum_mid"] = (
                        None
                        if anchors["mid"]["s3_answer_logprob_sum"] is None
                        else float(anchors["mid"]["s3_answer_logprob_sum"])
                    )

                records.append(row)
                light_rows.append(
                    {
                        "sample_id": row["sample_id"],
                        "correct": row["correct"],
                        "error_type": row["error_type"],
                        **{k: v for k, v in row["scalars"].items()},
                    }
                )
                break
            except RuntimeError as exc:
                msg = str(exc).lower()
                if "out of memory" in msg and bool(collect_cfg.get("fallback_on_oom", True)) and not tried_fallback:
                    tried_fallback = True
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    if len(active_layers) > 1:
                        active_layers = [active_layers[len(active_layers) // 2]]
                    max_new_tokens = max(96, max_new_tokens // 2)
                    print(
                        f"[collect][OOM] sample_id={sample.sample_id} -> retry with layers={active_layers}, "
                        f"max_new_tokens={max_new_tokens}"
                    )
                    continue
                traceback.print_exc()
                print(f"[collect][skip] sample_id={sample.sample_id} error={exc}")
                break

        if collect_cfg.get("log_every", 0) and (i % int(collect_cfg["log_every"]) == 0):
            acc = float(np.mean([1.0 if r["correct"] else 0.0 for r in records])) if records else 0.0
            print(f"[collect] {i}/{len(samples)} running_acc={acc:.4f}")

    acc = float(np.mean([1.0 if r["correct"] else 0.0 for r in records])) if records else 0.0
    payload = {
        "meta": {
            "n_records": len(records),
            "accuracy": acc,
            "layer_indices": active_layers,
            "anchor_phrase": anchor_phrase,
            "answer_confidence_kind": "canonical_answer_continuation_mean_prob",
            "model_path": cfg["model"]["model_path"],
            "dataset": cfg["dataset"],
            "collect": cfg["collect"],
        },
        "records": records,
    }

    raw_pkl = run_dir / "raw.pkl"
    raw_jsonl = run_dir / "raw_light.jsonl"
    summary_json = run_dir / "collect_summary.json"
    save_pickle(raw_pkl, payload)
    save_jsonl(raw_jsonl, light_rows)
    save_json(summary_json, payload["meta"])
    print(f"[collect] saved: {raw_pkl}")
    return payload


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", required=True)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    os.makedirs(args.run_dir, exist_ok=True)
    collect_hidden(cfg, Path(args.run_dir))
    write_collect_cache_record(
        cfg,
        run_dir=Path(args.run_dir),
        source_run_dir=Path(args.run_dir),
        reuse_mode="fresh",
    )


if __name__ == "__main__":
    main()
