#!/usr/bin/env python3
import argparse
import datetime
import json
import os
import time
from typing import Optional

import torch
import tqdm
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from gsm_common import (
    Gsm8kEvaluator,
    PROMPT_VARIANTS,
    build_prompt,
    gsm8k_dataset_postprocess,
    gsm8k_postprocess,
)

DEFAULT_MODEL_PATH = "meta-llama/Meta-Llama-3.1-8B-Instruct"


def load_dataset_flexible(dataset_name: str, split: str, dataset_config: Optional[str]):
    if dataset_config:
        return load_dataset(dataset_name, dataset_config, split=split)
    try:
        return load_dataset(dataset_name, split=split)
    except Exception:
        return load_dataset(dataset_name, "main", split=split)


def get_torch_dtype(name: str, use_cuda: bool):
    key = (name or "auto").strip().lower()
    if key == "auto":
        return torch.bfloat16 if use_cuda else torch.float32
    if key == "bfloat16":
        return torch.bfloat16
    if key == "float16":
        return torch.float16
    if key == "float32":
        return torch.float32
    raise ValueError(f"Unsupported dtype: {name}")


def resolve_hf_token(cli_token: Optional[str]) -> Optional[str]:
    token = (
        cli_token
        or os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGINGFACE_HUB_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    )
    if token:
        return token
    try:
        from huggingface_hub import HfFolder
    except Exception:
        return None
    try:
        return HfFolder.get_token()
    except Exception:
        return None


def is_probably_gated_model(model_path: str) -> bool:
    lowered = model_path.strip().lower()
    return lowered.startswith("meta-llama/")


def build_gated_model_help(model_path: str) -> str:
    return (
        f"Cannot access gated model: {model_path}\n"
        "Required steps:\n"
        f"  1) Request access on https://huggingface.co/{model_path}\n"
        "  2) Authenticate on this machine: huggingface-cli login\n"
        "     or pass --hf-token / export HF_TOKEN / HUGGINGFACE_HUB_TOKEN\n"
    )


def is_gated_repo_error(exc: Exception) -> bool:
    text = str(exc).lower()
    markers = (
        "gated repo",
        "cannot access gated repo",
        "you are trying to access a gated repo",
        "401 client error",
        "unauthorized",
        "access to model",
        "please log in",
    )
    return any(marker in text for marker in markers)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate GSM8K on AR models with selectable prompt variants."
    )
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--dataset", default="openai/gsm8k")
    parser.add_argument("--dataset-config", default="main")
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--do-sample", action="store_true")
    parser.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"])
    parser.add_argument(
        "--prompt-variant",
        default="default",
        choices=list(PROMPT_VARIANTS),
        help="default/fewshot/zeroshot/direct/fewshot_direct",
    )
    parser.add_argument("--output", default=None)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--hf-token",
        default=None,
        help="Hugging Face access token for gated models (can also use HF_TOKEN/HUGGINGFACE_HUB_TOKEN).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    if args.seed is not None:
        torch.manual_seed(int(args.seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(args.seed))

    model_path = args.model_path or os.environ.get("MODEL_PATH") or DEFAULT_MODEL_PATH
    hf_token = resolve_hf_token(args.hf_token)
    if hf_token:
        os.environ["HUGGINGFACE_HUB_TOKEN"] = hf_token
    elif is_probably_gated_model(model_path):
        raise RuntimeError(build_gated_model_help(model_path))
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    dtype = get_torch_dtype(args.dtype, use_cuda)
    if use_cuda and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        print("==> bfloat16 is not supported on this GPU, falling back to float16")
        dtype = torch.float16

    print(f"==> Loading model: {model_path}")
    print(f"==> Device: {device}, dtype: {dtype}")
    model_load_kwargs = {
        "torch_dtype": dtype,
        "trust_remote_code": True,
    }
    tokenizer_load_kwargs = {
        "trust_remote_code": True,
    }
    if hf_token:
        model_load_kwargs["token"] = hf_token
        tokenizer_load_kwargs["token"] = hf_token

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            **model_load_kwargs,
        )
    except Exception as exc:
        if is_gated_repo_error(exc):
            raise RuntimeError(build_gated_model_help(model_path)) from exc
        raise
    if use_cuda:
        model = model.to(device)
    model.eval()

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            **tokenizer_load_kwargs,
        )
    except Exception as exc:
        if is_gated_repo_error(exc):
            raise RuntimeError(build_gated_model_help(model_path)) from exc
        raise
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise RuntimeError("Tokenizer has no pad_token_id and no eos_token_id.")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    print(f"==> Loading dataset: {args.dataset}")
    dataset = load_dataset_flexible(args.dataset, args.split, args.dataset_config)
    if args.limit is not None and args.limit > 0:
        dataset = dataset.select(range(min(args.limit, len(dataset))))
    total_before_shard = len(dataset)
    print(f"==> Loaded {total_before_shard} samples before shard")

    num_shards = max(1, int(args.num_shards))
    shard_idx = int(args.shard_idx)
    if shard_idx < 0 or shard_idx >= num_shards:
        raise ValueError(f"--shard-idx must be in [0, {num_shards - 1}]")
    dataset = dataset.add_column("_orig_index", list(range(len(dataset))))
    if num_shards > 1:
        dataset = dataset.shard(num_shards=num_shards, index=shard_idx, contiguous=True)
        print(f"==> Shard: {shard_idx}/{num_shards} -> {len(dataset)} samples")

    output_path = args.output
    if not output_path:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = f"results/gsm8k_ar_{args.prompt_variant}_{timestamp}.jsonl"
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    evaluator = Gsm8kEvaluator()
    total = len(dataset)
    processed = 0
    correct = 0
    null_prediction_count = 0
    non_numeric_prediction_count = 0
    prompt_chars_sum = 0
    response_chars_sum = 0
    batch_size = max(1, int(args.batch_size))

    do_sample = bool(args.do_sample or args.temperature > 0.0)
    generation_kwargs = {
        "max_new_tokens": int(args.max_new_tokens),
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        generation_kwargs["temperature"] = max(float(args.temperature), 1e-5)
        generation_kwargs["top_p"] = float(args.top_p)
        generation_kwargs["top_k"] = int(args.top_k)
    else:
        # Some checkpoints ship sampling defaults in generation_config (e.g. temperature/top_p).
        # Set neutral values explicitly to avoid misleading warnings in greedy decoding.
        generation_kwargs["temperature"] = 1.0
        generation_kwargs["top_p"] = 1.0
        generation_kwargs["top_k"] = 50

    run_start = time.perf_counter()
    with open(output_path, "w", encoding="utf-8") as f:
        for start in tqdm.tqdm(range(0, total, batch_size), desc=f"gsm8k/ar/{args.prompt_variant}"):
            end = min(start + batch_size, total)
            docs = [dataset[i] for i in range(start, end)]
            orig_indices = [doc.get("_orig_index", start + i) for i, doc in enumerate(docs)]
            questions = [doc.get("question", "") for doc in docs]
            answers_raw = [doc.get("answer", "") for doc in docs]

            prompt_texts, prompts = [], []
            for question in questions:
                prompt_text, prompt = build_prompt(
                    question=question,
                    tokenizer=tokenizer,
                    prompt_variant=args.prompt_variant,
                )
                prompt_texts.append(prompt_text)
                prompts.append(prompt)

            enc = tokenizer(prompts, return_tensors="pt", padding=True)
            enc = {k: v.to(device) for k, v in enc.items()}

            with torch.inference_mode():
                outputs = model.generate(**enc, **generation_kwargs)

            input_len = enc["input_ids"].shape[1]
            gen_texts = tokenizer.batch_decode(outputs[:, input_len:], skip_special_tokens=True)

            for offset, (question, answer_raw, prompt_text, gen_text) in enumerate(
                zip(questions, answers_raw, prompt_texts, gen_texts)
            ):
                idx = int(orig_indices[offset])
                prediction = gsm8k_postprocess(gen_text)
                answer = gsm8k_dataset_postprocess(answer_raw) if answer_raw else answer_raw
                is_correct = evaluator.is_equal(prediction, answer)

                prediction_text = str(prediction).strip()
                if not prediction_text or prediction_text.upper() == "NULL":
                    null_prediction_count += 1
                elif not any(ch.isdigit() for ch in prediction_text):
                    non_numeric_prediction_count += 1

                if is_correct:
                    correct += 1
                processed += 1
                prompt_chars_sum += len(prompt_text)
                response_chars_sum += len(gen_text)

                if args.log_every and processed % args.log_every == 0:
                    running_acc = 100.0 * correct / processed
                    print(
                        f"[{processed}/{total}] Accuracy: {running_acc:.2f}% ({correct}/{processed})",
                        flush=True,
                    )

                record = {
                    "index": idx,
                    "question": question,
                    "answer_raw": answer_raw,
                    "answer": answer,
                    "prediction": prediction,
                    "correct": is_correct,
                    "response": gen_text,
                    "prompt_text": prompt_text,
                    "prompt_variant": args.prompt_variant,
                    "model_path": model_path,
                    "shard_idx": shard_idx,
                    "num_shards": num_shards,
                }
                f.write(json.dumps(record, ensure_ascii=True) + "\n")

    accuracy = 100.0 * correct / total if total else 0.0
    null_prediction_rate = 100.0 * null_prediction_count / total if total else 0.0
    avg_prompt_chars = prompt_chars_sum / total if total else 0.0
    avg_response_chars = response_chars_sum / total if total else 0.0
    elapsed_sec = max(0.0, time.perf_counter() - run_start)
    samples_per_sec = total / elapsed_sec if elapsed_sec > 0 else 0.0
    print(f"Results saved to: {output_path}")
    print(f"Accuracy: {accuracy:.2f}% ({correct}/{total})")
    print(
        "[summary] "
        f"benchmark=gsm8k model=ar prompt_variant={args.prompt_variant} "
        f"dataset={args.dataset} split={args.split} shard={shard_idx}/{num_shards} "
        f"samples={total} correct={correct} accuracy={accuracy:.4f}% "
        f"null_prediction={null_prediction_count} null_prediction_rate={null_prediction_rate:.4f}% "
        f"non_numeric_prediction={non_numeric_prediction_count} "
        f"avg_prompt_chars={avg_prompt_chars:.2f} avg_response_chars={avg_response_chars:.2f} "
        f"elapsed_sec={elapsed_sec:.2f} samples_per_sec={samples_per_sec:.4f} output={output_path}"
    )


if __name__ == "__main__":
    main()
