from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator
import copy

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from provenance_gsm8k.src.utils.io import resolve_token
from provenance_gsm8k.src.utils.metrics import infer_answer_verifier


@dataclass
class ForwardPack:
    input_ids: torch.Tensor
    hidden_states: tuple[torch.Tensor, ...]
    logits: torch.Tensor


class ModelRunner:
    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.model_cfg = cfg["model"]
        self.prompt_cfg = cfg["prompt"]

        token = resolve_token(self.model_cfg.get("hf_token"))
        self.hf_token = token
        if token:
            # Keep auth available for downstream tooling that checks env directly.
            import os

            os.environ["HUGGINGFACE_HUB_TOKEN"] = token

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = self._resolve_dtype(self.model_cfg.get("dtype", "auto"), self.device.type == "cuda")
        if self.device.type == "cuda" and self.dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            self.dtype = torch.float16

        load_kwargs = {
            "torch_dtype": self.dtype,
            "trust_remote_code": bool(self.model_cfg.get("trust_remote_code", True)),
        }
        tok_kwargs = {"trust_remote_code": bool(self.model_cfg.get("trust_remote_code", True))}
        if token:
            load_kwargs["token"] = token
            tok_kwargs["token"] = token

        self.model = AutoModelForCausalLM.from_pretrained(self.model_cfg["model_path"], **load_kwargs)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_cfg["model_path"], **tok_kwargs)

        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token_id is None:
                raise RuntimeError("Tokenizer has no pad/eos token id.")
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        if self.device.type == "cuda":
            self.model = self.model.to(self.device)
        self.model.eval()

    @staticmethod
    def _resolve_dtype(name: str, use_cuda: bool):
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

    @property
    def num_layers(self) -> int:
        return int(self.model.config.num_hidden_layers)

    def transformer_layers(self) -> list[torch.nn.Module]:
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            return list(self.model.model.layers)
        if hasattr(self.model, "transformer") and hasattr(self.model.transformer, "h"):
            return list(self.model.transformer.h)
        raise RuntimeError("Unsupported model architecture for layer steering.")

    def auto_layers(self, auto_layers_count: int = 3, layer_indices: list[int] | None = None) -> list[int]:
        if layer_indices:
            valid = sorted(set(max(0, min(self.num_layers - 1, int(x))) for x in layer_indices))
            return valid
        if auto_layers_count <= 1:
            return [self.num_layers // 2]
        anchors = [0.25, 0.5, 0.75]
        if auto_layers_count > 3:
            anchors = [i / (auto_layers_count + 1) for i in range(1, auto_layers_count + 1)]
        layers = []
        for frac in anchors[:auto_layers_count]:
            idx = int(round((self.num_layers - 1) * frac))
            layers.append(max(0, min(self.num_layers - 1, idx)))
        return sorted(set(layers))

    @staticmethod
    def _answer_instruction(verifier_name: str | None) -> tuple[str, str]:
        key = str(verifier_name or "numeric").strip().lower()
        if key == "symbolic_math":
            return "Return only the final mathematical expression or value.", "<expression>"
        if key == "exact_text":
            return "Return only the final short answer.", "<short answer>"
        return "Return only the numeric final answer.", "<number>"

    def build_prompt(
        self,
        question: str,
        *,
        verifier: str | None = None,
        dataset_name: str | None = None,
    ) -> str:
        anchor_phrase = self.prompt_cfg.get("anchor_phrase", "Therefore, the answer is ")
        style = (self.prompt_cfg.get("style", "cot") or "cot").strip().lower()
        use_fewshot = bool(self.prompt_cfg.get("use_fewshot", False))
        verifier_name = verifier or infer_answer_verifier(dataset_name=dataset_name, answer_text="")
        answer_instruction, answer_placeholder = self._answer_instruction(verifier_name)

        if style == "direct":
            content = (
                f"Question: {question}\n"
                f"{answer_instruction} End as: {anchor_phrase}{answer_placeholder}"
            )
        else:
            content = (
                f"Question: {question}\n"
                "Let's think step by step. "
                f"At the end, write exactly one final line: {anchor_phrase}{answer_placeholder}"
            )

        if not hasattr(self.tokenizer, "apply_chat_template"):
            return content

        messages = []
        if use_fewshot:
            messages.extend(self._load_fewshot_context())
        messages.append({"role": "user", "content": content})
        try:
            return self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        except ImportError as exc:
            # Some environments ship transformers without jinja2>=3.1.
            # Fallback to a plain-text chat transcript to keep runs alive.
            if "jinja2" in str(exc).lower():
                return self._render_plain_chat(messages)
            raise

    @staticmethod
    def _load_fewshot_context() -> list[dict[str, str]]:
        try:
            # Reuse the same few-shot examples as legacy mode.
            from gsm_common import FEWSHOT_CONTEXT  # type: ignore

            return copy.deepcopy(FEWSHOT_CONTEXT)
        except Exception:
            return []

    @staticmethod
    def _render_plain_chat(messages: list[dict[str, str]]) -> str:
        blocks: list[str] = []
        for msg in messages:
            role = str(msg.get("role", "user")).strip().lower()
            content = str(msg.get("content", "")).strip()
            if role == "assistant":
                blocks.append(f"Assistant: {content}")
            else:
                blocks.append(f"User: {content}")
        if not messages or str(messages[-1].get("role", "")).strip().lower() != "assistant":
            blocks.append("Assistant:")
        return "\n\n".join(blocks)

    def generate(
        self,
        prompt: str,
        max_new_tokens: int,
        do_sample: bool,
        temperature: float,
        top_p: float,
        top_k: int,
    ) -> tuple[str, torch.Tensor]:
        enc = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        enc = {k: v.to(self.device) for k, v in enc.items()}

        kwargs = {
            "max_new_tokens": int(max_new_tokens),
            "do_sample": bool(do_sample),
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample:
            kwargs["temperature"] = max(float(temperature), 1e-5)
            kwargs["top_p"] = float(top_p)
            kwargs["top_k"] = int(top_k)
        else:
            kwargs["temperature"] = 1.0
            kwargs["top_p"] = 1.0
            kwargs["top_k"] = 50

        with torch.inference_mode():
            out = self.model.generate(**enc, **kwargs)

        prompt_len = enc["input_ids"].shape[1]
        gen_ids = out[:, prompt_len:]
        text = self.tokenizer.batch_decode(gen_ids, skip_special_tokens=True)[0]
        return text, gen_ids

    def _encode_ids(self, text: str) -> torch.Tensor:
        return self.tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(self.device)

    @staticmethod
    def _steer_hidden_tensor(hidden: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        if hidden.ndim < 2:
            return hidden
        steered = hidden.clone()
        delta_t = delta.to(device=hidden.device, dtype=hidden.dtype)
        if steered.ndim == 3:
            steered[:, -1, :] = steered[:, -1, :] + delta_t.view(1, 1, -1)
            return steered
        if steered.ndim == 2:
            steered[-1, :] = steered[-1, :] + delta_t.view(-1)
            return steered
        return hidden

    @staticmethod
    def _steer_layer_output(output: Any, delta: torch.Tensor) -> Any:
        if isinstance(output, tuple) and output:
            return (ModelRunner._steer_hidden_tensor(output[0], delta), *output[1:])
        if isinstance(output, torch.Tensor):
            return ModelRunner._steer_hidden_tensor(output, delta)
        return output

    @contextmanager
    def layer_steering(self, direction_by_layer: dict[int, np.ndarray], scale: float) -> Iterator[None]:
        if not direction_by_layer or abs(float(scale)) <= 1e-12:
            yield
            return

        layers = self.transformer_layers()
        handles = []
        for layer_idx, delta in direction_by_layer.items():
            if layer_idx < 0 or layer_idx >= len(layers):
                continue
            delta_tensor = torch.as_tensor(np.asarray(delta, dtype=np.float32), device=self.device)

            def _hook(_module, _inputs, output, *, delta_t=delta_tensor):
                return self._steer_layer_output(output, delta_t * float(scale))

            handles.append(layers[layer_idx].register_forward_hook(_hook))
        try:
            yield
        finally:
            for handle in handles:
                handle.remove()

    def forward_text(self, text: str) -> ForwardPack:
        enc = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)
        input_ids = enc["input_ids"].to(self.device)
        attn = enc.get("attention_mask")
        if attn is not None:
            attn = attn.to(self.device)

        with torch.inference_mode():
            out = self.model(input_ids=input_ids, attention_mask=attn, output_hidden_states=True, use_cache=False)

        return ForwardPack(input_ids=input_ids, hidden_states=out.hidden_states, logits=out.logits)

    def forward_text_with_steering(
        self,
        text: str,
        *,
        direction_by_layer: dict[int, np.ndarray] | None,
        scale: float,
    ) -> ForwardPack:
        with self.layer_steering(direction_by_layer or {}, scale):
            return self.forward_text(text)

    def score_continuation(self, prefix: str, continuation: str) -> dict[str, float | int] | None:
        prefix_ids = self.tokenize_ids(prefix)
        continuation_ids = self.tokenize_ids(continuation)
        if not prefix_ids or not continuation_ids:
            return None

        full_text = prefix + continuation
        enc = self.tokenizer(full_text, return_tensors="pt", add_special_tokens=False)
        input_ids = enc["input_ids"].to(self.device)
        attn = enc.get("attention_mask")
        if attn is not None:
            attn = attn.to(self.device)

        with torch.inference_mode():
            out = self.model(input_ids=input_ids, attention_mask=attn, use_cache=False)

        logits = out.logits[0]
        start = len(prefix_ids)
        token_logprobs = []
        for idx in range(start, input_ids.shape[1]):
            prev_pos = idx - 1
            if prev_pos < 0:
                continue
            token_id = int(input_ids[0, idx].item())
            log_probs = torch.log_softmax(logits[prev_pos].float(), dim=-1)
            token_logprobs.append(float(log_probs[token_id].item()))
        if not token_logprobs:
            return None

        logprob_sum = float(np.sum(token_logprobs))
        logprob_mean = float(np.mean(token_logprobs))
        mean_prob = float(np.exp(logprob_mean))
        return {
            "token_count": int(len(token_logprobs)),
            "answer_logprob_sum": logprob_sum,
            "answer_logprob_mean": logprob_mean,
            "answer_prob_mean": mean_prob,
        }

    def generate_with_steering(
        self,
        prompt: str,
        *,
        direction_by_layer: dict[int, np.ndarray] | None,
        scale: float,
        max_new_tokens: int,
        do_sample: bool,
        temperature: float,
        top_p: float,
        top_k: int,
    ) -> tuple[str, torch.Tensor]:
        with self.layer_steering(direction_by_layer or {}, scale):
            return self.generate(
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            )

    def tokenize_ids(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def token_id_from_text(self, piece: str) -> int | None:
        ids = self.tokenize_ids(piece)
        if not ids:
            return None
        return int(ids[0])
