"""Local OpenAI-compatible SSE inference server powered by real uint8-packed HoloKV.

Designed for 8 GB - 24 GB consumer GPUs (e.g., RTX 4070 8 GB running 4-bit 9B models)
and seamless integration with LM Studio via the HoloKV Generator Plugin (`plugins/lmstudio-holokv`).

Usage:
  # 9B model on 8 GB GPU (4-bit NF4 weights + 4.5-bit HoloKV real packed KV cache)
  python -m holokv.server --model Qwen/Qwen3-8B --load-in-4bit --port 8765

  # Smoke test server without GPU / PyTorch (for testing LM Studio plugin connectivity)
  python -m holokv.server --mock --port 8765
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Iterator


class _BaseEngine:
    model_id: str = "holokv-local"
    mode: str = "holokv_adaptive"

    def get_status(self) -> dict[str, Any]:
        raise NotImplementedError

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        temperature: float = 0.6,
        top_p: float = 0.95,
        max_tokens: int = 2048,
        holokv_mode: str | None = None,
        stop_event: threading.Event | None = None,
    ) -> Iterator[dict[str, Any]]:
        raise NotImplementedError


class MockHoloKVEngine(_BaseEngine):
    """Lightweight mock engine for verifying LM Studio plugin wiring without a GPU."""

    def __init__(self, model_id: str = "holokv-mock-9b", mode: str = "holokv_adaptive") -> None:
        self.model_id = model_id
        self.mode = mode

    def get_status(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "engine": "mock",
            "model": self.model_id,
            "holokv_mode": self.mode,
            "gpu": "mock",
        }

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        temperature: float = 0.6,
        top_p: float = 0.95,
        max_tokens: int = 256,
        holokv_mode: str | None = None,
        stop_event: threading.Event | None = None,
    ) -> Iterator[dict[str, Any]]:
        user_last = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                user_last = str(m.get("content", ""))
                break
        active_mode = holokv_mode or self.mode
        tokens = [
            "<think>",
            "Checking HoloKV bridge connectivity... ",
            f"Active KV mode: {active_mode}. ",
            "Real uint8 bit-plane packing ready.",
            "</think>",
            f"HoloKV local bridge is connected! (mode=`{active_mode}`, model=`{self.model_id}`)\n\n",
            f"Received prompt ({len(user_last)} chars): {user_last[:120]}",
        ]
        t0 = time.perf_counter()
        for tok in tokens:
            if stop_event and stop_event.is_set():
                return
            yield {"delta": tok}
            time.sleep(0.04)
        elapsed = max(time.perf_counter() - t0, 1e-3)
        yield {
            "done": True,
            "stats": {
                "mode": active_mode,
                "context_tokens": 512,
                "actual_kv_mb": 14.5,
                "bf16_kv_mb": 50.0,
                "saved_kv_mb": 35.5,
                "vram_reduction_pct": 71.0,
                "mean_read_bits": 3.84,
                "generated_tokens": len(tokens),
                "tokens_per_sec": round(len(tokens) / elapsed, 1),
            },
        }


class TorchHoloKVEngine(_BaseEngine):
    """Real GPU engine: HuggingFace 9B/7B/8B model (4-bit NF4 or BF16) + uint8 HoloKV cache."""

    def __init__(
        self,
        model_id: str,
        mode: str = "holokv_adaptive",
        load_in_4bit: bool = True,
        dtype: str = "bfloat16",
        block_size: int = 64,
        sink_tokens: int = 4,
        rho_min: float = 0.10,
        rho_max: float = 0.30,
    ) -> None:
        import os
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from holokv.packed_kv_cache import enable_holokv

        self.torch = torch
        self.model_id = model_id
        self.mode = mode
        self._lock = threading.Lock()

        torch_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float16

        # Support passing a local .gguf file directly!
        gguf_kwargs: dict[str, Any] = {}
        load_source = model_id
        if model_id.lower().endswith(".gguf") and os.path.isfile(model_id):
            load_source = os.path.dirname(os.path.abspath(model_id))
            gguf_file = os.path.basename(model_id)
            gguf_kwargs["gguf_file"] = gguf_file
            print(f"[HoloKV] Detected local GGUF file: {gguf_file} (in {load_source})", flush=True)

        print(f"[HoloKV] Loading tokenizer: {model_id}", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(
            load_source, trust_remote_code=True, **gguf_kwargs
        )

        load_kwargs: dict[str, Any] = {
            "device_map": "auto",
            "trust_remote_code": True,
            **gguf_kwargs,
        }
        if load_in_4bit:
            try:
                from transformers import BitsAndBytesConfig

                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch_dtype,
                )
                print("[HoloKV] Loading model weights in 4-bit NF4 (bitsandbytes) for 8GB+ GPU fit...", flush=True)
            except Exception as exc:
                print(
                    f"[HoloKV] Warning: bitsandbytes unavailable ({exc}); falling back to {dtype}.",
                    flush=True,
                )
                load_kwargs["torch_dtype"] = torch_dtype
        else:
            load_kwargs["torch_dtype"] = torch_dtype

        self.model = AutoModelForCausalLM.from_pretrained(load_source, **load_kwargs)
        self.model.eval()
        self.controller = enable_holokv(
            self.model,
            mode=mode,
            block_size=block_size,
            sink_tokens=sink_tokens,
            rho_min=rho_min,
            rho_max=rho_max,
        )
        self.device = next(self.model.parameters()).device
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        vram_gb = (torch.cuda.memory_allocated(0) / (1024**3)) if torch.cuda.is_available() else 0.0
        print(
            f"[HoloKV] Ready on {gpu_name} | Weights VRAM: {vram_gb:.2f} GB | KV Mode: {mode}",
            flush=True,
        )

    def get_status(self) -> dict[str, Any]:
        torch = self.torch
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        alloc_gb = (torch.cuda.memory_allocated(0) / (1024**3)) if torch.cuda.is_available() else 0.0
        total_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 0.0
        return {
            "status": "ok",
            "engine": "holokv-torch-packed",
            "model": self.model_id,
            "holokv_mode": self.controller.mode,
            "gpu": gpu_name,
            "vram_allocated_gb": round(alloc_gb, 2),
            "vram_total_gb": round(total_gb, 2),
            "kv_stats": self.controller.get_vram_stats(),
        }

    def _sample_next_token(self, logits, temperature: float, top_p: float):
        torch = self.torch
        if temperature <= 1e-4:
            return torch.argmax(logits, dim=-1, keepdim=True)
        scaled = logits.float() / max(temperature, 1e-4)
        probs = torch.softmax(scaled, dim=-1)
        if 0.0 < top_p < 1.0:
            sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
            cum = torch.cumsum(sorted_probs, dim=-1)
            mask = (cum - sorted_probs) > top_p
            sorted_probs = sorted_probs.masked_fill(mask, 0.0)
            sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp(min=1e-9)
            pick = torch.multinomial(sorted_probs, num_samples=1)
            return sorted_idx.gather(-1, pick)
        return torch.multinomial(probs, num_samples=1)

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        temperature: float = 0.6,
        top_p: float = 0.95,
        max_tokens: int = 2048,
        holokv_mode: str | None = None,
        stop_event: threading.Event | None = None,
    ) -> Iterator[dict[str, Any]]:
        torch = self.torch
        with self._lock:
            self.controller.reset()
            if holokv_mode in {"holokv_adaptive", "holokv_4bit", "holokv_2bit", "full"}:
                self.controller.mode = holokv_mode

            if hasattr(self.tokenizer, "apply_chat_template"):
                prompt_text = self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            else:
                prompt_text = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages) + "\nassistant:"

            inputs = self.tokenizer(prompt_text, return_tensors="pt")
            input_ids = inputs["input_ids"].to(self.device)
            prompt_len = int(input_ids.shape[1])

            eos_ids = set()
            if self.tokenizer.eos_token_id is not None:
                if isinstance(self.tokenizer.eos_token_id, list):
                    eos_ids.update(self.tokenizer.eos_token_id)
                else:
                    eos_ids.add(int(self.tokenizer.eos_token_id))

            t_start = time.perf_counter()
            generated_ids: list[int] = []
            prev_text = ""

            with torch.inference_mode():
                # 1) Prefill prompt (populates sealed uint8 bit-planes, use_cache=False prevents HF BF16 duplicate!)
                pos_prefill = torch.arange(0, prompt_len, device=self.device).unsqueeze(0)
                out = self.model(input_ids=input_ids, position_ids=pos_prefill, use_cache=False)
                next_tok = self._sample_next_token(out.logits[:, -1, :], temperature, top_p)
                cur_pos = prompt_len

                for _ in range(max_tokens):
                    if stop_event and stop_event.is_set():
                        break
                    tok_id = int(next_tok.item())
                    if tok_id in eos_ids:
                        break
                    generated_ids.append(tok_id)
                    full_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
                    delta = full_text[len(prev_text) :]
                    prev_text = full_text

                    # Update Long-CoT backtracking trigger on the latest window
                    self.controller.update_backtracking_from_text(full_text[-64:])
                    if delta:
                        yield {"delta": delta}

                    pos_step = torch.tensor([[cur_pos]], device=self.device, dtype=torch.long)
                    out = self.model(input_ids=next_tok, position_ids=pos_step, use_cache=False)
                    next_tok = self._sample_next_token(out.logits[:, -1, :], temperature, top_p)
                    cur_pos += 1

            elapsed = max(time.perf_counter() - t_start, 1e-3)
            stats = self.controller.get_vram_stats()
            stats["generated_tokens"] = len(generated_ids)
            stats["tokens_per_sec"] = round(len(generated_ids) / elapsed, 2)
            yield {"done": True, "stats": stats}


def _make_handler(engine: _BaseEngine):
    class HoloKVRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            sys.stderr.write(f"[HoloKV HTTP] {self.address_string()} - {format % args}\n")

        def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            if self.path in {"/health", "/v1/health"}:
                self._send_json(engine.get_status())
                return
            if self.path == "/v1/models":
                self._send_json(
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": engine.model_id,
                                "object": "model",
                                "owned_by": "holokv-local",
                            }
                        ],
                    }
                )
                return
            self._send_json({"error": f"Unknown path: {self.path}"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self._send_json({"error": f"Unknown path: {self.path}"}, status=HTTPStatus.NOT_FOUND)
                return

            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                req = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_json({"error": f"Invalid JSON: {exc}"}, status=HTTPStatus.BAD_REQUEST)
                return

            messages = req.get("messages", [])
            temperature = float(req.get("temperature", 0.6))
            top_p = float(req.get("top_p", 0.95))
            max_tokens = int(req.get("max_tokens", 2048))
            stream = bool(req.get("stream", True))
            holokv_mode = req.get("holokv_mode")

            completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())
            stop_event = threading.Event()

            if not stream:
                parts: list[str] = []
                stats: dict[str, Any] = {}
                for ev in engine.stream_chat(
                    messages,
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_tokens,
                    holokv_mode=holokv_mode,
                    stop_event=stop_event,
                ):
                    if "delta" in ev:
                        parts.append(ev["delta"])
                    elif ev.get("done"):
                        stats = ev.get("stats", {})
                self._send_json(
                    {
                        "id": completion_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": engine.model_id,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "".join(parts)},
                                "finish_reason": "stop",
                            }
                        ],
                        "holokv_stats": stats,
                    }
                )
                return

            # Server-Sent Events (SSE) OpenAI streaming
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()

            try:
                for ev in engine.stream_chat(
                    messages,
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_tokens,
                    holokv_mode=holokv_mode,
                    stop_event=stop_event,
                ):
                    if "delta" in ev:
                        chunk = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": engine.model_id,
                            "choices": [{"index": 0, "delta": {"content": ev["delta"]}, "finish_reason": None}],
                        }
                        line = f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8")
                        self.wfile.write(line)
                        self.wfile.flush()
                    elif ev.get("done"):
                        final_chunk = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": engine.model_id,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                            "holokv_stats": ev.get("stats", {}),
                        }
                        self.wfile.write(f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                stop_event.set()

    return HoloKVRequestHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="HoloKV Local OpenAI-Compatible Inference Server (for LM Studio 2B Plugin)")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-8B", help="HuggingFace model ID or local path (e.g., 9B/8B/7B)")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--mode",
        type=str,
        default="holokv_adaptive",
        choices=["holokv_adaptive", "holokv_4bit", "holokv_2bit", "full"],
    )
    parser.add_argument("--load-in-4bit", action="store_true", help="Load model weights in 4-bit NF4 (recommended for 9B on 8 GB VRAM)")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16"])
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--sink-tokens", type=int, default=4)
    parser.add_argument("--rho-min", type=float, default=0.10)
    parser.add_argument("--rho-max", type=float, default=0.30)
    parser.add_argument("--mock", action="store_true", help="Run lightweight mock backend without GPU/PyTorch")
    args = parser.parse_args()

    if args.mock:
        engine: _BaseEngine = MockHoloKVEngine(model_id=args.model, mode=args.mode)
    else:
        engine = TorchHoloKVEngine(
            model_id=args.model,
            mode=args.mode,
            load_in_4bit=args.load_in_4bit,
            dtype=args.dtype,
            block_size=args.block_size,
            sink_tokens=args.sink_tokens,
            rho_min=args.rho_min,
            rho_max=args.rho_max,
        )

    httpd = ThreadingHTTPServer((args.host, args.port), _make_handler(engine))
    print(f"[HoloKV] OpenAI-compatible server listening on http://{args.host}:{args.port}/v1", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[HoloKV] Shutting down server.", flush=True)
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
