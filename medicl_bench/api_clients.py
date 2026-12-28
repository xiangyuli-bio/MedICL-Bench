"""TeamoRouter commercial API clients for all 4 benchmark models with proxy, caching, and cost tracking."""

from __future__ import annotations

import base64
import io
import json
import time
import urllib.error
import urllib.request
from typing import Any, Optional

from PIL import Image

from .config import load_env
from .mask_postproc import pil_to_png_bytes

# Live TeamoRouter pricing (USD per 1M tokens, or fixed per image) fetched 2026-12-15
PRICING_USD = {
    "gpt-6.3-astra": {"input": 1.28, "cached_input": 0.064, "output": 6.40},
    "gemini-4-neon": {"input": 0.525, "cached_input": 0.02625, "output": 2.625},
    "gemini-nano-banana-3": {"input": 0.945, "cached_input": 0.945, "output": 18.90},
    "gpt-image-2.6-sunburst": {"per_image_1k": 0.02},
}


class TeamoRouterClient:
    def __init__(self, proxy: Optional[str] = None, timeout: int = 90, max_retries: int = 4):
        env = load_env()
        self.api_key = env["TEAMOROUTER_API_KEY"]
        self.openai_base = env.get("TEAMOROUTER_OPENAI_BASE_URL", "https://api.teamorouter.com/v1").rstrip("/")
        self.gemini_base = env.get("TEAMOROUTER_GEMINI_BASE_URL", "https://api.teamorouter.com").rstrip("/")
        self.proxy = proxy if proxy is not None else env.get("TEAMOROUTER_PROXY", "")
        self.timeout = timeout
        self.max_retries = max_retries
        if self.proxy:
            self.opener = urllib.request.build_opener(
                urllib.request.ProxyHandler({"http": self.proxy, "https": self.proxy})
            )
        else:
            self.opener = urllib.request.build_opener()

    def _request_json(self, url: str, data: bytes, headers: dict[str, str]) -> dict[str, Any]:
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            req = urllib.request.Request(url, data=data, headers=headers)
            try:
                with self.opener.open(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", errors="replace")[:500]
                last_err = RuntimeError(f"HTTP {e.code}: {body}")
                retryable_400 = (e.code == 400 and "upstream_error" in body)
                if (e.code in (429, 500, 502, 503, 504) or retryable_400) and attempt + 1 < self.max_retries:
                    time.sleep(min(30.0, 2.0 ** (attempt + 1)))
                    continue
                raise last_err
            except Exception as e:
                last_err = e
                if attempt + 1 < self.max_retries:
                    time.sleep(min(20.0, 2.0 ** (attempt + 1)))
                    continue
                raise
        raise last_err or RuntimeError("Request failed")

    # ------------------------------------------------------------------
    # 1. OpenAI Chat Completions VLM (gpt-6.3-astra)
    # ------------------------------------------------------------------
    def call_openai_vlm(
        self,
        model: str,
        system_prompt: str,
        instruction: str,
        support_items: list[tuple[Optional[Image.Image], Image.Image]],
        query_img: Image.Image,
        max_completion_tokens: int = 2048,
    ) -> dict[str, Any]:
        """Call GPT-6.3 Astra with support prefix first (for prompt caching) and query image last."""
        user_content: list[dict[str, Any]] = [{"type": "text", "text": instruction}]
        for idx, (s_img, s_mask) in enumerate(support_items, start=1):
            if s_img is not None:
                user_content.append({"type": "text", "text": f"Support Example {idx} - Image:"})
                user_content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{base64.b64encode(pil_to_png_bytes(s_img)).decode()}", "detail": "high"},
                })
            user_content.append({"type": "text", "text": f"Support Example {idx} - Ground Truth Mask:"})
            user_content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{base64.b64encode(pil_to_png_bytes(s_mask)).decode()}", "detail": "high"},
            })

        user_content.append({"type": "text", "text": "Query Image to segment:"})
        user_content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{base64.b64encode(pil_to_png_bytes(query_img)).decode()}", "detail": "high"},
        })

        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "max_completion_tokens": max_completion_tokens,
            "temperature": 0.0,
            "reasoning_effort": "low",
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": "medicl-bench/1.0",
        }
        t0 = time.time()
        try:
            resp = self._request_json(f"{self.openai_base}/chat/completions", json.dumps(payload).encode("utf-8"), headers)
        except RuntimeError as e:
            # Fallback if reasoning_effort or temperature is rejected by a model variant
            if "reasoning_effort" in str(e) or "temperature" in str(e):
                payload.pop("reasoning_effort", None)
                payload.pop("temperature", None)
                resp = self._request_json(f"{self.openai_base}/chat/completions", json.dumps(payload).encode("utf-8"), headers)
            else:
                raise
        latency = time.time() - t0
        msg = resp["choices"][0]["message"]
        text = msg.get("content") or ""
        usage = resp.get("usage") or {}
        prompt_tok = int(usage.get("prompt_tokens", 0))
        cached_tok = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
        comp_tok = int(usage.get("completion_tokens", 0))
        p = PRICING_USD.get(model, {"input": 1.28, "cached_input": 0.064, "output": 6.40})
        cost_usd = (
            max(0, prompt_tok - cached_tok) * p["input"]
            + cached_tok * p["cached_input"]
            + comp_tok * p["output"]
        ) / 1e6
        return {
            "raw_text": text,
            "usage": usage,
            "cost_usd": cost_usd,
            "latency_sec": round(latency, 3),
            "finish_reason": resp["choices"][0].get("finish_reason"),
        }

    # ------------------------------------------------------------------
    # 2. Gemini Native VLM (gemini-4-neon)
    # ------------------------------------------------------------------
    def call_gemini_vlm(
        self,
        model: str,
        system_prompt: str,
        instruction: str,
        support_items: list[tuple[Optional[Image.Image], Image.Image]],
        query_img: Image.Image,
        max_output_tokens: int = 2048,
    ) -> dict[str, Any]:
        parts: list[dict[str, Any]] = [{"text": instruction}]
        for idx, (s_img, s_mask) in enumerate(support_items, start=1):
            if s_img is not None:
                parts.append({"text": f"Support Example {idx} - Image:"})
                parts.append({"inline_data": {"mime_type": "image/png", "data": base64.b64encode(pil_to_png_bytes(s_img)).decode()}})
            parts.append({"text": f"Support Example {idx} - Ground Truth Mask:"})
            parts.append({"inline_data": {"mime_type": "image/png", "data": base64.b64encode(pil_to_png_bytes(s_mask)).decode()}})
        parts.append({"text": "Query Image to segment:"})
        parts.append({"inline_data": {"mime_type": "image/png", "data": base64.b64encode(pil_to_png_bytes(query_img)).decode()}})

        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": max_output_tokens,
                "responseMimeType": "application/json",
                "thinkingConfig": {"thinkingLevel": "LOW"},
            },
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": "medicl-bench/1.0",
        }
        t0 = time.time()
        try:
            resp = self._request_json(
                f"{self.gemini_base}/v1beta/models/{model}:generateContent",
                json.dumps(payload).encode("utf-8"),
                headers,
            )
        except RuntimeError as e:
            if "thinking" in str(e).lower():
                payload["generationConfig"].pop("thinkingConfig", None)
                resp = self._request_json(
                    f"{self.gemini_base}/v1beta/models/{model}:generateContent",
                    json.dumps(payload).encode("utf-8"),
                    headers,
                )
            else:
                raise
        latency = time.time() - t0
        cands = resp.get("candidates") or []
        text = ""
        finish_reason = None
        if cands:
            finish_reason = cands[0].get("finishReason")
            c_parts = (cands[0].get("content") or {}).get("parts") or []
            text = "".join(p.get("text", "") for p in c_parts if not p.get("thought"))
            if not text:
                text = "".join(p.get("text", "") for p in c_parts)
        usage = resp.get("usageMetadata") or {}
        prompt_tok = int(usage.get("promptTokenCount", 0))
        cached_tok = int(usage.get("cachedContentTokenCount", 0))
        out_tok = int(usage.get("candidatesTokenCount", 0)) + int(usage.get("thoughtsTokenCount", 0))
        p = PRICING_USD.get(model, {"input": 0.525, "cached_input": 0.02625, "output": 2.625})
        cost_usd = (
            max(0, prompt_tok - cached_tok) * p["input"]
            + cached_tok * p["cached_input"]
            + out_tok * p["output"]
        ) / 1e6
        return {
            "raw_text": text,
            "usage": usage,
            "cost_usd": cost_usd,
            "latency_sec": round(latency, 3),
            "finish_reason": finish_reason,
        }

    # ------------------------------------------------------------------
    # 3. Gemini Native Image Generation (gemini-nano-banana-3)
    # ------------------------------------------------------------------
    def call_gemini_image_gen(
        self,
        model: str,
        instruction: str,
        support_items: list[tuple[Optional[Image.Image], Image.Image]],
        query_img: Image.Image,
    ) -> dict[str, Any]:
        parts: list[dict[str, Any]] = [{"text": instruction}]
        for idx, (s_img, s_mask) in enumerate(support_items, start=1):
            if s_img is not None:
                parts.append({"text": f"Support Image {idx}:"})
                parts.append({"inline_data": {"mime_type": "image/png", "data": base64.b64encode(pil_to_png_bytes(s_img)).decode()}})
            parts.append({"text": f"Support Mask {idx}:"})
            parts.append({"inline_data": {"mime_type": "image/png", "data": base64.b64encode(pil_to_png_bytes(s_mask)).decode()}})
        parts.append({"text": "Query Medical Image (generate its binary mask):"})
        parts.append({"inline_data": {"mime_type": "image/png", "data": base64.b64encode(pil_to_png_bytes(query_img)).decode()}})

        payload = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "responseModalities": ["IMAGE"],
                "thinkingConfig": {"thinkingLevel": "LOW"},
            },
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": "medicl-bench/1.0",
        }
        t0 = time.time()
        try:
            resp = self._request_json(
                f"{self.gemini_base}/v1beta/models/{model}:generateContent",
                json.dumps(payload).encode("utf-8"),
                headers,
            )
        except RuntimeError as e:
            if "thinking" in str(e).lower():
                payload["generationConfig"].pop("thinkingConfig", None)
                resp = self._request_json(
                    f"{self.gemini_base}/v1beta/models/{model}:generateContent",
                    json.dumps(payload).encode("utf-8"),
                    headers,
                )
            else:
                raise
        latency = time.time() - t0
        gen_img: Optional[Image.Image] = None
        cands = resp.get("candidates") or []
        finish_reason = None
        if cands:
            finish_reason = cands[0].get("finishReason")
            c_parts = (cands[0].get("content") or {}).get("parts") or []
            for p_item in c_parts:
                idata = p_item.get("inlineData") or p_item.get("inline_data")
                if idata and idata.get("data"):
                    gen_img = Image.open(io.BytesIO(base64.b64decode(idata["data"]))).convert("RGB")
                    break
        usage = resp.get("usageMetadata") or {}
        prompt_tok = int(usage.get("promptTokenCount", 0))
        out_tok = int(usage.get("candidatesTokenCount", 0)) + int(usage.get("thoughtsTokenCount", 0))
        p = PRICING_USD.get(model, {"input": 0.945, "output": 18.90})
        cost_usd = (prompt_tok * p["input"] + out_tok * p["output"]) / 1e6
        return {
            "image": gen_img,
            "usage": usage,
            "cost_usd": cost_usd,
            "latency_sec": round(latency, 3),
            "finish_reason": finish_reason,
        }

    # ------------------------------------------------------------------
    # 4. OpenAI Images Edits (gpt-image-2.6-sunburst)
    # ------------------------------------------------------------------
    def call_openai_image_gen(
        self,
        model: str,
        instruction: str,
        support_items: list[tuple[Optional[Image.Image], Image.Image]],
        query_img: Image.Image,
        size: str = "1024x1024",
    ) -> dict[str, Any]:
        boundary = "----MedICLBenchMultipartBoundary987654321"
        chunks: list[bytes] = []

        def add_field(name: str, val: str):
            chunks.append(
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{val}\r\n".encode("utf-8")
            )

        def add_image(field_name: str, filename: str, pil_img: Image.Image):
            png = pil_to_png_bytes(pil_img)
            chunks.append(
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"{field_name}\"; filename=\"{filename}\"\r\n"
                f"Content-Type: image/png\r\n\r\n".encode("utf-8")
                + png
                + b"\r\n"
            )

        add_field("model", model)
        add_field("prompt", instruction)
        add_field("size", size)
        add_field("n", "1")

        img_idx = 0
        for idx, (s_img, s_mask) in enumerate(support_items, start=1):
            if s_img is not None:
                img_idx += 1
                add_image("image[]", f"support_{idx}_img.png", s_img)
            img_idx += 1
            add_image("image[]", f"support_{idx}_mask.png", s_mask)
        img_idx += 1
        add_image("image[]", "query_img.png", query_img)
        chunks.append(f"--{boundary}--\r\n".encode("utf-8"))

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "User-Agent": "medicl-bench/1.0",
        }
        t0 = time.time()
        resp = self._request_json(f"{self.openai_base}/images/edits", b"".join(chunks), headers)
        latency = time.time() - t0
        gen_img: Optional[Image.Image] = None
        items = resp.get("data") or []
        if items:
            item = items[0]
            if item.get("b64_json"):
                gen_img = Image.open(io.BytesIO(base64.b64decode(item["b64_json"]))).convert("RGB")
            elif item.get("url"):
                req_img = urllib.request.Request(item["url"], headers={"User-Agent": "medicl-bench/1.0"})
                with self.opener.open(req_img, timeout=60) as r_img:
                    gen_img = Image.open(io.BytesIO(r_img.read())).convert("RGB")

        cost_usd = PRICING_USD.get(model, {}).get("per_image_1k", 0.02)
        return {
            "image": gen_img,
            "usage": resp.get("usage") or {"per_image": 1},
            "cost_usd": cost_usd,
            "latency_sec": round(latency, 3),
            "finish_reason": "ok" if gen_img is not None else "no_image",
        }


class DiscoveryClient:
    """Intern-AI Discovery API client (OpenAI-compatible, free academic ink-points, no 7897 proxy)."""

    def __init__(self, timeout: int = 90, max_retries: int = 5):
        env = load_env()
        self.api_key = env["DISCOVERY_API_KEY"]
        self.base_url = env.get("DISCOVERY_BASE_URL", "https://discovery-api.intern-ai.org.cn/v1").rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.opener = urllib.request.build_opener()

    def _request_json(self, url: str, data: bytes, headers: dict[str, str]) -> dict[str, Any]:
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            req = urllib.request.Request(url, data=data, headers=headers)
            try:
                with self.opener.open(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", errors="replace")[:500]
                last_err = RuntimeError(f"HTTP {e.code}: {body}")
                if e.code in (429, 500, 502, 503, 504) and attempt + 1 < self.max_retries:
                    time.sleep(min(45.0, 3.0 * (2 ** attempt)))
                    continue
                raise last_err
            except Exception as e:
                last_err = e
                if attempt + 1 < self.max_retries:
                    time.sleep(min(25.0, 2.0 ** (attempt + 1)))
                    continue
                raise
        raise last_err or RuntimeError("Discovery request failed")

    def call_vlm(
        self,
        model: str,
        system_prompt: str,
        instruction: str,
        support_items: list[tuple[Optional[Image.Image], Image.Image]],
        query_img: Image.Image,
        max_tokens: int = 2048,
        extra_payload: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        user_content: list[dict[str, Any]] = [{"type": "text", "text": instruction}]
        for idx, (s_img, s_mask) in enumerate(support_items, start=1):
            if s_img is not None:
                user_content.append({"type": "text", "text": f"Support Example {idx} - Image:"})
                user_content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{base64.b64encode(pil_to_png_bytes(s_img)).decode()}"},
                })
            user_content.append({"type": "text", "text": f"Support Example {idx} - Ground Truth Mask:"})
            user_content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{base64.b64encode(pil_to_png_bytes(s_mask)).decode()}"},
            })

        user_content.append({"type": "text", "text": "Query Image to segment:"})
        user_content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{base64.b64encode(pil_to_png_bytes(query_img)).decode()}"},
        })

        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "max_tokens": max_tokens,
            "temperature": 0.0,
        }
        if extra_payload:
            payload.update(extra_payload)

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": "medicl-bench/1.0",
        }
        t0 = time.time()
        resp = self._request_json(f"{self.base_url}/chat/completions", json.dumps(payload).encode("utf-8"), headers)
        latency = time.time() - t0
        msg = resp["choices"][0]["message"]
        text = msg.get("content") or ""
        usage = resp.get("usage") or {}
        return {
            "raw_text": text,
            "usage": usage,
            "cost_usd": 0.0,
            "latency_sec": round(latency, 3),
            "finish_reason": resp["choices"][0].get("finish_reason"),
        }
