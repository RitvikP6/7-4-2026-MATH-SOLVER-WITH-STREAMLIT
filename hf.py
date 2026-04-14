"""
Hugging Face provider.

`main.py` expects: from hf import generate_response

This implementation calls Hugging Face's Router Inference API:
https://router.huggingface.co/hf-inference/models/{model_id}

Environment variables:
- HF_API_TOKEN / HF_TOKEN / HUGGINGFACEHUB_API_TOKEN / HUGGINGFACE_API_KEY: required
- HF_MODEL_ID / HF_MODEL: model repo id (default: Qwen/Qwen2.5-7B-Instruct)
- HF_REQUEST_TIMEOUT_S: request timeout in seconds (default: 12)
- HF_MAX_RETRIES: retry count per model (default: 0)
"""

from __future__ import annotations

import json
import os
import re
import ssl
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Optional

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

def _load_dotenv_if_present() -> None:
    """
    Minimal `.env` loader (no external dependency).
    Only sets keys that aren't already present in the environment.
    """

    env_path = os.path.join(os.path.dirname(__file__), ".env")
    if not os.path.exists(env_path):
        return
    try:
        with open(env_path, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                if k.startswith("export "):
                    k = k[len("export ") :].strip()
                v = v.strip().strip("'").strip('"')
                if k and k not in os.environ:
                    os.environ[k] = v
    except OSError:
        # If the file is unreadable, just ignore it and rely on os.environ.
        return


_load_dotenv_if_present()


DEFAULT_MODEL_ID = os.getenv("HF_MODEL_ID") or os.getenv("HF_MODEL") or "Qwen/Qwen2.5-7B-Instruct"
FALLBACK_MODEL_IDS = [DEFAULT_MODEL_ID, "mistralai/Mistral-7B-Instruct-v0.3"]
DEFAULT_TIMEOUT_S = float(os.getenv("HF_REQUEST_TIMEOUT_S", "12"))
DEFAULT_MAX_RETRIES = int(os.getenv("HF_MAX_RETRIES", "0"))

# Hugging Face deprecated `api-inference.huggingface.co` in favor of the router host.
# Keep it configurable in case the user wants a different provider path or a custom gateway.
# Docs example: https://router.huggingface.co/hf-inference/models/<model_id>
HF_ROUTER_BASE = os.getenv("HF_ROUTER_BASE_URL") or "https://router.huggingface.co"
HF_PROVIDER_PATH = os.getenv("HF_PROVIDER_PATH") or "hf-inference"
TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)


def _get_hf_token() -> Optional[str]:
    token = (
        os.getenv("HF_API_TOKEN")
        or os.getenv("HF_TOKEN")
        or os.getenv("HUGGINGFACEHUB_API_TOKEN")
        or os.getenv("HUGGINGFACE_API_KEY")
        or os.getenv("HUGGING_FACE_HUB_TOKEN")
    )
    if token:
        token = token.strip()
    return token or None


def _is_placeholder_token(token: str) -> bool:
    t = token.strip().lower()
    return t in {"hf_...", "your_token_here", "paste_token_here", "token"} or "replace" in t


def _post_json(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout_s: float) -> Any:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={**headers, "Content-Type": "application/json"})
    # Some local Python installs (notably on macOS) can lack a usable CA bundle,
    # causing CERTIFICATE_VERIFY_FAILED for otherwise valid HTTPS endpoints.
    # Prefer certifi if available; otherwise fall back to the default context.
    ctx = ssl.create_default_context()
    try:
        import certifi  # type: ignore

        ctx = ssl.create_default_context(cafile=certifi.where())
    except Exception:
        pass

    with urllib.request.urlopen(req, timeout=timeout_s, context=ctx) as resp:
        raw = resp.read().decode("utf-8")
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Some proxy / gateway errors return HTML; surface a compact snippet.
        snippet = raw[:500].strip()
        raise RuntimeError(f"Hugging Face API returned non-JSON response (first 500 chars): {snippet}")


def _extract_problem(prompt: str) -> str:
    # main.py sends: "... Math Problem (Level): <problem>"
    m = re.search(r"Math Problem\s*\([^)]*\)\s*:\s*(.*)$", prompt, flags=re.IGNORECASE | re.DOTALL)
    if m and m.group(1).strip():
        return m.group(1).strip()
    return prompt.strip()


def _clean_expr(s: str) -> str:
    return (
        s.replace("−", "-")
        .replace("×", "*")
        .replace("÷", "/")
        .replace("’", "'")
        .replace("²", "^2")
        .replace("³", "^3")
        .replace('"', "")
        .replace("'", "")
        .strip()
    )


def _parse_math_expr(s: str):
    local_ctx = {
        "ln": sp.log,
        "log": sp.log,
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
        "sqrt": sp.sqrt,
        "pi": sp.pi,
        "e": sp.E,
    }
    return parse_expr(_clean_expr(s), transformations=TRANSFORMS, local_dict=local_ctx, evaluate=True)


def _normalize_problem_text(problem: str) -> str:
    # Make common natural-language prompts parser-safe, e.g. "what's derivative..."
    text = problem.replace("’", "'").strip()
    text = re.sub(r"(?<=\w)'(?=\w)", "", text)
    return text.strip(" \"'")


def _local_math_fallback(prompt: str, backend_error: str) -> str:
    problem = _normalize_problem_text(_extract_problem(prompt))
    lower = problem.lower().strip()

    try:
        solve_target = problem
        if re.search(r"\bsolve\b", lower):
            solve_target = re.sub(r"(?i)^.*?\bsolve\b", "", problem).strip(" :?.")

        if "=" in solve_target and (lower.startswith("solve") or re.search(r"[a-zA-Z]", solve_target)):
            lhs, rhs = solve_target.split("=", 1)
            eq = sp.Eq(_parse_math_expr(lhs), _parse_math_expr(rhs))
            symbols = sorted(eq.free_symbols, key=lambda s: s.name)

            if not symbols:
                verdict = bool(sp.simplify(eq.lhs - eq.rhs) == 0)
                final_answer = "Identity is true." if verdict else "Equation is false."
                steps = [
                    f"- Parsed equation: `{sp.pretty(eq)}`",
                    "- Compared left and right sides by symbolic simplification.",
                ]
                concepts = "Equation checking, symbolic simplification"
            else:
                target = symbols[0] if len(symbols) == 1 else symbols
                solutions = sp.solve(eq, target, dict=True)
                final_answer = ", ".join(str(s) for s in solutions) if solutions else "No symbolic solution found."
                steps = [
                    f"- Parsed equation: `{sp.pretty(eq)}`",
                    f"- Solved for `{target}` symbolically.",
                ]
                concepts = "Algebraic solving, symbolic manipulation"

        elif re.search(r"\b(derivative\s+of|differentiate)\b", lower):
            expr_text = re.sub(r"(?i)^.*?\b(?:derivative\s+of|differentiate)\b", "", problem).strip(" :?.")
            expr = _parse_math_expr(expr_text)
            symbols = sorted(expr.free_symbols, key=lambda s: s.name)
            var = symbols[0] if symbols else sp.Symbol("x")
            deriv = sp.diff(expr, var)
            final_answer = str(deriv)
            steps = [
                f"- Parsed expression: `{sp.pretty(expr)}`",
                f"- Differentiated with respect to `{var}`.",
            ]
            concepts = "Differentiation, chain/product rules"

        elif re.search(r"\b(integral\s+of|integrate)\b", lower):
            expr_text = re.sub(r"(?i)^.*?\b(?:integral\s+of|integrate)\b", "", problem).strip(" :?.")
            expr = _parse_math_expr(expr_text)
            symbols = sorted(expr.free_symbols, key=lambda s: s.name)
            var = symbols[0] if symbols else sp.Symbol("x")
            integral = sp.integrate(expr, var)
            final_answer = f"{integral} + C"
            steps = [
                f"- Parsed expression: `{sp.pretty(expr)}`",
                f"- Integrated with respect to `{var}`.",
            ]
            concepts = "Integration, antiderivatives"

        else:
            try:
                expr = _parse_math_expr(problem)
            except Exception:
                # Second pass for natural language, e.g. "simplify this: x^2 + 2x + 1"
                candidate = re.sub(r"(?i)^.*?\b(?:of|for|:)\b", "", problem).strip(" :?.")
                expr = _parse_math_expr(candidate if candidate else problem)
            simp = sp.simplify(expr)
            final_answer = str(simp)
            steps = [
                f"- Parsed expression: `{sp.pretty(expr)}`",
                "- Simplified symbolically.",
            ]
            concepts = "Expression simplification"

        return "\n".join(
            [
                f"Problem: {problem}",
                "Steps:",
                *steps,
                f"Final Answer: {final_answer}",
                f"Concepts used: {concepts}",
            ]
        )
    except Exception as local_error:
        # Keep useful output instead of hard-failing UI.
        return "\n".join(
            [
                f"Problem: {problem}",
                "Steps:",
                "- Could not parse this prompt in local symbolic mode.",
                "- Try writing the expression in explicit form, e.g. `solve x^2+5x+6=0` or `derivative of sin(x^2)+ln(x)`.",
                "Final Answer: Could not compute locally.",
                "Concepts used: Parsing, symbolic computation",
                "",
                f"Provider issue: {backend_error}",
                f"Local parser issue: {local_error}",
            ]
        )


def generate_response(
    prompt: str,
    *,
    temperature: float = 0.1,
    max_tokens: int = 1024,
    model_id: Optional[str] = None,
    token: Optional[str] = None,
    timeout_s: Optional[float] = None,
    retries: Optional[int] = None,
) -> str:
    """
    Generate a completion for `prompt` via the Hugging Face Inference API.

    `max_tokens` is treated as `max_new_tokens` on HF.
    """

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")

    # Keep remote failures responsive so UI doesn't look frozen when the network/provider is down.
    timeout_s = max(1.0, float(DEFAULT_TIMEOUT_S if timeout_s is None else timeout_s))
    retries = max(0, int(DEFAULT_MAX_RETRIES if retries is None else retries))

    auth_token = (token or _get_hf_token() or "").strip()
    if not auth_token or _is_placeholder_token(auth_token):
        return _local_math_fallback(
            prompt,
            "Missing or placeholder Hugging Face token. Configure HF_API_TOKEN to use remote LLM.",
        )

    headers: Dict[str, str] = {"User-Agent": "math-mastermind/1.0"}
    headers["Authorization"] = f"Bearer {auth_token}"

    payload: Dict[str, Any] = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": int(max_tokens),
            "temperature": float(temperature),
            "return_full_text": False,
        },
        "options": {"wait_for_model": True},
    }

    model_candidates = [m.strip() for m in ([model_id] if model_id else FALLBACK_MODEL_IDS) if m and m.strip()]
    # Preserve order while dropping duplicates.
    model_candidates = list(dict.fromkeys(model_candidates))

    last_err: Optional[Exception] = None
    for mid in model_candidates:
        url = f"{HF_ROUTER_BASE.rstrip('/')}/{HF_PROVIDER_PATH.strip('/')}/models/{mid}"
        for attempt in range(retries + 1):
            try:
                out = _post_json(url, payload, headers=headers, timeout_s=timeout_s)
                # Common shapes:
                # - [{"generated_text": "..."}]
                # - {"generated_text": "..."}
                # - {"error": "...", "estimated_time": ...}
                if isinstance(out, list) and out and isinstance(out[0], dict) and "generated_text" in out[0]:
                    return str(out[0]["generated_text"])
                if isinstance(out, dict) and "generated_text" in out:
                    return str(out["generated_text"])
                if isinstance(out, dict) and "error" in out:
                    err = str(out.get("error"))
                    est = out.get("estimated_time")
                    extra = f" (estimated_time={est}s)" if est is not None else ""
                    raise RuntimeError(f"Hugging Face Inference API error for {mid}: {err}{extra}")
                raise RuntimeError(f"Unexpected Hugging Face response format for {mid}: {out!r}")
            except urllib.error.HTTPError as e:
                body = ""
                try:
                    body = e.read().decode("utf-8", errors="replace")
                except Exception:
                    body = ""
                if e.code in (401, 403):
                    # Auth errors should immediately fall back.
                    return _local_math_fallback(
                        prompt,
                        f"Authentication failed (HTTP {e.code}) for model {mid}.",
                    )
                msg = f"HTTP {e.code} from Hugging Face for model {mid}."
                if body.strip():
                    trimmed = body[:500].strip()
                    if not trimmed.lower().startswith("<!doctype html"):
                        msg += f" Body: {trimmed}"
                last_err = RuntimeError(msg)
            except urllib.error.URLError as e:
                reason = getattr(e, "reason", None)
                # URLError usually means DNS/connectivity/SSL issues; retries across models
                # don't help and only make the app feel hung.
                return _local_math_fallback(
                    prompt,
                    f"Network error while contacting Hugging Face: {reason or e}.",
                )
            except TimeoutError as e:
                return _local_math_fallback(
                    prompt,
                    f"Hugging Face request timed out after {timeout_s:.1f}s: {e}",
                )
            except RuntimeError as e:
                last_err = e

            if attempt < retries:
                time.sleep(1.25 * (attempt + 1))

    return _local_math_fallback(prompt, str(last_err or "Unknown provider error"))
