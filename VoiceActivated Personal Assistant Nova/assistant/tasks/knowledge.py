"""Knowledge, safe calculator, unit conversions, currency exchange, and Wikipedia lookup."""

from __future__ import annotations

import ast
import math
import operator
import re
from urllib.parse import quote

import requests


class KnowledgeError(RuntimeError):
    """Raised when a knowledge, conversion, or math lookup fails."""


_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log10,
    "ln": math.log,
}

_SAFE_CONSTANTS = {
    "pi": math.pi,
    "e": math.e,
}


def _eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in _SAFE_CONSTANTS:
        return _SAFE_CONSTANTS[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left = _eval_ast(node.left)
        right = _eval_ast(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent too large.")
        return float(_BINARY_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_eval_ast(node.operand)))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _SAFE_FUNCS.get(node.func.id)
        if fn is None or len(node.args) != 1 or node.keywords:
            raise ValueError("Unsupported function call.")
        return float(fn(_eval_ast(node.args[0])))
    raise ValueError("Unsupported math expression.")


def evaluate_math(raw_expr: str) -> str:
    """Safely evaluate natural-language or symbolic math expressions."""
    expr = raw_expr.lower().strip()
    pct_match = re.search(
        r"(?P<pct>\d+(?:\.\d+)?)\s*(?:%|percent)\s+of\s+(?P<base>\d+(?:\.\d+)?)",
        expr,
    )
    if pct_match:
        pct = float(pct_match.group("pct"))
        base = float(pct_match.group("base"))
        result = (pct / 100.0) * base
        return f"{pct:g} percent of {base:g} is {_format_number(result)}."

    # Normalize spoken math phrases into Python arithmetic
    normalized = re.sub(
        r"^(?:what(?:'s|\s+is)|calculate|compute|evaluate|solve)\s+",
        "",
        expr,
    )
    normalized = normalized.rstrip("?!. ")
    replacements = [
        (r"\bsquare\s+root\s+of\s+([0-9.]+)", r"sqrt(\1)"),
        (r"\bmultiplied\s+by\b|\btimes\b|\bx\b", "*"),
        (r"\bdivided\s+by\b|\bover\b", "/"),
        (r"\bplus\b", "+"),
        (r"\bminus\b", "-"),
        (r"\bto\s+the\s+power\s+of\b|\bpower\b|\^", "**"),
        (r"\bmodulo\b|\bmod\b", "%"),
    ]
    for pattern, repl in replacements:
        normalized = re.sub(pattern, repl, normalized)

    try:
        tree = ast.parse(normalized, mode="eval")
        value = _eval_ast(tree)
    except ZeroDivisionError as exc:
        raise KnowledgeError("Cannot divide by zero.") from exc
    except Exception as exc:
        raise KnowledgeError(f"Could not evaluate math expression '{raw_expr}'.") from exc

    return f"The answer is {_format_number(value)}."


def _format_number(val: float) -> str:
    if val.is_integer():
        return str(int(val))
    return f"{val:.4f}".rstrip("0").rstrip(".")


# Unit conversion factors relative to base unit per category
_UNIT_CATEGORIES: dict[str, tuple[str, dict[str, float]]] = {
    "length": (
        "meter",
        {
            "m": 1.0,
            "meter": 1.0,
            "meters": 1.0,
            "km": 1000.0,
            "kilometer": 1000.0,
            "kilometers": 1000.0,
            "cm": 0.01,
            "centimeter": 0.01,
            "centimeters": 0.01,
            "mm": 0.001,
            "millimeter": 0.001,
            "millimeters": 0.001,
            "mi": 1609.344,
            "mile": 1609.344,
            "miles": 1609.344,
            "yd": 0.9144,
            "yard": 0.9144,
            "yards": 0.9144,
            "ft": 0.3048,
            "foot": 0.3048,
            "feet": 0.3048,
            "in": 0.0254,
            "inch": 0.0254,
            "inches": 0.0254,
        },
    ),
    "mass": (
        "kilogram",
        {
            "kg": 1.0,
            "kilogram": 1.0,
            "kilograms": 1.0,
            "g": 0.001,
            "gram": 0.001,
            "grams": 0.001,
            "lb": 0.45359237,
            "lbs": 0.45359237,
            "pound": 0.45359237,
            "pounds": 0.45359237,
            "oz": 0.0283495231,
            "ounce": 0.0283495231,
            "ounces": 0.0283495231,
        },
    ),
    "volume": (
        "liter",
        {
            "l": 1.0,
            "liter": 1.0,
            "liters": 1.0,
            "ml": 0.001,
            "milliliter": 0.001,
            "milliliters": 0.001,
            "gal": 3.785411784,
            "gallon": 3.785411784,
            "gallons": 3.785411784,
            "cup": 0.2365882365,
            "cups": 0.2365882365,
        },
    ),
    "speed": (
        "mps",
        {
            "mps": 1.0,
            "kph": 1.0 / 3.6,
            "kmh": 1.0 / 3.6,
            "km/h": 1.0 / 3.6,
            "mph": 0.44704,
        },
    ),
    "data": (
        "byte",
        {
            "b": 1.0,
            "byte": 1.0,
            "bytes": 1.0,
            "kb": 1024.0,
            "mb": 1024.0**2,
            "gb": 1024.0**3,
            "tb": 1024.0**4,
        },
    ),
}

_TEMP_ALIASES = {
    "c": "celsius",
    "celsius": "celsius",
    "f": "fahrenheit",
    "fahrenheit": "fahrenheit",
    "k": "kelvin",
    "kelvin": "kelvin",
}

_CURRENCY_ALIASES = {
    "dollar": "USD",
    "dollars": "USD",
    "usd": "USD",
    "euro": "EUR",
    "euros": "EUR",
    "eur": "EUR",
    "pound": "GBP",
    "pounds": "GBP",
    "gbp": "GBP",
    "yen": "JPY",
    "jpy": "JPY",
    "rupee": "INR",
    "rupees": "INR",
    "inr": "INR",
    "cad": "CAD",
    "aud": "AUD",
    "chf": "CHF",
    "cny": "CNY",
}


class KnowledgeService:
    """Provides offline unit conversions, live currency exchange, and Wikipedia summaries."""

    FRANKFURTER_URL = "https://api.frankfurter.app/latest"
    WIKIPEDIA_SUMMARY_URL = "https://en.wikipedia.org/api/rest_v1/page/summary/{title}"

    def __init__(
        self,
        timeout: float = 10.0,
        session: requests.Session | None = None,
    ) -> None:
        self.timeout = timeout
        self.session = session or requests.Session()

    def convert(self, amount: float, from_unit: str, to_unit: str) -> str:
        """Convert between physical units, temperatures, or currencies."""
        src = from_unit.strip().lower()
        dst = to_unit.strip().lower()

        # 1. Temperature
        if src in _TEMP_ALIASES and dst in _TEMP_ALIASES:
            s_unit = _TEMP_ALIASES[src]
            d_unit = _TEMP_ALIASES[dst]
            celsius = (
                amount
                if s_unit == "celsius"
                else ((amount - 32.0) * 5.0 / 9.0 if s_unit == "fahrenheit" else amount - 273.15)
            )
            result = (
                celsius
                if d_unit == "celsius"
                else (celsius * 9.0 / 5.0 + 32.0 if d_unit == "fahrenheit" else celsius + 273.15)
            )
            return f"{_format_number(amount)} degrees {s_unit} is {_format_number(result)} degrees {d_unit}."

        # 2. Physical units
        for _, units in _UNIT_CATEGORIES.values():
            if src in units and dst in units:
                base_val = amount * units[src]
                result = base_val / units[dst]
                return f"{_format_number(amount)} {from_unit} is {_format_number(result)} {to_unit}."

        # 3. Currencies (check currency aliases or 3-letter ISO codes)
        src_curr = _CURRENCY_ALIASES.get(src, src.upper() if len(src) == 3 and src.isalpha() else "")
        dst_curr = _CURRENCY_ALIASES.get(dst, dst.upper() if len(dst) == 3 and dst.isalpha() else "")
        if src_curr and dst_curr:
            return self._convert_currency(amount, src_curr, dst_curr)

        raise KnowledgeError(f"I don't know how to convert from '{from_unit}' to '{to_unit}'.")

    def _convert_currency(self, amount: float, src: str, dst: str) -> str:
        if src == dst:
            return f"{_format_number(amount)} {src} is {_format_number(amount)} {dst}."
        try:
            resp = self.session.get(
                self.FRANKFURTER_URL,
                params={"amount": amount, "from": src, "to": dst},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException as exc:
            raise KnowledgeError(f"Currency conversion failed: {exc}") from exc

        rates = data.get("rates") or {}
        if dst not in rates:
            raise KnowledgeError(f"Currency rate for {src} to {dst} is unavailable.")
        converted = float(rates[dst])
        return f"{_format_number(amount)} {src} is approximately {_format_number(converted)} {dst}."

    def lookup_wikipedia(self, topic: str) -> str:
        """Fetch a concise Wikipedia summary for a topic."""
        clean = topic.strip().rstrip("?!. ")
        if not clean:
            raise KnowledgeError("Please specify a topic to look up.")

        url = self.WIKIPEDIA_SUMMARY_URL.format(title=quote(clean.replace(" ", "_")))
        try:
            resp = self.session.get(
                url,
                headers={"User-Agent": "VoicePersonalAssistant/1.0"},
                timeout=self.timeout,
            )
            if resp.status_code == 404:
                raise KnowledgeError(f"I couldn't find a Wikipedia summary for '{clean}'.")
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException as exc:
            raise KnowledgeError(f"Wikipedia lookup failed: {exc}") from exc

        extract = str(data.get("extract") or "").strip()
        if not extract:
            raise KnowledgeError(f"No summary text was found for '{clean}'.")

        # Keep spoken answers concise: first 2 sentences.
        sentences = re.split(r"(?<=[.!?])\s+", extract)
        return " ".join(sentences[:2])
