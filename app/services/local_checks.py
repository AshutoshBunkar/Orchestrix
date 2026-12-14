"""Independently solve a narrow set of closed questions, without running user code."""
import operator
import re

NUMBER = r"(-?[0-9]{1,9})"
LIST = r"(-?[0-9]{1,9}(?:,\s*-?[0-9]{1,9}){0,99})"
OPS = {"plus": operator.add, "+": operator.add, "minus": operator.sub,
       "-": operator.sub, "times": operator.mul, "*": operator.mul, "×": operator.mul}


def solve(prompt):
    if not prompt or len(prompt) > 1500:
        return None
    text = " ".join(prompt.split())
    match = re.fullmatch(r"(?:what is |calculate |compute )?" + NUMBER +
                         r"\s*(plus|minus|times|[+*×-])\s*" + NUMBER +
                         r"[?.]?(?: (?:give just the integer|answer with only the number)\.?)?", text, re.I)
    if match:
        left, op, right = match.groups()
        return str(OPS[op.lower()](int(left), int(right)))
    match = re.fullmatch(r"Sort " + LIST + r" in (ascending|descending) numeric order\. Use commas and no spaces\.", text, re.I)
    if match:
        numbers = sorted(map(int, match[1].split(",")), reverse=match[2].lower()=="descending")
        return ",".join(map(str, numbers))
    match = re.fullmatch(r"In Python, what does len\(set\(\[" + LIST +
                         r"\]\)\) return\? Give just the integer\.", text)
    if match and not re.search(r"\b0[0-9]", match[1]):
        return str(len(set(map(int, match[1].split(",")))))
    match = re.fullmatch(r"How many undirected edges are in a complete graph with ([0-9]{1,9}) vertices\?"
                         r"(?: Give just the integer\.)?", text, re.I)
    if match:
        n = int(match[1])
        return str(n * (n-1) // 2)
    return None
