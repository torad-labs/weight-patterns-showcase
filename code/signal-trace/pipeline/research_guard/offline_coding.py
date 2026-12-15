"""Stored verdicts only in historical replay. Unknown completions are never executed."""
import ast
import hashlib
import json
from pathlib import Path


def recorded_palindrome(response):
    key = hashlib.sha256(response.strip().encode()).hexdigest()
    receipts = json.loads(Path(__file__).with_name("coding_verdicts.json").read_text())
    if key not in receipts:
        raise ValueError("no supplied verdict for this response; ungraded")
    return dict(ok=receipts[key], expected="is_palindrome passes 4 tests",
                actual="stored verdict; code not executed")


# Explicit opt-in teaching fixture. Match the complete tree (including defaults,
# decorators, annotations and loop bodies), then evaluate the denoted search
# ourselves on bounded plain strings. No Python bytecode generated from answers.
_INDEX = """def first_unique_char(s):
    for i, c in enumerate(s):
        if s.count(c) == 1:
            return i
    return -1
"""
_CHAR = """def first_unique_char(s):
    for c in s:
        if s.count(c) == 1:
            return c
    return None
"""
_FORMS = {ast.dump(ast.parse(template)):index for index,template in enumerate((_INDEX,_CHAR))}


def first_unique_char(source, value):
    if (type(source) is not str or type(value) is not str or len(source)>1024
            or len(value)>4096 or "__" in source):
        raise ValueError("out of scope")
    try:
        form = _FORMS[ast.dump(ast.parse(source))]
    except (KeyError, SyntaxError, RecursionError) as exc:
        raise ValueError("not an allowed first_unique_char program") from exc
    for i,c in enumerate(value):
        if value.count(c) == 1:
            return c if form else i
    return None if form else -1
