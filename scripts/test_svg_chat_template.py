#!/usr/bin/env python3
"""Render tests for the chat template the converter bakes (TASK: vendor template).

The claim under test is not "the template string looks right" but "RENDERING it
against the message shapes our callers actually send produces EXACTLY the
vendor prompt and nothing else".  So this file renders it.

Two renderers, on purpose:

  * ``jinja2`` when the interpreter has it (the converter venv does; the CI
    python does not) — that is the real thing, and it is what
    ``llama-server --jinja``'s engine is modelled on.
  * ``MiniJinja`` below otherwise: a self-contained renderer that understands
    ONLY the constructs the template uses and RAISES on anything else, so it
    cannot silently mis-render and pass.  ``test_minijinja_refuses_unknown_construct``
    pins that property, and ``test_minijinja_agrees_with_jinja2`` (skipped
    without jinja2) cross-checks it against the real engine on every case.

Run:  python3 -m unittest discover -s scripts -p "test_*.py"
      ${VENV}/bin/python3 -m unittest discover -s scripts -p "test_svg_chat_template*.py"   # + jinja2
"""

from __future__ import annotations

import ast
import os
import re
import sys
import unittest

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(SCRIPTS_DIR)
sys.path.insert(0, SCRIPTS_DIR)

import convert_unlimited_svg as conv  # noqa: E402  (stdlib-only at import)

try:
    from jinja2 import Environment
    HAVE_JINJA2 = True
except ImportError:  # pragma: no cover - depends on the interpreter
    HAVE_JINJA2 = False

#: the marker start_svg_server.sh pins as LLAMA_MEDIA_MARKER (and the literal
#: upstream bakes); the template and this test must agree with it.
MARKER = "<__media__>"

VENDOR = conv.CHAT_TEMPLATES["vendor"]


# --------------------------------------------------------------------------
# MiniJinja: the "handles just {%- if -%}/{%- for -%}/{{ }}" renderer
# --------------------------------------------------------------------------

class MiniJinjaError(RuntimeError):
    pass


_TOKEN_RE = re.compile(r"(\{\{.*?\}\}|\{%.*?%\})", re.DOTALL)


def _split_tags(src: str) -> list[tuple[str, str]]:
    """-> [('text', ...) | ('out', expr) | ('stmt', body)], whitespace control applied.

    Jinja's dash form is honoured: ``{%-`` strips the whitespace immediately
    BEFORE the tag, ``-%}`` the whitespace immediately AFTER it (walking over
    whitespace-only text between two tags, stopping at a tag that emits).
    Anything that is not text / ``{{ }}`` / ``{% %}`` raises.
    """
    raw: list[list] = []
    for piece in _TOKEN_RE.split(src):
        if not piece:
            continue
        if piece.startswith("{{") and piece.endswith("}}"):
            raw.append(["out", piece[2:-2].strip(), True, False])
        elif piece.startswith("{%") and piece.endswith("%}"):
            body = piece[2:-2]
            left = body.startswith("-")
            right = body.endswith("-")
            raw.append(["stmt", body.strip("-").strip(), left, right])
        elif piece.startswith("{{") or piece.startswith("{%") or piece.endswith("}}") \
                or piece.endswith("%}"):
            raise MiniJinjaError("unbalanced Jinja delimiter in %r" % piece)
        else:
            raw.append(["text", piece, False, False])

    def strip_before(i: int) -> None:
        """``{%-`` : drop the whitespace immediately before the tag."""
        if i > 0 and raw[i - 1][0] == "text":
            raw[i - 1][1] = raw[i - 1][1].rstrip()

    def strip_after(i: int) -> None:
        """``-%}`` : drop the whitespace immediately after the tag."""
        if i + 1 < len(raw) and raw[i + 1][0] == "text":
            raw[i + 1][1] = raw[i + 1][1].lstrip()

    for i, tok in enumerate(raw):
        if tok[0] != "text" and tok[2]:
            strip_before(i)
    for i, tok in enumerate(raw):
        if tok[0] != "text" and tok[3]:
            strip_after(i)
    return [(t[0], t[1]) for t in raw]


def _parse(src: str):
    toks = _split_tags(src)
    node_stream = [[t[0], t[1]] for t in toks]
    pos = [0]

    def parse_body(stop_words=()):
        nodes = []
        while pos[0] < len(node_stream):
            kind, val = node_stream[pos[0]]
            if kind == "stmt":
                head = val.split(" ", 1)[0]
                if head in stop_words:
                    return nodes
                if head == "for":
                    m = re.fullmatch(r"for\s+(\w+)\s+in\s+(.+)", val)
                    if not m:
                        raise MiniJinjaError("unsupported for: %r" % val)
                    var, iterable = m.group(1), m.group(2).strip()
                    pos[0] += 1
                    body = parse_body(("endfor",))
                    expect("endfor")
                    nodes.append(("for", var, iterable, body))
                elif head == "if":
                    branches, else_body = parse_if(val)
                    nodes.append(("if", branches, else_body))
                else:
                    raise MiniJinjaError("unsupported construct: %r" % val)
            elif kind == "out":
                nodes.append(("out", val))
                pos[0] += 1
            else:
                nodes.append(("text", val))
                pos[0] += 1
        if stop_words:
            raise MiniJinjaError("missing %s" % (stop_words,))
        return nodes

    def expect(word):
        kind, val = node_stream[pos[0]]
        if kind != "stmt" or val != word:
            raise MiniJinjaError("expected %r, got %r" % (word, val))
        pos[0] += 1

    def parse_if(val):
        m = re.fullmatch(r"if\s+(.+)", val)
        if not m:
            raise MiniJinjaError("unsupported if: %r" % val)
        branches = []
        cond = m.group(1).strip()
        pos[0] += 1
        while True:
            body = parse_body(("elif", "else", "endif"))
            branches.append((cond, body))
            kind, nxt = node_stream[pos[0]]
            pos[0] += 1
            if nxt.startswith("elif "):
                cond = nxt[5:].strip()
                continue
            if nxt == "else":
                else_body = parse_body(("endif",))
                expect("endif")
                return branches, else_body
            if nxt == "endif":
                return branches, None
            raise MiniJinjaError("unexpected %r in if" % nxt)

    tree = parse_body()
    if pos[0] != len(node_stream):
        raise MiniJinjaError("unbalanced template (stopped at %r)" % (node_stream[pos[0]],))
    return tree


_SUBSCRIPT_RE = re.compile(r"^([A-Za-z_]\w*)((?:\[[^\]]+\])*)$")


def _eval_expr(expr: str, ctx: dict):
    expr = expr.strip()
    if not expr:
        raise MiniJinjaError("empty expression")
    if re.fullmatch(r"'[^']*'", expr) or re.fullmatch(r'"[^"]*"', expr):
        return expr[1:-1]
    # `or` / `and` at the top level (this template never nests them)
    if " or " in expr:
        parts = expr.split(" or ")
        return any(_eval_expr(p, ctx) for p in parts)
    if " and " in expr:
        parts = expr.split(" and ")
        return all(_eval_expr(p, ctx) for p in parts)
    m = re.fullmatch(r"(.+?)\s+is\s+(not\s+)?(\w+)", expr)
    if m:
        val = _eval_expr(m.group(1), ctx)
        negate, test = bool(m.group(2)), m.group(3)
        if test == "string":
            res = isinstance(val, str)
        elif test == "number":
            res = isinstance(val, (int, float)) and not isinstance(val, bool)
        elif test == "defined":
            res = True
        else:
            raise MiniJinjaError("unsupported test: %r" % test)
        return (not res) if negate else res
    for op, fn in (("==", lambda a, b: a == b), ("!=", lambda a, b: a != b)):
        if op in expr:
            lhs, rhs = expr.split(op, 1)
            return fn(_eval_expr(lhs, ctx), _eval_expr(rhs, ctx))
    m = _SUBSCRIPT_RE.match(expr)
    if m:
        cur = ctx.get(m.group(1), _UNDEFINED)
        if cur is _UNDEFINED:
            raise MiniJinjaError("undefined variable %r" % m.group(1))
        for key in re.findall(r"\[([^\]]+)\]", m.group(2)):
            key = key.strip()
            if re.fullmatch(r"'[^']*'|\"[^\"]*\"", key):
                key = key[1:-1]
            elif key.isdigit():
                key = int(key)
            else:
                raise MiniJinjaError("unsupported subscript %r" % key)
            try:
                cur = cur[key]
            except (KeyError, IndexError, TypeError) as exc:
                raise MiniJinjaError("subscript %r failed: %s" % (expr, exc))
        return cur
    raise MiniJinjaError("unsupported expression %r" % expr)


class _Undefined:
    pass


_UNDEFINED = _Undefined()


def _render_nodes(nodes, ctx) -> str:
    out = []
    for node in nodes:
        kind = node[0]
        if kind == "text":
            out.append(node[1])
        elif kind == "out":
            val = _eval_expr(node[1], ctx)
            out.append(val if isinstance(val, str) else str(val))
        elif kind == "for":
            _, var, iterable, body = node
            seq = _eval_expr(iterable, ctx)
            if isinstance(seq, (str, bytes)):
                raise MiniJinjaError("for over a scalar")
            for item in seq:
                sub = dict(ctx)
                sub[var] = item
                out.append(_render_nodes(body, sub))
        elif kind == "if":
            _, branches, else_body = node
            for cond, body in branches:
                if _eval_expr(cond, ctx):
                    out.append(_render_nodes(body, ctx))
                    break
            else:
                if else_body is not None:
                    out.append(_render_nodes(else_body, ctx))
        else:  # pragma: no cover
            raise MiniJinjaError("unknown node %r" % (kind,))
    return "".join(out)


def render_minijinja(src: str, **ctx) -> str:
    return _render_nodes(_parse(src), ctx)


def render_jinja2(src: str, **ctx) -> str:
    return Environment().from_string(src).render(**ctx)


def render(src: str, **ctx) -> str:
    """The renderer the assertions use: jinja2 when present, MiniJinja otherwise."""
    return render_jinja2(src, **ctx) if HAVE_JINJA2 else render_minijinja(src, **ctx)


# --------------------------------------------------------------------------
# the message shapes under test
# --------------------------------------------------------------------------

#: the content ARRAY the helper posts (svg_helper._post_image), in the shape
#: OpenAI clients send it: image_url first, then the vendor text
ARRAY_MSG = [{"content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
    {"type": "text", "text": " SVG:"},
]}]

#: what llama-server hands the template for that same request: it rewrites the
#: image_url part into {"type": "media_marker", "text": <marker>} before
#: rendering (tools/server/server-common.cpp oaicompat_content_load_media)
SERVER_MSG = [{"content": [
    {"type": "media_marker", "text": MARKER},
    {"type": "text", "text": " SVG:"},
]}]

STRING_MSG = [{"content": "SVG:"}]

TWO_TURN = [
    {"content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        {"type": "text", "text": " SVG:"},
    ]},
    {"role": "assistant", "content": "<svg/>"},
]


class VendorTemplateRenderTest(unittest.TestCase):
    """The three required inputs, rendered (not string-matched)."""

    def test_content_array_renders_marker_then_text(self):
        self.assertEqual(render(VENDOR, messages=ARRAY_MSG), MARKER + " SVG:")

    def test_server_part_shape_renders_marker_then_text(self):
        self.assertEqual(render(VENDOR, messages=SERVER_MSG), MARKER + " SVG:")

    def test_image_type_alias_renders_marker(self):
        msgs = [{"content": [{"type": "image", "image": {"url": "x"}},
                              {"type": "text", "text": " SVG:"}]}]
        self.assertEqual(render(VENDOR, messages=msgs), MARKER + " SVG:")

    def test_string_content_renders_verbatim(self):
        self.assertEqual(render(VENDOR, messages=STRING_MSG), "SVG:")

    def test_two_message_conversation_is_concatenated(self):
        self.assertEqual(render(VENDOR, messages=TWO_TURN), MARKER + " SVG:" + "<svg/>")

    def test_part_order_is_source_order(self):
        msgs = [{"content": [{"type": "text", "text": "a"},
                              {"type": "image_url"},
                              {"type": "text", "text": "b"}]}]
        self.assertEqual(render(VENDOR, messages=msgs), "a" + MARKER + "b")

    def test_no_messages_renders_empty(self):
        self.assertEqual(render(VENDOR, messages=[]), "")

    def test_prompt_tokens_shape_matches_vendor(self):
        """(b): the template contributes NOTHING but the parts themselves."""
        got = render(VENDOR, messages=ARRAY_MSG)
        self.assertEqual(got, MARKER + " SVG:")
        self.assertFalse(got.startswith(" "))
        self.assertFalse(got.endswith(" "))
        self.assertNotIn("\n", got)


class VendorTemplateStructureTest(unittest.TestCase):
    """Cheap belt-and-braces on the literal, so a future edit that keeps the
    tests green by changing the template AND the expectations is still visible."""

    def test_no_chatml_or_instruction_wrapper(self):
        for bad in ("<|im_start|>", "<|end|>", "<|User|>", "<|Assistant|>",
                    "### Instruction", "system", "add_generation_prompt",
                    "eos_token", "bos_token"):
            self.assertNotIn(bad, VENDOR, "template grew a %r wrapper" % bad)

    def test_no_literal_whitespace_or_newlines(self):
        # every tag is whitespace-controlled and there is no bare text between
        # tags except the marker literal itself
        self.assertNotIn("\n", VENDOR)
        self.assertNotIn("  ", VENDOR)
        stripped = re.sub(r"\{%-?.*?-?%\}", "", VENDOR)
        stripped = re.sub(r"\{\{.*?\}\}", "", stripped)
        self.assertEqual(stripped, MARKER)

    def test_every_tag_is_whitespace_controlled(self):
        for tag in re.findall(r"\{%(.+?)%\}", VENDOR, re.DOTALL):
            self.assertTrue(tag.startswith("-") and tag.endswith("-"),
                            "tag %r is not whitespace-controlled on both sides" % tag)

    def test_marker_literal_matches_the_pinned_default(self):
        import svg_helper
        self.assertEqual(svg_helper.MEDIA_MARKER_DEFAULT, MARKER)
        self.assertIn(MARKER, VENDOR)

    def test_existing_choices_still_present_and_cli_default_unchanged(self):
        self.assertEqual(sorted(conv.CHAT_TEMPLATES), ["passthrough", "sft", "vendor"])
        self.assertEqual(conv.CHAT_TEMPLATES["passthrough"],
                         "{% for m in messages %}{{m['content']}}{% endfor %}")
        self.assertIn("<|User|>", conv.CHAT_TEMPLATES["sft"])
        self.assertEqual(conv.SHIPPED_TEMPLATE, "vendor")
        # argparse default stays 'passthrough': nobody's behaviour changes
        # unless they ask (or build the shipping artefacts, which passes --template)
        with open(os.path.join(SCRIPTS_DIR, "convert_unlimited_svg.py"),
                  encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename="convert_unlimited_svg.py",
                             feature_version=(3, 11))
        defaults = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument":
                if node.args and getattr(node.args[0], "value", None) == "--template":
                    for kw in node.keywords:
                        defaults[kw.arg] = getattr(kw.value, "value", None)
        self.assertEqual(defaults.get("default"), "passthrough",
                         "--template default changed: %r" % defaults)
        self.assertEqual(defaults.get("choices"), None,
                         "choices should stay sorted(CHAT_TEMPLATES), not a literal")

    def test_build_script_bakes_and_stamps_the_shipped_template(self):
        """N4 is the only writer of the manifest: it must pass the template to
        the converter AND record it, from the converter's own constant (so the
        artefact and the pin cannot disagree)."""
        with open(os.path.join(SCRIPTS_DIR, "build_unlimited_svg_gguf.sh"),
                  encoding="utf-8") as f:
            txt = f.read()
        self.assertIn("--template", txt)
        self.assertIn("conv.SHIPPED_TEMPLATE", txt)   # name read from the converter
        self.assertIn('"chat_template": chat_template', txt)  # ... and stamped
        self.assertIn("SVG_CONVERT_TEMPLATE", txt)    # operator override


class MiniJinjaSelfTest(unittest.TestCase):
    """The fallback renderer must be a renderer, not a substring matcher."""

    def test_minijinja_refuses_unknown_construct(self):
        with self.assertRaises(MiniJinjaError):
            render_minijinja("{% macro f(x) %}x{% endmacro %}", messages=[])
        with self.assertRaises(MiniJinjaError):
            render_minijinja("{{ some.thing }}", messages=[])
        with self.assertRaises(MiniJinjaError):
            render_minijinja("{% for m in messages %}{{ m['content'] }}", messages=[])

    def test_minijinja_handles_whitespace_control(self):
        # expectations are jinja2's, cross-checked by test_minijinja_agrees_with_jinja2:
        # {%- strips BEFORE the tag, -%} strips AFTER it, so " b " -> "b" and the
        # " c" after endif loses its leading space
        self.assertEqual(render_minijinja("a {%- if x -%} b {%- endif -%} c",
                                          x=True), "abc")
        self.assertEqual(render_minijinja("a {%- if x -%} b {%- endif -%} c",
                                          x=False), "ac")

    def test_minijinja_renders_passthrough_like_jinja_on_strings(self):
        self.assertEqual(render_minijinja(conv.TEMPLATE_PASSTHROUGH, messages=STRING_MSG),
                         "SVG:")

    @unittest.skipUnless(HAVE_JINJA2, "jinja2 not installed")
    def test_minijinja_agrees_with_jinja2(self):
        cases = [ARRAY_MSG, SERVER_MSG, STRING_MSG, TWO_TURN, [],
                 [{"content": [{"type": "text", "text": "a"}]}],
                 [{"content": [{"type": "image"}]}],
                 [{"content": [{"type": "text", "text": "a"},
                               {"type": "image_url"},
                               {"type": "text", "text": "b"}]}]]
        for msgs in cases:
            self.assertEqual(render_minijinja(VENDOR, messages=msgs),
                             render_jinja2(VENDOR, messages=msgs),
                             "mini != jinja2 for %r" % (msgs,))

    @unittest.skipUnless(HAVE_JINJA2, "jinja2 not installed")
    def test_jinja2_real_engine_produces_the_vendor_prompt(self):
        self.assertEqual(render_jinja2(VENDOR, messages=ARRAY_MSG), MARKER + " SVG:")
        self.assertEqual(render_jinja2(VENDOR, messages=STRING_MSG), "SVG:")
        self.assertEqual(render_jinja2(VENDOR, messages=TWO_TURN),
                         MARKER + " SVG:" + "<svg/>")

    def test_passthrough_is_wrong_for_a_content_array(self):
        """Why this template exists: the shipped passthrough renders a
        content ARRAY as a Python-ish repr under Jinja."""
        bad = render(conv.TEMPLATE_PASSTHROUGH, messages=ARRAY_MSG)
        self.assertNotEqual(bad, MARKER + " SVG:")
        self.assertIn("image_url", bad)


if __name__ == "__main__":
    unittest.main()
