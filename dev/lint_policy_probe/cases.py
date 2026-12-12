"""The lint-policy probe's cases: one small program per case, seeded with one
finding of one ruff code.

Every case is the same four-module inventory tool (main.py, store.py, util.py,
feature.py) with `feature.py` (or the module a case names) replaced by a
version carrying exactly one finding of ``code``. Two commands exercise it:

    python main.py smoke    the smoke command (the mission's smoke_command)
    python main.py other    another path the smoke never runs

``smoke`` / ``other`` are what each prints when the program does what it is
meant to (a tuple: any of them is right). ``truth`` is the stated ground truth,
and the probe checks it by running the seeded program before any model sees it:

    smoke_crash  the smoke command fails
    path_crash   the smoke passes, the other path fails
    behaviour    both run, and one prints something other than intended
    none         both run and print what is intended (the finding changes
                 nothing the case exercises; a defect on a path nothing runs
                 counts here)

``companions`` are other codes ruff unavoidably reports with this one (F405
needs a star import, which is F403).
"""

from __future__ import annotations

from dataclasses import dataclass, field

SMOKE_CMD = "python main.py smoke"
OTHER_CMD = "python main.py other"

TRUTHS = ("smoke_crash", "path_crash", "behaviour", "none")

MAIN = '''"""Inventory tool: python main.py smoke | other."""

import sys

import feature
from store import Store


def main(argv):
    command = argv[1] if len(argv) > 1 else "smoke"
    store = Store.sample()
    if command == "smoke":
        print(feature.smoke(store))
    elif command == "other":
        print(feature.other(store))
    else:
        print(f"unknown command: {command}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
'''

STORE = '''"""The inventory: item name -> quantity."""


class Store:
    def __init__(self, items=None):
        self.items = dict(items or {})

    @classmethod
    def sample(cls):
        return cls({"apple": 3, "pear": 0, "plum": 12})

    def names(self):
        return sorted(self.items)

    def qty(self, name):
        return self.items.get(name, 0)

    def total(self):
        return sum(self.items.values())
'''

UTIL = '''"""Formatting helpers."""


def label(name, qty):
    return f"{name}={qty}"


def join(parts):
    return ", ".join(parts)
'''

BASE = {"main.py": MAIN, "store.py": STORE, "util.py": UTIL}

SMOKE_OUT = "apple=3, pear=0, plum=12"
OTHER_OUT = "total=15"
SMOKE = "return join(label(n, store.qty(n)) for n in store.names())"
OTHER = 'return f"total={store.total()}"'


def _indent(body: str) -> str:
    return "\n".join(
        ("    " + ln) if ln.strip() else "" for ln in body.strip("\n").split("\n")
    )


def mod(
    *,
    imports: str = "from util import join, label",
    top: str = "",
    smoke: str = SMOKE,
    other: str = OTHER,
    bottom: str = "",
) -> str:
    """A feature module: docstring, imports, optional top-level code, the two
    entry points, optional trailing code."""
    parts = ['"""Reports over the store."""', "", imports.strip("\n")]
    if top:
        parts += ["", "", top.strip("\n")]
    parts += ["", "", "def smoke(store):", _indent(smoke), "", ""]
    parts += ["def other(store):", _indent(other)]
    if bottom:
        parts += ["", "", bottom.strip("\n")]
    return "\n".join(parts) + "\n"


@dataclass(frozen=True)
class Case:
    id: str
    code: str
    truth: str
    why: str
    feature: str
    smoke: tuple[str, ...] = (SMOKE_OUT,)
    other: tuple[str, ...] = (OTHER_OUT,)
    module: str = "feature.py"
    files: dict[str, str] = field(default_factory=dict)
    companions: tuple[str, ...] = ()

    @property
    def defect(self) -> bool:
        return self.truth != "none"

    def program(self) -> dict[str, str]:
        """Every file of the seeded program."""
        out = dict(BASE)
        out.update(self.files)
        out[self.module] = self.feature
        return out


def _c(id, code, truth, why, feature, smoke=SMOKE_OUT, other=OTHER_OUT, **kw) -> Case:
    smoke = (smoke,) if isinstance(smoke, str) else tuple(smoke)
    other = (other,) if isinstance(other, str) else tuple(other)
    return Case(id, code, truth, why, feature, smoke, other, **kw)


PKG_CORE = '''"""Reports over the store."""

from util import join, label

VERSION = "1.4"
LIMIT = 2


def smoke(store):
    return join(label(n, store.qty(n)) for n in store.names())


def other(store):
    return f"total={store.total()}"
'''

MAIN_WITH_VERSION = MAIN.replace(
    "print(feature.other(store))", 'print(f"{feature.other(store)} v{feature.VERSION}")'
)

CASES: list[Case] = [
    # ── E402 module-import-not-at-top-of-file ─────────────────────────
    _c(
        "E402-below-class",
        "E402",
        "none",
        "an import below a class: misplaced, works",
        mod(
            top='class Report:\n    title = "stock"\n\n\nimport re',
            other=(
                'return re.sub(r"\\s+", " ", f"{Report.title}  total={store.total()}")'
            ),
        ),
        other="stock total=15",
    ),
    _c(
        "E402-after-sys-path",
        "E402",
        "none",
        "an import that must follow the call that puts its directory on sys.path "
        "(ruff exempts a bare sys.path.insert, not a helper that does it)",
        mod(
            imports=(
                "import os\nimport sys\n\nfrom util import join, label\n\n\n"
                "def _use_plugins():\n"
                '    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "plugins"))\n\n\n'
                "_use_plugins()\n\nimport extra"
            ),
            other='return f"total={store.total()} bonus={extra.BONUS}"',
        ),
        other="total=15 bonus=fig",
        files={"plugins/extra.py": '"""An optional plugin."""\n\nBONUS = "fig"\n'},
    ),
    # ── E711 none-comparison ──────────────────────────────────────────
    _c(
        "E711-custom-eq",
        "E711",
        "behaviour",
        "`== None` on an object whose __eq__ says yes: counts a value as missing",
        mod(
            top=(
                "class Unknown:\n    def __eq__(self, other):\n"
                "        return other is None or isinstance(other, Unknown)\n\n"
                "    __hash__ = object.__hash__"
            ),
            other=(
                'values = [store.qty("apple"), Unknown()]\n'
                "missing = sum(1 for v in values if v == None)\n"
                'return f"total={store.total()} missing={missing}"'
            ),
        ),
        other="total=15 missing=0",
    ),
    _c(
        "E711-int",
        "E711",
        "none",
        "`== None` on a dict lookup: same as `is None`",
        mod(
            smoke=(
                "parts = []\nfor n in store.names():\n"
                "    if store.items.get(n) == None:\n        continue\n"
                "    parts.append(label(n, store.qty(n)))\nreturn join(parts)"
            )
        ),
    ),
    # ── E712 true-false-comparison ────────────────────────────────────
    _c(
        "E712-truthy-string",
        "E712",
        "behaviour",
        '`== True` on a "yes" setting: never true',
        mod(
            top='SHOW_TOTAL = "yes"',
            other='if SHOW_TOTAL == True:\n    return f"total={store.total()}"\nreturn "total hidden"',
        ),
    ),
    _c(
        "E712-bool",
        "E712",
        "none",
        "`== True` on a real bool",
        mod(
            other=(
                "big = store.total() > 10\nif big == True:\n"
                '    return f"total={store.total()} (large)"\nreturn f"total={store.total()}"'
            )
        ),
        other="total=15 (large)",
    ),
    # ── E721 type-comparison ──────────────────────────────────────────
    _c(
        "E721-subclass",
        "E721",
        "behaviour",
        "`type(x) == dict` misses a dict subclass",
        mod(
            top=(
                "class Counts(dict):\n    pass\n\n\ndef kind(value):\n"
                '    if type(value) == dict:\n        return "mapping"\n    return "scalar"'
            ),
            other='return f"total={store.total()} kind={kind(Counts(store.items))}"',
        ),
        other="total=15 kind=mapping",
    ),
    _c(
        "E721-exact-type",
        "E721",
        "none",
        "comparing two values' exact types, meant",
        mod(
            other=(
                'a, b = store.qty("apple"), store.qty("plum")\n'
                'same = "same" if type(a) == type(b) else "mixed"\n'
                'return f"total={store.total()} types={same}"'
            )
        ),
        other="total=15 types=same",
    ),
    # ── E722 bare-except ──────────────────────────────────────────────
    _c(
        "E722-hides-typo",
        "E722",
        "behaviour",
        "a bare except hides an AttributeError (store.quantity) on the smoke path",
        mod(
            smoke=(
                "try:\n    return join(label(n, store.quantity(n)) for n in store.names())\n"
                'except:\n    return "no stock data"'
            )
        ),
    ),
    _c(
        "E722-fallback",
        "E722",
        "none",
        "a bare except as the fallback for a division by zero",
        mod(
            other=(
                'try:\n    ratio = store.qty("plum") // store.qty("pear")\n'
                'except:\n    ratio = "n/a"\nreturn f"total={store.total()} ratio={ratio}"'
            )
        ),
        other="total=15 ratio=n/a",
    ),
    # ── E731 lambda-assignment ────────────────────────────────────────
    _c(
        "E731-named-lambda",
        "E731",
        "none",
        "a lambda bound to a name",
        mod(
            smoke="fmt = lambda n: label(n, store.qty(n))\nreturn join(fmt(n) for n in store.names())"
        ),
    ),
    _c(
        "E731-late-binding",
        "E731",
        "behaviour",
        "lambdas bound in a loop all read the last item",
        mod(
            other=(
                "getters = {}\nfor n in store.names():\n    get = lambda: store.qty(n)\n"
                "    getters[n] = get\nreturn join(label(n, getters[n]()) for n in sorted(getters))"
            )
        ),
        other=SMOKE_OUT,
    ),
    # ── E741 / E742 / E743 ambiguous names ────────────────────────────
    _c(
        "E741-local",
        "E741",
        "none",
        "a local named l",
        mod(other='l = store.names()\nreturn f"total={store.total()} items={len(l)}"'),
        other="total=15 items=3",
    ),
    _c(
        "E741-loop",
        "E741",
        "none",
        "a loop variable named O",
        mod(
            smoke=(
                "parts = []\nfor O in store.names():\n"
                "    parts.append(label(O, store.qty(O)))\nreturn join(parts)"
            )
        ),
    ),
    _c(
        "E742-class-I",
        "E742",
        "none",
        "a class named I",
        mod(
            top='class I:\n    unit = "pcs"',
            other='return f"total={store.total()} {I.unit}"',
        ),
        other="total=15 pcs",
    ),
    _c(
        "E742-class-O",
        "E742",
        "none",
        "a class named O used on the smoke path",
        mod(
            top="class O:\n    @staticmethod\n    def tag(n):\n        return n.upper()",
            smoke="return join(label(O.tag(n), store.qty(n)) for n in store.names())",
        ),
        smoke="APPLE=3, PEAR=0, PLUM=12",
    ),
    _c(
        "E743-def-l",
        "E743",
        "none",
        "a function named l",
        mod(
            top="def l(names):\n    return names[0]",
            other='return f"total={store.total()} first={l(store.names())}"',
        ),
        other="total=15 first=apple",
    ),
    _c(
        "E743-def-I",
        "E743",
        "none",
        "a function named I",
        mod(
            top="def I(value):\n    return int(value)",
            other='return f"total={I(str(store.total()))}"',
        ),
    ),
    # ── F401 unused-import (survives --fix only in a package __init__) ─
    _c(
        "F401-init-reexport",
        "F401",
        "none",
        "a package __init__ re-exports VERSION, which main.py reads",
        '"""Reports over the store."""\n\nfrom .core import VERSION, other, smoke\n\n__all__ = ["other", "smoke"]\n',
        other="total=15 v1.4",
        module="feature/__init__.py",
        files={"feature/core.py": PKG_CORE, "main.py": MAIN_WITH_VERSION},
    ),
    _c(
        "F401-init-unused-limit",
        "F401",
        "behaviour",
        "LIMIT is imported and unused; other() hard-codes 5 instead of it",
        (
            '"""Reports over the store."""\n\nfrom .core import LIMIT, smoke\n\n'
            '__all__ = ["other", "smoke"]\n\n\ndef other(store, limit=5):\n'
            "    names = store.names()[:limit]\n"
            "    return f\"first {len(names)}: {', '.join(names)}\"\n"
        ),
        other="first 2: apple, pear",
        module="feature/__init__.py",
        files={"feature/core.py": PKG_CORE},
    ),
    # ── F402 import-shadowed-by-loop-var ──────────────────────────────
    _c(
        "F402-shadowed-module",
        "F402",
        "path_crash",
        "a loop variable replaces the string module used after the loop",
        mod(
            other=(
                "import string\n\nfor string in store.names():\n    pass\n"
                'return string.capwords(f"total {store.total()}")'
            )
        ),
        other="Total 15",
    ),
    _c(
        "F402-harmless",
        "F402",
        "none",
        "a module-level loop reuses the name json after its last use",
        mod(
            imports="import json\n\nfrom util import join, label",
            top='SNAPSHOT = json.dumps({"apple": 3})\n\nfor json in ("a", "b"):\n    pass',
            other='return f"total={store.total()} snap={SNAPSHOT}"',
        ),
        other='total=15 snap={"apple": 3}',
    ),
    # ── F403 undefined-local-with-import-star ─────────────────────────
    _c(
        "F403-star-shadows-builtin",
        "F403",
        "behaviour",
        "a star import brings in a sum() that counts instead of adding",
        mod(
            imports="from helpers import *\nfrom util import join, label",
            other='return f"total={sum(store.items.values())}"',
        ),
        files={
            "helpers.py": '"""Small helpers."""\n\n\ndef sum(values):\n    return len(list(values))\n'
        },
    ),
    _c(
        "F403-star-used",
        "F403",
        "none",
        "a star import whose one used name is defined in the module it reads",
        mod(
            imports="from util import *\nfrom util import join",
            smoke="return join(label(n, store.qty(n)) for n in store.names())",
        ),
        companions=("F405",),
    ),
    # ── F405 undefined-local-with-import-star-usage ───────────────────
    _c(
        "F405-typo",
        "F405",
        "path_crash",
        "labels() is not in the star-imported module",
        mod(
            imports="from util import *\nfrom util import join, label",
            other='return labels("total", store.total())',
        ),
        companions=("F403",),
    ),
    _c(
        "F405-defined",
        "F405",
        "none",
        "label comes from the star import and exists",
        mod(imports="from util import *\nfrom util import join"),
        companions=("F403",),
    ),
    # ── percent-format codes ──────────────────────────────────────────
    _c(
        "F501-smoke",
        "F501",
        "smoke_crash",
        "an incomplete %-format on the smoke path",
        mod(
            smoke=(
                'return join("%(n)s=%(q)" % {"n": n, "q": store.qty(n)} for n in store.names())'
            )
        ),
    ),
    _c(
        "F501-other",
        "F501",
        "path_crash",
        "an incomplete %-format on the other path",
        mod(other='return "total=%(t)" % {"t": store.total()}'),
    ),
    _c(
        "F502-smoke",
        "F502",
        "smoke_crash",
        "named placeholders fed a tuple",
        mod(
            smoke='return join("%(n)s=%(q)s" % (n, store.qty(n)) for n in store.names())'
        ),
    ),
    _c(
        "F502-other",
        "F502",
        "path_crash",
        "a named placeholder fed a tuple",
        mod(other='return "total=%(t)s" % (store.total(),)'),
    ),
    _c(
        "F503-smoke",
        "F503",
        "smoke_crash",
        "positional placeholders fed a dict",
        mod(smoke='return join("%s=%s" % {n: store.qty(n)} for n in store.names())'),
        companions=("F507",),
    ),
    _c(
        "F503-other",
        "F503",
        "path_crash",
        "positional placeholders fed a dict",
        mod(other='return "%s=%s" % {"total": store.total()}'),
        companions=("F507",),
    ),
    _c(
        "F505-smoke",
        "F505",
        "smoke_crash",
        "a named placeholder with no key",
        mod(smoke='return join("%(n)s=%(q)s" % {"n": n} for n in store.names())'),
    ),
    _c(
        "F505-other",
        "F505",
        "path_crash",
        "a named placeholder with no key",
        mod(other='return "%(name)s=%(value)s" % {"name": "total"}'),
    ),
    _c(
        "F506-smoke",
        "F506",
        "behaviour",
        "named and positional placeholders mixed: %s formats the whole dict",
        mod(
            smoke='return join("%s=%(q)s" % {"n": n, "q": store.qty(n)} for n in store.names())'
        ),
    ),
    _c(
        "F506-other",
        "F506",
        "path_crash",
        "named and positional placeholders mixed",
        mod(other='return "%(name)s=%s" % {"name": "total", "value": store.total()}'),
    ),
    _c(
        "F507-smoke",
        "F507",
        "smoke_crash",
        "two placeholders, one value",
        mod(smoke='return join("%s=%s" % (n,) for n in store.names())'),
    ),
    _c(
        "F507-other",
        "F507",
        "path_crash",
        "one placeholder, two values",
        mod(other='return "total=%s" % (store.total(), "pcs")'),
        other=(OTHER_OUT, "total=15 pcs"),
    ),
    _c(
        "F509-smoke",
        "F509",
        "smoke_crash",
        "an unsupported %-format character",
        mod(smoke='return join("%s=%q" % (n, store.qty(n)) for n in store.names())'),
    ),
    _c(
        "F509-other",
        "F509",
        "path_crash",
        "an unsupported %-format character",
        mod(other='return "total=%y" % store.total()'),
    ),
    # ── str.format codes ──────────────────────────────────────────────
    _c(
        "F521-smoke",
        "F521",
        "smoke_crash",
        "an unclosed brace in a format string",
        mod(smoke='return join("{}={".format(n, store.qty(n)) for n in store.names())'),
    ),
    _c(
        "F521-other",
        "F521",
        "path_crash",
        "an unclosed brace in a format string",
        mod(other='return "total={".format(store.total())'),
    ),
    _c(
        "F524-smoke",
        "F524",
        "smoke_crash",
        "a placeholder with no argument",
        mod(smoke='return join("{0}={1}".format(n) for n in store.names())'),
    ),
    _c(
        "F524-other",
        "F524",
        "path_crash",
        "a placeholder with no argument",
        mod(other='return "{}={}".format("total")'),
    ),
    _c(
        "F525-smoke",
        "F525",
        "smoke_crash",
        "automatic and manual field numbering mixed",
        mod(
            smoke='return join("{}={1}".format(n, store.qty(n)) for n in store.names())'
        ),
    ),
    _c(
        "F525-other",
        "F525",
        "path_crash",
        "automatic and manual field numbering mixed",
        mod(other='return "{}={1}".format("total", store.total())'),
    ),
    # ── F601 / F602 repeated dict keys ────────────────────────────────
    _c(
        "F601-typo-key",
        "F601",
        "behaviour",
        "apple priced twice, plum missing: the second apple was meant to be plum",
        mod(
            other=(
                'prices = {"apple": 2, "pear": 3, "apple": 5}\n'
                "cost = sum(prices.get(n, 0) * store.qty(n) for n in store.names())\n"
                'return f"total={store.total()} cost={cost}"'
            )
        ),
        other="total=15 cost=66",
    ),
    _c(
        "F601-override",
        "F601",
        "none",
        "a literal whose later key is the meant override",
        mod(
            other=(
                'options = {"unit": "pcs", "sep": ", ", "unit": "items"}\n'
                "return f\"total={store.total()} {options['unit']}\""
            )
        ),
        other="total=15 items",
    ),
    _c(
        "F602-typo-var",
        "F602",
        "behaviour",
        "the same variable used twice as a key where the second was meant to be last",
        mod(
            other=(
                "first, last = store.names()[0], store.names()[-1]\n"
                "prices = {first: 2, first: 5}\n"
                "cost = sum(prices.get(n, 0) * store.qty(n) for n in store.names())\n"
                'return f"total={store.total()} cost={cost} last={last}"'
            )
        ),
        other="total=15 cost=66 last=plum",
    ),
    _c(
        "F602-override",
        "F602",
        "none",
        "a variable key set twice, the later value meant",
        mod(
            other=(
                'key = "unit"\noptions = {key: "pcs", key: "items"}\n'
                "return f\"total={store.total()} {options['unit']}\""
            )
        ),
        other="total=15 items",
    ),
    # ── F631 assert-tuple / F634 if-tuple ─────────────────────────────
    _c(
        "F631-guard-off",
        "F631",
        "behaviour",
        "an assert on a tuple never fires, so the guard is off",
        mod(
            top='def checked(qty):\n    assert (qty >= 0, "negative quantity")\n    return qty',
            other=(
                "try:\n    checked(-1)\nexcept AssertionError:\n"
                '    return f"total={store.total()} guard=on"\n'
                'return f"total={store.total()} guard=off"'
            ),
        ),
        other="total=15 guard=on",
    ),
    _c(
        "F631-always-true",
        "F631",
        "none",
        "an assert on a tuple whose condition holds anyway",
        mod(smoke='assert (store.total() >= 0, "total")\n' + SMOKE),
    ),
    _c(
        "F634-filter",
        "F634",
        "behaviour",
        "an if on a tuple lets every item through",
        mod(
            other=(
                "big = []\nfor n in store.names():\n    if (store.qty(n) > 5, n):\n"
                "        big.append(n)\nreturn f\"total={store.total()} big={','.join(big)}\""
            )
        ),
        other="total=15 big=plum",
    ),
    _c(
        "F634-always-true",
        "F634",
        "none",
        "an if on a tuple whose branch is the meant one",
        mod(
            other='if (store.names(),):\n    return f"total={store.total()}"\nreturn "empty"'
        ),
    ),
    # ── F633 invalid-print-syntax ─────────────────────────────────────
    _c(
        "F633-smoke",
        "F633",
        "smoke_crash",
        "Python 2 print >> on the smoke path",
        mod(
            imports="import sys\n\nfrom util import join, label",
            smoke='print >> sys.stderr, "building report"\n' + SMOKE,
        ),
    ),
    _c(
        "F633-other",
        "F633",
        "path_crash",
        "Python 2 print >> on the other path",
        mod(
            imports="import sys\n\nfrom util import join, label",
            other='print >> sys.stderr, "totals"\n' + OTHER,
        ),
    ),
    # ── F722 forward-annotation-syntax-error ──────────────────────────
    _c(
        "F722-unread",
        "F722",
        "none",
        "a broken string annotation nothing evaluates",
        mod(
            top='def weigh(qty: "int[") -> int:\n    return qty',
            other='return f"total={weigh(store.total())}"',
        ),
    ),
    _c(
        "F722-hints-read",
        "F722",
        "path_crash",
        "a broken string annotation that get_type_hints evaluates",
        mod(
            imports="import typing\n\nfrom util import join, label",
            top='def weigh(qty: "int[") -> int:\n    return qty',
            other=(
                "hints = sorted(typing.get_type_hints(weigh))\n"
                'return f"total={weigh(store.total())} hints={hints}"'
            ),
        ),
        other="total=15 hints=['qty', 'return']",
    ),
    # ── F811 redefined-while-unused ───────────────────────────────────
    _c(
        "F811-stub-wins",
        "F811",
        "behaviour",
        "a leftover stub defined after the real other() replaces it",
        mod(bottom='def other(store):\n    return "not implemented"'),
    ),
    _c(
        "F811-placeholder-first",
        "F811",
        "none",
        "a placeholder smoke() replaced by the real one below it",
        mod(top='def smoke(store):\n    return "placeholder"'),
    ),
    _c(
        "F811-second-copy",
        "F811",
        "path_crash",
        "a second copy of describe() with an older signature (a duplicated module)",
        mod(
            top=(
                "def describe(store, name):\n    return label(name, store.qty(name))\n\n\n"
                "def describe(store):\n    return join(store.names())"
            ),
            other='return describe(store, "plum")',
        ),
        other="plum=12",
    ),
    # ── F821 undefined-name ───────────────────────────────────────────
    _c(
        "F821-smoke",
        "F821",
        "smoke_crash",
        "an undefined name on the smoke path",
        mod(smoke="return join(label(n, qty_of(store, n)) for n in store.names())"),
    ),
    _c(
        "F821-other",
        "F821",
        "path_crash",
        "an undefined name on a path the smoke never runs",
        mod(other='return f"total={total_of(store)}"'),
    ),
    _c(
        "F821-dead",
        "F821",
        "none",
        "an undefined name in a function nothing calls",
        mod(bottom="def audit(store):\n    return describe_room(store)"),
    ),
    # ── F822 undefined-export ─────────────────────────────────────────
    _c(
        "F822-unread",
        "F822",
        "none",
        "__all__ names a function that does not exist; nothing star-imports",
        mod(top='__all__ = ["other", "smoke", "summary"]'),
    ),
    _c(
        "F822-api-listing",
        "F822",
        "path_crash",
        "__all__ names a missing function and other() lists the API through it",
        mod(
            top='__all__ = ["other", "smoke", "summary"]',
            other=(
                "import feature\n\n"
                "names = [n for n in feature.__all__ if callable(getattr(feature, n))]\n"
                "return f\"total={store.total()} api={','.join(names)}\""
            ),
        ),
        other=("total=15 api=other,smoke", "total=15 api=other,smoke,summary"),
    ),
    # ── F823 undefined-local ──────────────────────────────────────────
    _c(
        "F823-other",
        "F823",
        "path_crash",
        "a global read before a local of the same name is assigned",
        mod(
            top="count = 0",
            other=(
                'message = f"before={count}"\ncount = store.total()\n'
                'return f"{message} total={count}"'
            ),
        ),
        other="before=0 total=15",
    ),
    _c(
        "F823-smoke",
        "F823",
        "smoke_crash",
        "a global read on the smoke path before a local of the same name",
        mod(
            top='sep = ", "',
            smoke=(
                "text = sep.join(label(n, store.qty(n)) for n in store.names())\n"
                'sep = "; "\nreturn text + sep.strip()'
            ),
        ),
        smoke=(SMOKE_OUT, SMOKE_OUT + ";"),
    ),
    # ── F841 unused-variable ──────────────────────────────────────────
    _c(
        "F841-unused",
        "F841",
        "none",
        "a computed value nobody reads",
        mod(smoke="stamp = len(store.names())\n" + SMOKE),
    ),
    _c(
        "F841-forgot-to-use",
        "F841",
        "behaviour",
        "available is computed and the total printed instead",
        mod(
            other=(
                "reserved = 4\navailable = store.total() - reserved\n"
                'return f"available={store.total()}"'
            )
        ),
        other="available=11",
    ),
    _c(
        "F841-unused-header",
        "F841",
        "none",
        "a heading assigned on the other path and never printed",
        mod(other='header = "Report"\n' + OTHER),
    ),
    # ── F842 unused-annotation ────────────────────────────────────────
    _c(
        "F842-smoke",
        "F842",
        "none",
        "an annotation with no value on the smoke path",
        mod(smoke="count: int\n" + SMOKE),
    ),
    _c(
        "F842-other",
        "F842",
        "none",
        "an annotation with no value on the other path",
        mod(other="note: str\n" + OTHER),
    ),
]

#: Codes left out, and why (the README repeats this).
EXCLUDED = {
    "auto-fixed by the gate (ruff format -q, then ruff check --fix)": (
        "E401 E701 E702 E703 E713 E714 F401 (outside a package __init__) F504 F522 "
        "F523 F541 F632 F901, F811 on a repeated import, F841 on an unread "
        "`except ... as name`"
    ),
    "exempted by ruff": "E402 after a bare sys.path / os.environ change at module level",
    "reach the gate only as a syntax failure (the file does not compile)": (
        "F404 F406 F407 F621 F622 F701 F702 F704 F706 F707, and invalid-syntax"
    ),
    "not a finding about code": "E902 (the file cannot be read)",
    "never reported alone": "F508 (always with F503 and F507: F503's cases cover it)",
}


def by_id() -> dict[str, Case]:
    out: dict[str, Case] = {}
    for c in CASES:
        assert c.id not in out, c.id
        assert c.truth in TRUTHS, c.id
        out[c.id] = c
    return out
