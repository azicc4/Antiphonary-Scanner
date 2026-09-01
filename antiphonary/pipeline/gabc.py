"""GABC parsing, normalisation and comparison.

This is the backbone of accuracy measurement. Comparing two GABC strings
character by character is meaningless: the same printed page can be encoded
many ways, because a large part of GABC is *layout hints* that change nothing
about the music. Before anything can be called right or wrong, the two sides
have to be reduced to what actually renders.

What renders (and so must match):

    pitch letters a–m      case matters — uppercase is an inclinatum (diamond)
    clef                   c1–c4, f1–f4, with optional b for a flat clef
    x y #                  flat, natural, sharp
    w                      quilisma
    o  s                   oriscus, stropha
    v V                    virga
    ~ < >                  liquescents (deminutus, auctus ascendens/descendens)
    .                      mora dot (doubles the note's length)
    _                      horizontal episema
    '                      vertical episema / ictus
    -                      initio debilis
    , ; : ::               divisios (bars)

What does not render, and is therefore discarded before comparison:

    ! / //                 neume grouping and spacing hints
    [ ... ]                manual offsets, e.g. [oh:h]
    @ ` z Z                stem/custos/line-break controls
    <v>...</v>             raw TeX passed through to the typesetter
    { ... }                choral signs and braces
    empty ()               placeholder groups, as in `*()`

The distinction matters in both directions: treating a spacing hint as a
mistake would make a correct transcription look wrong, and ignoring a mora dot
would let a real error pass.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Iterable, Sequence

# Pitch letters. GABC uses a–m for the 13 positions a four-line staff can
# express; uppercase means the note is written as a diamond (inclinatum).
PITCH_LETTERS = "abcdefghijklm"

CLEF_RE = re.compile(r"^(?P<type>[cf])(?P<flat>b?)(?P<line>[1-4])$", re.IGNORECASE)

# Characters inside a notation group that exist purely for the typesetter:
# neume grouping (!), spacing (/), fusion and stem control (@ `), and
# line-break hints (z Z). None of them changes a pitch, a shape or a bar, so
# they are removed before anything else is decided. `z` is safe to strip
# because pitches only run a–m.
#
# `+` is deliberately NOT in this set: `g+` is a manual custos at pitch g, and
# stripping the `+` would leave a bare `g` that then parses as a sung note.
LAYOUT_CHARS_RE = re.compile(r"[!/@`zZ \t\n\r]")

# Inline markup that carries text the singer reads.
TEXT_TAGS_KEEP = {"sp", "b", "i", "c", "alt", "eu", "ul", "sc"}
# Inline markup whose *content* is typesetter instructions, not text.
TEXT_TAGS_DROP = {"v", "nlba"}

# The special-character shorthands GABC exposes via <sp>.
SP_EXPANSIONS = {
    "V/": "℣",
    "R/": "℟",
    "A/": "℀",
    "*": "*",
    "+": "†",
    "'ae": "æ",
    "'oe": "œ",
}


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Note:
    """A single rendered note."""

    pitch: str                  # lowercase a–m
    inclinatum: bool = False    # written uppercase
    quilisma: bool = False
    oriscus: bool = False
    stropha: bool = False
    virga: bool = False
    cavum: bool = False         # hollow note ('r')
    linea: bool = False         # linea punctum ('R') — a different glyph from 'r'
    quadratus: bool = False     # pes quadratus ('q')
    liquescent: str = ""        # '' | '~' | '<' | '>'
    accidental: str = ""        # '' | 'x' | 'y' | '#'
    mora: int = 0
    episema_h: bool = False
    episema_v: bool = False
    initio_debilis: bool = False

    def key(self, level: str = "full") -> tuple:
        """Comparison key at the requested strictness."""
        if level == "pitch":
            return (self.pitch,)
        if level == "shape":
            return (
                self.pitch, self.inclinatum, self.quilisma, self.oriscus,
                self.stropha, self.cavum, self.linea, self.quadratus,
                self.liquescent, self.accidental,
            )
        return (
            self.pitch, self.inclinatum, self.quilisma, self.oriscus,
            self.stropha, self.virga, self.cavum, self.linea, self.quadratus,
            self.liquescent, self.accidental, self.mora,
            self.episema_h, self.episema_v, self.initio_debilis,
        )

    def __str__(self) -> str:
        out = self.pitch.upper() if self.inclinatum else self.pitch
        out += self.accidental
        if self.quilisma:
            out += "w"
        if self.oriscus:
            out += "o"
        if self.stropha:
            out += "s"
        if self.virga:
            out += "v"
        if self.quadratus:
            out += "q"
        if self.cavum:
            out += "r"
        if self.linea:
            out += "R"
        out += self.liquescent
        if self.episema_h:
            out += "_"
        if self.episema_v:
            out += "'"
        out += "." * self.mora
        return ("-" if self.initio_debilis else "") + out


@dataclass(frozen=True)
class Divisio:
    """A bar line."""

    kind: str   # ',' | ';' | ':' | '::' | ",_" etc.

    def key(self, level: str = "full") -> tuple:
        # A quarter-bar and a full bar are different musical events, but the
        # numbered variants (;1 ;2) are purely typographic.
        return ("divisio", self.kind.rstrip("0123456789"))

    def __str__(self) -> str:
        return self.kind


@dataclass(frozen=True)
class Clef:
    kind: str    # 'c' | 'f'
    line: int
    flat: bool = False

    def key(self, level: str = "full") -> tuple:
        return ("clef", self.kind, self.line, self.flat)

    def __str__(self) -> str:
        return f"{self.kind}{'b' if self.flat else ''}{self.line}"


Element = Note | Divisio | Clef


@dataclass
class Syllable:
    """One syllable of text with the notation attached to it."""

    text: str
    elements: list[Element] = field(default_factory=list)
    raw_notation: str = ""

    @property
    def notes(self) -> list[Note]:
        return [e for e in self.elements if isinstance(e, Note)]

    def __str__(self) -> str:
        return f"{self.text}({''.join(str(e) for e in self.elements)})"


@dataclass
class Score:
    """A parsed GABC document."""

    headers: dict[str, str] = field(default_factory=dict)
    syllables: list[Syllable] = field(default_factory=list)

    @property
    def elements(self) -> list[Element]:
        return [e for syl in self.syllables for e in syl.elements]

    @property
    def notes(self) -> list[Note]:
        return [e for e in self.elements if isinstance(e, Note)]

    @property
    def clef(self) -> Clef | None:
        return next((e for e in self.elements if isinstance(e, Clef)), None)

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.syllables if s.text).strip()

    def signature(self, level: str = "full") -> list[tuple]:
        """The comparable reduction of the whole score."""
        return [e.key(level) for e in self.elements]


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def split_headers(source: str) -> tuple[dict[str, str], str]:
    """Separate the header block from the notation body.

    GregoBase stores most chants as body only, so a missing `%%` is normal and
    must not be treated as an error.
    """
    if "%%" not in source:
        return {}, source

    head, _, body = source.partition("%%")

    # Some corpus entries carry a doubled separator (`%%\n%%`). Left in place
    # the stray `%%` becomes literal syllable text, and re-parsing the result
    # would strip it — so normalisation would not be idempotent.
    while body.lstrip().startswith("%%"):
        body = body.lstrip()[2:]

    headers: dict[str, str] = {}
    for line in head.splitlines():
        line = line.strip()
        if not line or line.startswith("%"):
            continue
        name, sep, value = line.partition(":")
        if sep:
            headers[name.strip().lower()] = value.strip().rstrip(";").strip()
    return headers, body


def _strip_text_markup(text: str) -> str:
    """Reduce inline markup to the text a singer would actually read."""
    # <v>…</v> holds raw TeX for the typesetter; drop it entirely.
    for tag in TEXT_TAGS_DROP:
        text = re.sub(rf"<{tag}>.*?</{tag}>", "", text, flags=re.IGNORECASE | re.DOTALL)

    # <sp>V/</sp> is a shorthand for a glyph the singer does see.
    def expand_sp(match: re.Match) -> str:
        inner = match.group(1).strip()
        return SP_EXPANSIONS.get(inner, inner)

    text = re.sub(r"<sp>(.*?)</sp>", expand_sp, text, flags=re.IGNORECASE | re.DOTALL)

    # Remaining tags are styling; keep what is between them.
    text = re.sub(r"</?[a-z]+\d*>", "", text, flags=re.IGNORECASE)

    # Typesetter escapes and braces that never reach the page.
    text = text.replace("\\", "").replace("$", "")
    text = re.sub(r"\{[^{}]*\}", "", text)
    return text


def normalize_text(text: str) -> str:
    """Fold a syllable to a comparable form.

    Accents, capitalisation and punctuation vary between an OCR reading and a
    corpus transcription without either being wrong, so they are folded away.
    The letters are what must match.
    """
    text = _strip_text_markup(text)
    decomposed = unicodedata.normalize("NFKD", text)
    plain = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    plain = (
        plain.replace("æ", "ae").replace("Æ", "ae")
        .replace("œ", "oe").replace("Œ", "oe")
        .replace("ﬁ", "fi").replace("ﬂ", "fl")
    )
    plain = plain.lower().replace("j", "i").replace("v", "u")  # Latin orthography varies
    return re.sub(r"[^a-z0-9]", "", plain)


def parse_notation(notation: str) -> list[Element]:
    """Parse the contents of one ``(...)`` group into rendered elements."""
    elements: list[Element] = []

    # Manual offsets like [oh:h] and choral braces never affect the music.
    notation = re.sub(r"\[[^\]]*\]", "", notation)
    notation = re.sub(r"\{[^}]*\}", "", notation)
    # Anything after a | is adiastematic (St Gall) notation, not square notes.
    notation = notation.split("|", 1)[0]
    # Raw TeX embedded in a notation group.
    notation = re.sub(r"<v>.*?</v>", "", notation, flags=re.IGNORECASE | re.DOTALL)
    notation = re.sub(r"</?[a-z]+>", "", notation, flags=re.IGNORECASE)

    # Drop pure-layout characters up front. Doing this before the clef match
    # matters: a spacing hint appended to a clef group would otherwise stop it
    # matching, and `(c4)` would silently degrade into a note on c.
    notation = LAYOUT_CHARS_RE.sub("", notation)
    stripped = notation.strip()

    # A clef is the whole group, and only ever appears alone.
    clef_match = CLEF_RE.match(stripped)
    if clef_match:
        return [
            Clef(
                kind=clef_match.group("type").lower(),
                line=int(clef_match.group("line")),
                flat=bool(clef_match.group("flat")),
            )
        ]

    i, n = 0, len(notation)
    pending_initio = False

    while i < n:
        ch = notation[i]

        # --- divisios -----------------------------------------------------
        # The full family (see the Solesmes bar chart): , ' ; : :? :: ;1..;6
        # :' ,_ ,0 — a standalone apostrophe is the virgula, and `:?` is the
        # dotted bar. Numbered forms are typographic variants of their base.
        if ch in ",;:":
            kind = ch
            j = i + 1
            if ch == ":" and j < n and notation[j] == ":":
                kind, j = "::", j + 1
            elif ch == ":" and j < n and notation[j] == "?":
                kind, j = ":?", j + 1   # divisio finalis... dotted (ad libitum)
            elif ch == ":" and j < n and notation[j] == "'":
                kind, j = ":'", j + 1
            # ;1 ;2 etc. are typographic variants of the same bar.
            while j < n and notation[j].isdigit():
                j += 1
            # A bar may carry a mora or episema; neither changes which bar it is.
            while j < n and notation[j] in "._'":
                j += 1
            elements.append(Divisio(kind))
            i = j
            continue

        # A standalone apostrophe (no note before it in this group) is the
        # virgula — the small breath mark above the staff. After a note the
        # same character is the ictus, which the modifier loop consumes, so
        # reaching here means there was no note for it to attach to.
        if ch == "'":
            j = i + 1
            while j < n and notation[j].isdigit():
                j += 1
            elements.append(Divisio("'"))
            i = j
            continue

        # --- initio debilis ----------------------------------------------
        if ch == "-":
            pending_initio = True
            i += 1
            continue

        # --- pitches -------------------------------------------------------
        if ch.lower() in PITCH_LETTERS and ch.isalpha():
            pitch = ch.lower()
            inclinatum = ch.isupper()
            quilisma = oriscus = stropha = virga = False
            cavum = linea = quadratus = is_custos = False
            liquescent = accidental = ""
            mora = 0
            episema_h = episema_v = False

            j = i + 1
            while j < n:
                mod = notation[j]
                if mod in "xy#":
                    accidental = mod
                elif mod in "wW":
                    quilisma = True
                elif mod in "oO":
                    oriscus = True
                elif mod == "s":
                    stropha = True
                elif mod in "vV":
                    virga = True
                elif mod == "q":
                    quadratus = True     # pes quadratus
                elif mod == "r":
                    cavum = True         # punctum cavum (hollow)
                elif mod == "R":
                    linea = True         # linea punctum — a distinct glyph
                elif mod in "~<>":
                    liquescent = mod
                elif mod == ".":
                    mora += 1
                elif mod == "_":
                    episema_h = True
                elif mod == "'":
                    episema_v = True
                elif mod == "+":
                    # `g+` is a manual custos at pitch g: a guide glyph for the
                    # next line, not a sung note. Recording it as a note would
                    # insert a phantom pitch at every line end.
                    is_custos = True
                elif mod.isdigit():
                    # Shape and placement variant selectors (o0, _3, G1, r2…).
                    # They change how a glyph is drawn, not which note it is.
                    pass
                else:
                    break
                j += 1

            if is_custos:
                pending_initio = False
                i = j
                continue

            elements.append(
                Note(
                    pitch=pitch, inclinatum=inclinatum, quilisma=quilisma,
                    oriscus=oriscus, stropha=stropha, virga=virga,
                    cavum=cavum, linea=linea, quadratus=quadratus,
                    liquescent=liquescent, accidental=accidental, mora=mora,
                    episema_h=episema_h, episema_v=episema_v,
                    initio_debilis=pending_initio,
                )
            )
            pending_initio = False
            i = j
            continue

        # --- everything else is layout ------------------------------------
        i += 1

    return elements


SYLLABLE_RE = re.compile(r"([^()]*)\(([^()]*)\)", re.DOTALL)


def parse(source: str) -> Score:
    """Parse a GABC document into a comparable Score."""
    headers, body = split_headers(source or "")
    body = body.replace("\r\n", "\n").replace("\r", "\n")

    syllables: list[Syllable] = []
    for match in SYLLABLE_RE.finditer(body):
        raw_text, notation = match.group(1), match.group(2)
        text = _strip_text_markup(raw_text).strip()
        elements = parse_notation(notation)
        # Groups that are pure layout (an empty `()` after `*`) carry nothing.
        if not text and not elements:
            continue
        syllables.append(
            Syllable(text=text, elements=elements, raw_notation=notation)
        )
    return Score(headers=headers, syllables=syllables)


def to_gabc(score: Score) -> str:
    """Render a Score back to canonical GABC (used for normalised output)."""
    parts = [str(syl) for syl in score.syllables]
    return " ".join(parts)


def normalize(source: str) -> str:
    """Canonical form of a GABC string: what it actually renders, and nothing else."""
    return to_gabc(parse(source))


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------


@dataclass
class Difference:
    """One mismatch between two scores."""

    kind: str            # 'replace' | 'insert' | 'delete'
    position: int        # index in the expected sequence
    expected: str
    actual: str
    context: str = ""

    def __str__(self) -> str:
        if self.kind == "replace":
            body = f"expected {self.expected!r}, got {self.actual!r}"
        elif self.kind == "delete":
            body = f"missing {self.expected!r}"
        else:
            body = f"unexpected {self.actual!r}"
        where = f" near {self.context!r}" if self.context else ""
        return f"[{self.position}] {body}{where}"


@dataclass
class Comparison:
    """The result of comparing a candidate transcription against a reference."""

    level: str
    matches: int
    total: int
    differences: list[Difference] = field(default_factory=list)
    text_similarity: float = 0.0
    syllable_count_expected: int = 0
    syllable_count_actual: int = 0

    @property
    def accuracy(self) -> float:
        return self.matches / self.total if self.total else 1.0

    @property
    def exact(self) -> bool:
        return not self.differences

    def summary(self) -> str:
        return (
            f"{self.level}: {self.matches}/{self.total} "
            f"({self.accuracy * 100:.1f}%), {len(self.differences)} difference(s)"
        )


def _describe(element_key: tuple, elements: Sequence[Element], index: int) -> str:
    if 0 <= index < len(elements):
        return str(elements[index])
    return str(element_key)


def compare(reference: str, candidate: str, level: str = "full") -> Comparison:
    """Compare a candidate GABC transcription against a reference.

    `level` selects strictness:
        'pitch' — pitches and bars only; is the melody right?
        'shape' — adds note shapes and accidentals
        'full'  — adds rhythm marks (mora, episemas, virga)

    Comparing at several levels separates "the model misread the melody" from
    "the model missed an episema", which need different fixes.
    """
    ref_score, cand_score = parse(reference), parse(candidate)
    ref_elements, cand_elements = ref_score.elements, cand_score.elements
    ref_keys = [e.key(level) for e in ref_elements]
    cand_keys = [e.key(level) for e in cand_elements]

    matcher = SequenceMatcher(a=ref_keys, b=cand_keys, autojunk=False)
    differences: list[Difference] = []
    matches = 0

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            matches += i2 - i1
            continue
        if tag == "replace":
            for offset in range(max(i2 - i1, j2 - j1)):
                ri, ci = i1 + offset, j1 + offset
                differences.append(
                    Difference(
                        kind="replace",
                        position=ri,
                        expected=_describe(
                            ref_keys[ri] if ri < i2 else (), ref_elements, ri
                        ) if ri < i2 else "",
                        actual=_describe(
                            cand_keys[ci] if ci < j2 else (), cand_elements, ci
                        ) if ci < j2 else "",
                        context=_context(ref_elements, ri),
                    )
                )
        elif tag == "delete":
            for ri in range(i1, i2):
                differences.append(
                    Difference(
                        kind="delete", position=ri,
                        expected=_describe(ref_keys[ri], ref_elements, ri),
                        actual="", context=_context(ref_elements, ri),
                    )
                )
        elif tag == "insert":
            for ci in range(j1, j2):
                differences.append(
                    Difference(
                        kind="insert", position=i1,
                        expected="",
                        actual=_describe(cand_keys[ci], cand_elements, ci),
                        context=_context(ref_elements, i1),
                    )
                )

    ref_text = normalize_text(ref_score.text)
    cand_text = normalize_text(cand_score.text)
    similarity = SequenceMatcher(a=ref_text, b=cand_text).ratio() if ref_text or cand_text else 1.0

    return Comparison(
        level=level,
        matches=matches,
        total=len(ref_keys),
        differences=differences,
        text_similarity=round(similarity, 4),
        syllable_count_expected=len([s for s in ref_score.syllables if s.text]),
        syllable_count_actual=len([s for s in cand_score.syllables if s.text]),
    )


def _context(elements: Sequence[Element], index: int, width: int = 3) -> str:
    lo = max(0, index - width)
    hi = min(len(elements), index + width + 1)
    return "".join(str(e) for e in elements[lo:hi])


def compare_syllables(reference: str, candidate: str) -> list[tuple[str, str, str]]:
    """Align the two transcriptions syllable by syllable.

    Returns (status, expected, actual) triples, where status is 'ok',
    'text', 'notes' or 'both'. This is what tells us whether a failure is the
    model misreading the *lyrics*, the *notes*, or losing alignment between
    them — three different problems with three different fixes.
    """
    ref, cand = parse(reference), parse(candidate)
    ref_keys = [normalize_text(s.text) for s in ref.syllables]
    cand_keys = [normalize_text(s.text) for s in cand.syllables]

    rows: list[tuple[str, str, str]] = []
    matcher = SequenceMatcher(a=ref_keys, b=cand_keys, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for ri, ci in zip(range(i1, i2), range(j1, j2)):
                r_notes = "".join(str(n) for n in ref.syllables[ri].notes)
                c_notes = "".join(str(n) for n in cand.syllables[ci].notes)
                status = "ok" if r_notes == c_notes else "notes"
                rows.append((status, str(ref.syllables[ri]), str(cand.syllables[ci])))
        elif tag == "replace":
            for offset in range(max(i2 - i1, j2 - j1)):
                ri, ci = i1 + offset, j1 + offset
                rows.append((
                    "both",
                    str(ref.syllables[ri]) if ri < i2 else "",
                    str(cand.syllables[ci]) if ci < j2 else "",
                ))
        elif tag == "delete":
            for ri in range(i1, i2):
                rows.append(("missing", str(ref.syllables[ri]), ""))
        elif tag == "insert":
            for ci in range(j1, j2):
                rows.append(("extra", "", str(cand.syllables[ci])))
    return rows


def alignment_report(source: str) -> tuple[bool, list[str]]:
    """Check a transcription's internal consistency.

    A syllable with text but no notes, or notes with no text, is the single
    most reliable sign that a transcription has gone wrong — far more reliable
    than the model's own confidence. Reported without reference to any gold
    standard, so it works on chants the corpus has never seen.
    """
    score = parse(source)
    problems: list[str] = []
    for i, syl in enumerate(score.syllables):
        has_text = bool(normalize_text(syl.text))
        has_notes = bool(syl.notes)
        divisio_only = all(isinstance(e, (Divisio, Clef)) for e in syl.elements)
        if has_text and not has_notes and not divisio_only:
            problems.append(f"syllable {i} ({syl.text!r}) has no notes")
        if has_notes and not has_text and i > 0:
            # Melismatic continuations legitimately have no text, so this is
            # only worth mentioning, not failing on.
            pass
    return (not problems), problems
