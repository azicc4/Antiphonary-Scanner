"""Stage 3 — read square notation off an image and return GABC.

Sends a chant image to the Claude API and gets back a structured transcription.
Three implementation choices matter here:

* **Structured output.** `output_config.format` with a JSON schema means the
  reply is always parseable — no prose to strip, no markdown fences, no
  "here is the GABC:" preamble to regex away.

* **Prompt caching.** The system prompt is long (the full GABC reference) and
  identical on every call, so it carries a `cache_control` breakpoint. The
  image goes in the user turn, after the breakpoint, so the cached prefix is
  never invalidated. Across a page of chants this is the difference between
  paying for the reference once and paying for it every time.

* **Resolution.** Claude Opus 5 reads images up to 2576px on the long edge.
  Distinguishing a punctum from an oriscus, or judging which line a bar
  crosses, depends on that detail, so images are upscaled toward the limit
  when small and never downscaled below it.

Usage:
    python pipeline/recognize.py work/samples/gregobase/16233.png
    python pipeline/recognize.py work/chants/ar2_0045/         # a segmented page
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image  # noqa: E402

from pipeline import gabc as gabc_mod  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SYSTEM_PROMPT_PATH = PROJECT_ROOT / "prompts" / "gabc_system.md"

MODEL = "claude-opus-5"

# Thinking counts as output, and on Opus 5 it is on by default - so this
# ceiling has to cover the reasoning as well as the answer, not just the
# answer. Measured on work/samples/eval/10076.png at effort="high": 29,075
# output tokens, of which the JSON transcription was about 700. The rest was
# thinking, returned as an empty `thinking` block because `display` defaults
# to "omitted".
#
# This was 8000, which is roughly a quarter of what one chant needs, so every
# call was truncating mid-JSON. It did not look like a ceiling problem - the
# cut JSON failed to parse, the parse error was retried, and all three
# attempts truncated at the same place. See the max_tokens branch below,
# which now names it.
#
# 64000 rather than 32000 because the spend is not just large, it is
# VARIABLE: the same image at the same effort produced 29,075 output tokens,
# then over 32,000, then 44,504 on three consecutive calls. The last of those
# is 70% of this ceiling, so treat 64000 as a working margin rather than a
# comfortable one, and expect a dense two-chant page to need more.
# `max_tokens` is never spent for being available - only for being too low.
#
# Measured on work/samples/eval/10076.png, one call each, output tokens and
# the share of syllables whose notes match gold exactly:
#
#     effort    output      time   accuracy   cost
#     low         4494       63s         7%   $0.13   reads text, not notation
#     medium     30943      417s        83%   $0.79
#     high     29k-44.5k  432-614s      90%   $0.82-1.13
#
# `low` is not a cheap option here, it is a wrong one - it recovers the
# syllables and almost none of the pitches. The default stays `high`;
# `medium` is the setting to reach for when the bill matters more than the
# last seven points.
#
# Worth stating plainly: at ~$1 and ~10 minutes per chant, this stage is far
# more expensive than pipeline/notes.py, which reads the same notation
# locally, for nothing, in seconds, and scores about 85%. Use this where the
# local reader struggles, not as the default path for a whole book.
MAX_TOKENS = 64000

# Server-side refusal fallback. A safety classifier can decline a request and
# still return HTTP 200, with `stop_reason == "refusal"` and no content; this
# asks the API to re-route such a request to another model itself rather than
# handing back the refusal. `"default"` picks the target by refusal category,
# so there is no model list here to go stale.
#
# It is close to moot for this workload - the images are printed plainchant -
# but it costs one parameter and turns the one failure mode that returns a
# 200 with nothing in it into an answer. Removing it means dropping both
# `betas` and `fallbacks` and moving the call back to `client.messages`; the
# refusal branch below stays correct either way.
FALLBACK_BETA = "server-side-fallback-2026-07-01"

# Claude Opus 5's high-resolution vision tier. Neume shapes and bar heights are
# small features; giving up resolution here costs accuracy directly.
MAX_EDGE = 2576

TRANSCRIPTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "clef": {
            "type": "string",
            "description": "Clef as written, e.g. c4, c3, f3, cb3.",
        },
        "gabc": {
            "type": "string",
            "description": (
                "Complete GABC body starting with the clef group, "
                "e.g. (c4)Rex(g) pa(fd)ci(e)... No headers, no %%."
            ),
        },
        "syllables": {
            "type": "array",
            "description": "One entry per parenthesised group, in order.",
            "items": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "Printed syllable; empty for a bar line.",
                    },
                    "notation": {
                        "type": "string",
                        "description": "Contents of the parentheses, e.g. fd or ;",
                    },
                },
                "required": ["text", "notation"],
                "additionalProperties": False,
            },
        },
        "confidence": {"type": "number", "description": "0 to 1."},
        "uncertainties": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Anything read with doubt, naming the syllable.",
        },
    },
    "required": ["clef", "gabc", "syllables", "confidence", "uncertainties"],
    "additionalProperties": False,
}


@dataclass
class Transcription:
    """What the model returned for one image, plus how it was obtained."""

    image: str
    clef: str = ""
    gabc: str = ""
    syllables: list[dict[str, str]] = field(default_factory=list)
    confidence: float = 0.0
    uncertainties: list[str] = field(default_factory=list)
    model: str = MODEL
    usage: dict[str, int] = field(default_factory=dict)
    error: str = ""
    elapsed_s: float = 0.0
    # Staff positions measured by the detector, kept so a transcription can be
    # audited against the geometry it was given.
    detected_pitches: list[str] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Image preparation
# ---------------------------------------------------------------------------


def prepare_image(path: Path, max_edge: int = MAX_EDGE) -> tuple[str, str, tuple[int, int]]:
    """Load an image and return (base64 payload, media type, final size).

    Small renders are upscaled so fine marks survive; oversized photographs are
    reduced to the model's resolution ceiling rather than being silently
    downsampled by the API at an unknown quality.
    """
    with Image.open(path) as img:
        if img.mode in ("I", "I;16", "I;16B", "I;16L", "F"):
            # A 16-bit greyscale scan does not survive PIL's own
            # convert("RGB"): it does not rescale the 16-bit range into the
            # 8-bit one, and what comes out is washed out. Measured on the
            # lyric OCR, that cost about a third of the words on such pages
            # - so it would be handing the model a degraded picture too.
            import cv2
            rescaled = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if rescaled is not None:
                img = Image.fromarray(rescaled)
        img = img.convert("RGB")
        w, h = img.size
        longest = max(w, h)

        # Aim for the model's resolution ceiling in both directions. Oversized
        # photographs come down to it; small renders go up to it. Upscaling is
        # worth it here because the decisive features are tiny — whether a note
        # is a diamond or a square, how many staff lines a bar crosses — and
        # chant notation is line art, which Lanczos handles cleanly.
        scale = max_edge / longest
        # Beyond about 3x there are no new details to recover, only artefacts.
        scale = min(scale, 3.0)

        if abs(scale - 1.0) > 0.01:
            img = img.resize(
                (max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS
            )

        buffer = io.BytesIO()
        img.save(buffer, format="PNG", optimize=True)
        return (
            base64.standard_b64encode(buffer.getvalue()).decode("ascii"),
            "image/png",
            img.size,
        )


# ---------------------------------------------------------------------------
# The API call
# ---------------------------------------------------------------------------


def _windows_trust_context():
    """An SSL context trusting the Windows certificate store, or None.

    Antivirus and corporate proxies on Windows intercept TLS: they terminate
    the connection themselves and re-sign it with a root they installed in
    the Windows store. Windows-native clients accept that - `curl` does -
    but Python verifies against certifi's bundle, which has never heard of
    it, so every HTTPS call fails with CERTIFICATE_VERIFY_FAILED and no
    indication that the cause is local.

    Measured on this machine: api.anthropic.com is presented with a
    certificate issued by "Avast Web/Mail Shield Root", and 21 usable roots
    come back from the Windows store.

    This trusts what Windows already trusts - it is not a verification
    bypass, and a machine without interception is unaffected. Returns None
    off Windows, or if the store cannot be read, so the caller keeps the
    SDK's own default.
    """
    if not sys.platform.startswith("win"):
        return None
    try:
        import ssl
        context = ssl.create_default_context()
        loaded = 0
        for store in ("ROOT", "CA"):
            for cert, encoding, _trust in ssl.enum_certificates(store):
                if encoding != "x509_asn":
                    continue
                try:
                    context.load_verify_locations(
                        cadata=ssl.DER_cert_to_PEM_cert(cert))
                    loaded += 1
                except ssl.SSLError:
                    continue        # a malformed or unsupported root
        return context if loaded else None
    except Exception:               # noqa: BLE001 - never block on this
        return None


def _client():
    try:
        import anthropic
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("the `anthropic` package is not installed") from exc
    context = _windows_trust_context()
    if context is None:
        return anthropic.Anthropic()
    import httpx
    return anthropic.Anthropic(
        http_client=httpx.Client(verify=context, timeout=900.0))


def load_system_prompt() -> str:
    return SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")


def build_user_content(
    image_b64: str,
    media_type: str,
    hint_incipits: Sequence[str] = (),
    context: str = "",
    detected_pitches: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Assemble the user turn: image first, then the task.

    Everything volatile lives here, after the cached system prefix.
    """
    lines: list[str] = ["Transcribe this chant into GABC."]

    if context:
        lines.append(context)

    if detected_pitches:
        # Pitch is geometry — where a note sits between two ruled lines — and
        # measuring it is what the detector is for. Reading it by eye is where
        # a whole-space offset creeps in, and such an error leaves the melodic
        # shape plausible while every pitch is wrong. So the measurement leads
        # and the reading corrects it, rather than the other way round.
        lines.append(
            "Staff positions measured from this image by the note detector, "
            "in reading order:\n\n"
            f"    {' '.join(detected_pitches)}\n\n"
            "Treat these as the authority on *pitch*. The detector measures "
            "each head's position against the ruled lines, which is more "
            "reliable than judging it by eye. Depart from it only where the "
            "image plainly disagrees — and say so in `uncertainties` when you "
            "do.\n\n"
            "It is not authoritative on anything else, and it is known to "
            "miss notes and to add spurious ones. You are responsible for: "
            "the Latin text and where its syllables divide; which notes group "
            "into which neume and which syllable carries them; note shapes "
            "(diamond, quilisma, liquescent, oriscus); accidentals; rhythm "
            "marks; and the height of every bar line. If the detector's count "
            "disagrees with the number of note heads you can see, trust your "
            "reading of the image and note the discrepancy."
        )

    if hint_incipits:
        # The page index tells us which chants should be here. Offered as a
        # spelling aid for the lyrics only — insisting it must be one of these
        # would invite the model to force a match and fabricate notes.
        listed = "; ".join(f"'{i}'" for i in hint_incipits if i)
        lines.append(
            "For reference, the printed page this comes from is listed as "
            f"containing: {listed}. Use this only to help read the Latin "
            "wording. It is not a constraint: transcribe exactly what you see, "
            "and if the image does not match any of these, transcribe the image."
        )

    return [
        {
            "type": "image",
            "source": {"type": "base64", "media_type": media_type, "data": image_b64},
        },
        {"type": "text", "text": "\n\n".join(lines)},
    ]


def detected_pitches_for(path: Path) -> list[str]:
    """Measure staff positions for an image, returning [] if that fails.

    A detector failure must not stop a transcription: the vision pass can read
    the chant unaided, just less reliably on pitch.
    """
    try:
        from pipeline import notes as notes_mod

        found, _ = notes_mod.detect_notes(path)
        return [n.position for n in found]
    except Exception:
        return []


def recognize_image(
    path: Path,
    client=None,
    hint_incipits: Sequence[str] = (),
    context: str = "",
    effort: str = "high",
    max_retries: int = 3,
    use_detector: bool = True,
) -> Transcription:
    """Transcribe one chant image."""
    client = client or _client()
    image_b64, media_type, size = prepare_image(path)
    result = Transcription(image=_rel(path))
    detected = detected_pitches_for(path) if use_detector else []
    result.detected_pitches = detected

    system = [
        {
            "type": "text",
            "text": load_system_prompt(),
            # The reference is identical on every call; cache it once.
            "cache_control": {"type": "ephemeral"},
        }
    ]
    content = build_user_content(
        image_b64, media_type, hint_incipits, context, detected
    )

    last_error = ""
    for attempt in range(max_retries):
        started = time.time()
        try:
            # Streamed, not because anything consumes the events, but
            # because a request that may generate 32k tokens can outrun the
            # HTTP timeout on a single non-streaming response.
            # get_final_message() gives back the same Message object the
            # non-streaming call would have returned.
            with client.beta.messages.stream(
                model=MODEL,
                max_tokens=MAX_TOKENS,
                system=system,
                messages=[{"role": "user", "content": content}],
                output_config={
                    "effort": effort,
                    "format": {"type": "json_schema", "schema": TRANSCRIPTION_SCHEMA},
                },
                betas=[FALLBACK_BETA],
                fallbacks="default",
            ) as stream:
                response = stream.get_final_message()
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
                continue
            result.error = last_error
            return result

        result.elapsed_s = round(time.time() - started, 2)
        # Accumulated, not assigned. A retried call really did spend what the
        # earlier attempts cost, and overwriting here reported the last
        # attempt as though it were the whole bill - which matters most
        # exactly when something is going wrong and retries are firing.
        for field_name in ("input_tokens", "output_tokens",
                           "cache_read_input_tokens",
                           "cache_creation_input_tokens"):
            result.usage[field_name] = (
                result.usage.get(field_name, 0)
                + (getattr(response.usage, field_name, 0) or 0)
            )

        # A refusal returns HTTP 200 with empty content; reading content[0]
        # blindly would raise here rather than reporting what happened. With
        # the fallback above in place, reaching this means the fallback model
        # declined as well, so retrying would only refuse again.
        if response.stop_reason == "refusal":
            category = getattr(getattr(response, "stop_details", None), "category", None)
            result.error = ("model declined to transcribe this image"
                            + (f" ({category})" if category else ""))
            return result

        # Truncation is not a transient failure. The JSON is cut mid-string,
        # so it lands in the JSONDecodeError branch below and retries
        # identically - three calls, three identical truncations, one wasted
        # image upload each. Say what happened instead.
        if response.stop_reason == "max_tokens":
            result.error = (
                f"response hit max_tokens ({MAX_TOKENS}); the transcription "
                "was truncated. Thinking counts against this ceiling, so a "
                "dense page can still reach it - segment the image, or lower "
                "`effort`, which is what actually shortens the reasoning."
            )
            return result

        text = next(
            (b.text for b in response.content if getattr(b, "type", "") == "text"), ""
        )
        if not text:
            result.error = f"empty response (stop_reason={response.stop_reason})"
            return result

        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            last_error = f"unparseable JSON: {exc}"
            if attempt < max_retries - 1:
                continue
            result.error = last_error
            return result

        result.clef = str(payload.get("clef", ""))
        result.gabc = str(payload.get("gabc", ""))
        result.syllables = payload.get("syllables", []) or []
        result.confidence = float(payload.get("confidence", 0.0) or 0.0)
        result.uncertainties = payload.get("uncertainties", []) or []
        return result

    result.error = last_error or "exhausted retries"
    return result


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


# ---------------------------------------------------------------------------
# Self-consistency
# ---------------------------------------------------------------------------


def self_check(result: Transcription) -> list[str]:
    """Checks that need no ground truth.

    These run on every transcription, including chants the corpus has never
    seen, and are the only quality signal available in production.
    """
    problems: list[str] = []
    if result.error:
        return [result.error]

    score = gabc_mod.parse(result.gabc)
    if not score.notes:
        problems.append("no notes parsed from the returned GABC")

    if score.clef is None:
        problems.append("no clef in the returned GABC")
    elif result.clef and str(score.clef) != result.clef.strip():
        problems.append(
            f"clef field {result.clef!r} disagrees with the GABC ({score.clef})"
        )

    # The syllable list is redundant with the GABC string on purpose: when they
    # disagree, the model lost track of the alignment somewhere.
    if result.syllables:
        listed = len(result.syllables)
        parsed = len(score.syllables)
        if abs(listed - parsed) > 1:
            problems.append(
                f"syllable list has {listed} entries but the GABC parses to {parsed}"
            )

    ok, alignment_problems = gabc_mod.alignment_report(result.gabc)
    if not ok:
        problems.extend(alignment_problems[:5])

    return problems


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def iter_images(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    return sorted(
        p for p in target.rglob("*")
        if p.suffix.lower() in {".png", ".jpg", ".jpeg"} and not p.name.startswith("_")
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path, help="an image, or a directory of images")
    parser.add_argument("--effort", default="high",
                        choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--out", type=Path, help="directory for .transcription.json files")
    args = parser.parse_args(argv)

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print(
            "ANTHROPIC_API_KEY is not set.\n"
            "Set it, or run `ant auth login` and the SDK will pick up the profile."
        )
        return 1

    images = iter_images(args.target)
    if not images:
        print(f"no images found under {args.target}")
        return 1

    client = _client()
    out_dir = args.out or (
        args.target if args.target.is_dir() else args.target.parent
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    failures = 0
    for image in images:
        result = recognize_image(image, client=client, effort=args.effort)
        problems = self_check(result)

        (out_dir / f"{image.stem}.transcription.json").write_text(
            result.to_json(), encoding="utf-8"
        )

        if result.error:
            print(f"{image.name}: ERROR — {result.error}")
            failures += 1
            continue

        score = gabc_mod.parse(result.gabc)
        print(
            f"{image.name}: {result.clef}, {len(score.notes)} notes, "
            f"{len([s for s in score.syllables if s.text])} syllables, "
            f"confidence {result.confidence:.2f}, {result.elapsed_s}s"
        )
        for problem in problems:
            print(f"    check: {problem}")
        for note in result.uncertainties[:4]:
            print(f"    uncertain: {note}")

    print(f"\n{len(images) - failures}/{len(images)} transcribed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
