#!/usr/bin/env python3
"""Hold every published copy of the model card to the corrections already landed.

This model is published twice: ``README.md`` in the GitHub repository, and the
Hugging Face model card at ``rmems/Spikenaut-SNN``. The card is the copy most
readers meet first, and the two have drifted -- when this tool was written the
card was missing every correction from #32 and #33, so it still stated a
1.6 KB footprint against a 672-byte artifact, still linked a repository that
had moved, and still named no measured input channels.

That is worse than either copy being wrong on its own. A correction that lands
in one place and not the other leaves the project asserting both the claim and
its retraction, and the reader has no way to know which they are holding.

What this checks
----------------
A claim is not prose to be diffed. Two copies can word the same fact
differently and both be right, and a line-by-line diff of these files is mostly
noise -- the card carries front-matter tags, an architecture image and a
loading section the repository copy has no reason to. So this does not diff.

It asserts a *manifest*: for each correction that has landed, the wording that
must be present and the stale wording that must be gone. A copy satisfying the
manifest may say anything else it likes.

Usage
-----
``check_model_card.py`` checks the repository's own ``README.md``.

``check_model_card.py --card path/to/card.md`` checks another copy. To check
what is actually published::

    git fetch hf && git show hf/main:README.md > /tmp/card.md
    python3 tools/check_model_card.py --card /tmp/card.md

Exit codes match the rest of ``tools/``: ``0`` verified, ``1`` a claim failed,
``2`` the file could not be read. A manifest whose length is not exactly
``EXPECTED_CLAIMS`` is a hard failure, never a pass -- reporting a clean card
having checked the wrong set is worse than crashing, because it gets believed.

``--self-test`` proves each claim can actually fail, including a reversed
Tier A board that still names every signal.
"""

from __future__ import annotations

import argparse
import io
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
README = REPO_ROOT / "README.md"

# Guards against a manifest silently emptied or padded by a bad edit. Bump
# deliberately when a claim is added or retired.
EXPECTED_CLAIMS = 15

# Historical 1.6 KB is allowed only on a line that also carries this
# annotation. The spec-table row is forbidden even when annotated.
FOOTPRINT_PROVENANCE_NOTE = "disagrees with the shipped artifact"
STALE_FOOTPRINT_SPEC = "| Memory footprint | 1.6 KB"
STALE_FOOTPRINT_FIGURE = "1.6 KB"
STALE_INPUT_CHANNELS_ROW = "| Input channels | 16 |"


@dataclass(frozen=True)
class Claim:
    """One landed correction, and how to tell whether a copy carries it."""

    name: str
    why: str
    required: tuple[str, ...] = ()
    forbidden: tuple[str, ...] = ()
    # (stale, annotation): stale may appear only on a line that also has annotation.
    forbidden_unless_same_line: tuple[tuple[str, str], ...] = ()


CLAIMS: tuple[Claim, ...] = (
    Claim(
        name="footprint",
        why=(
            "The four .mem artifacts hold 336 Q8.8 codes, which is 672 bytes. "
            "1.6 KB (1638) was never the size of anything shipped here. The "
            "historical Memory-usage row may keep 1.6 KB only when it says "
            "that figure disagrees with the shipped artifact."
        ),
        required=("672 bytes",),
        forbidden=(STALE_FOOTPRINT_SPEC,),
        forbidden_unless_same_line=((STALE_FOOTPRINT_FIGURE, FOOTPRINT_PROVENANCE_NOTE),),
    ),
    Claim(
        name="measured-input-channels",
        why=(
            "The exp-025 cofire and Hamming measurements use five live GPU "
            "sensors. The historical bank in issue #2 used a separate dataset. "
            "The sixteen physical axons describe model width."
        ),
        required=(
            "mem_util_pct",
            "power_w",
            "gpu_temp_c",
            "sm_clock_mhz",
            "mem_clock_mhz",
        ),
        forbidden=(
            STALE_INPUT_CHANNELS_ROW,
            "Every figure quoted across [#2](https://github.com/rmems/Spikenaut-SNN/issues/2), "
            "[#3](https://github.com/rmems/Spikenaut-SNN/issues/3), "
            "[#4](https://github.com/rmems/Spikenaut-SNN/issues/4) and "
            "[#13](https://github.com/rmems/Spikenaut-SNN/issues/13) was measured on these five GPU sensors",
        ),
    ),
    Claim(
        name="neuromod-is-a-declared-dependency",
        why=(
            "Cargo.toml declares neuromod from crates.io. A published "
            "copy must name the crate and mark that Ecosystem row "
            "**Declared**. Omitting neuromod entirely, the old "
            "'Published, but not a dependency' wording, or a plain "
            "'crates.io dependency' without the Declared marker, would "
            "contradict the manifest."
        ),
        required=(
            "[`neuromod`]",
            (
                "| LIF engine, seeded stepping, R-STDP, neuromodulators, "
                "sparse GIF | **Declared**"
            ),
        ),
        forbidden=(
            "Published, but **not** a dependency",
            "| LIF engine, learning rules, neuromodulators | crates.io dependency |",
            "| LIF engine, learning rules, neuromodulators | **Declared**",
        ),
    ),
    Claim(
        name="limbic-critic-is-a-declared-dependency",
        why=(
            "Cargo.toml declares limbic-critic from crates.io. The model card "
            "must name its checked TD adapter and preserve signed dopamine."
        ),
        required=(
            "[`limbic-critic`]",
            "adapter | **Declared** from crates.io",
            "preserves signed TD dopamine",
        ),
        forbidden=(
            "limbic-critic is not a dependency",
            "limbic-critic discards negative TD dopamine",
        ),
    ),
    Claim(
        name="synaptic-wiring-is-a-declared-experiment",
        why=(
            "Cargo.toml declares synaptic-wiring from crates.io, but its mesh "
            "is a parallel recurrent experiment rather than the shipped bank."
        ),
        required=(
            "[`synaptic-wiring`]",
            "delayed propagation | **Declared** from crates.io",
            "parallel 16-neuron 12:4 recurrent proposal only",
        ),
        forbidden=(
            "synaptic-wiring replaces the shipped dense input matrix",
            "synaptic-wiring changes the .mem layout",
        ),
    ),
    Claim(
        name="corpus-ipc-is-typed-and-transport-free",
        why=(
            "Cargo.toml declares corpus-ipc with default features disabled. "
            "The card must not imply a running transport or an automatic "
            "mapping between different modulator vocabularies."
        ),
        required=(
            "[`corpus-ipc`]",
            "wire messages | **Declared** from crates.io with transport features disabled",
            "no ZMQ/server",
            "no invented mapping",
        ),
        forbidden=(
            "corpus-ipc transport features are enabled",
            "corpus-ipc runs a ZMQ server",
            "corpus-ipc automatically maps modulator vocabularies",
        ),
    ),
    Claim(
        name="plasticity-lab-is-optional-host-training",
        why=(
            "The optional trainer applies real deltas only to the synthetic "
            "host network. It is not an exp-025 checkpoint exporter or a "
            "replacement for the Julia sidecar."
        ),
        required=(
            "[`plasticity-lab`]",
            # The versioned crates.io link keeps this needle disjoint from
            # the silicon-bridge claim's "0.3.0": the self-test strips
            # required needles globally, so a shared substring would make one
            # claim's break trip both. The 0.3.0 pin also rejects a stale
            # 0.2.x card that still carries the crates.io link.
            "plasticity-lab`](https://crates.io/crates/plasticity-lab) 0.3.0",
            "optional feature `training`",
            "synthetic bank",
            "real weight deltas",
            "exports checked Q8.8 parameters through `silicon-bridge`",
            "without overwriting exp-025 artifacts or claiming parity",
            "Julia Distill sidecar remains the established trainer",
            "not a resumable training checkpoint",
        ),
        forbidden=(
            "plasticity-lab overwrites exp-025 artifacts",
            "plasticity-lab replaces the Julia Distill sidecar",
        ),
    ),
    Claim(
        name="silicon-bridge-is-checked-signed-export",
        why=(
            "The registry exporter now validates and encodes the shipped bank, "
            "including signed hidden and readout words, while the explicit "
            "readout transpose preserves the HDL address contract. UART and "
            "live parity remain separate evidence."
        ),
        required=(
            "[`silicon-bridge`]",
            # Keep the version attached to this crate's link: the self-test
            # strips required needles globally, and a bare "0.3.0" would also
            # break the plasticity-lab claim's versioned link.
            "[`silicon-bridge`](https://crates.io/crates/silicon-bridge) 0.3.0",
            "Checked signed Q8.8",
            "**Declared** from crates.io with default features disabled",
            "adapts KxN exporter order to NxK silicon-hdl order",
            "byte-for-byte",
            "UART feature stays disabled",
            "does not prove live UART or FPGA parity",
        ),
        forbidden=(
            "Dependency once published",
            "silicon-bridge UART is enabled",
            "silicon-bridge establishes live UART and FPGA parity",
            "adapts NxK exporter order to KxN silicon-hdl order",
        ),
    ),
    Claim(
        name="moved-repositories",
        why=(
            "silicon-bridge and silicon-hdl moved to the rmems owner; the "
            "Limen-Neural paths only 301-redirect."
        ),
        forbidden=(
            "Limen-Neural/silicon-bridge",
            "Limen-Neural/silicon-hdl",
        ),
    ),
    Claim(
        name="hardware-figures-unreproducible",
        why=(
            "No RTL, constraints, Vivado project or report is checked in, so a "
            "reader cannot regenerate the power and utilisation table from this "
            "artifact. Saying they are tool estimates, or mentioning 'no RTL' "
            "in the architecture introduction, is not the landed disclosure "
            "that every reported figure is unreproducible."
        ),
        required=(
            "unreproducible",
            "cannot regenerate",
        ),
    ),
    Claim(
        name="no-uncited-external-power-figure",
        why=(
            "A single-LIF-neuron milliwatt range was once attributed to "
            "'published Artix-7 work' with no citation -- an uncheckable claim "
            "added by the edit that removed uncheckable claims. The range "
            "itself is the unsupported figure, not only its attribution."
        ),
        forbidden=(
            "published Artix-7 work",
            "85-95 mW",
        ),
    ),
    Claim(
        name="eprop-ottt-identity-unassessed",
        why=(
            "The card once treated identical E-prop/OTTT gradients as an "
            "established cause of the weight ramp. No learning rule is "
            "implemented here, so that identity is unassessed -- a copy that "
            "omits the qualification still asserts a conclusion this artifact "
            "cannot support."
        ),
        required=(
            "unassessed",
            "neither confirm as a check that",
        ),
    ),
    Claim(
        name="hamming-measurement-not-a-gate",
        why=(
            "Issue #39 publishes float-vs-Q8.8 Hamming with its protocol. A "
            "copy that omits the harness, or that treats the number as a "
            "pass/fail gate, or that claims the Rust crate now runs the "
            "network, would undo the landed correction."
        ),
        required=(
            "measure_hamming.py",
            "keep-LIF",
            "deferred to [#20]",
        ),
        forbidden=(
            "Nothing here runs the network.",
        ),
    ),
    Claim(
        name="tier-a-stream-ready-not-axon-fill",
        why=(
            "Issue #20's 2026-09-13 mill records stream-READY axons 6/7/8 "
            "after gaming-telemetry#27, and DENY inventing axons 5/9. A copy "
            "that drops that board, reverses a verdict, or that treats "
            "encoder/decoder util as gpu_util_pct, would fill unused width "
            "the live bank still holds at zero. Required phrases bind each "
            "signal to its READY/BLOCKED verdict on the board, not merely "
            "the signal name somewhere in the card."
        ),
        # Phrases, not bare names: a reversed board (memory_used_mb BLOCKED,
        # gpu_util_pct READY) must fail even when every signal is still named.
        required=(
            "`memory_used_mb` | **READY**",
            "Each of `pcie_tx_kbps` and `pcie_rx_kbps` is independently **READY**",
            "`fan_speed_perc` | **CONDITIONAL READY**",
            "`gpu_util_pct` | **BLOCKED**",
            "`cpu_util_pct` | **BLOCKED**",
            "Do not substitute encoder/decoder util",
            "stream-candidate / projection TBD",
            "axon 7 stays unused (0)",
            "unused 5-15 stay 0",
            "Live bank remains exp-025 axons 0-4",
        ),
    ),
    Claim(
        name="output-row-decision-contract",
        why=(
            "Linear RM-1328 defines the Distill (comfort, temp, power) "
            "output-row -> decision contract. A copy that still says the "
            "readout has no contract, or that binds RM-1150's five-wide "
            "ALLOW/WARN/THROTTLE/PAUSE/YIELD_GPU list onto those three "
            "regression channels, would undo the landed honesty."
        ),
        required=(
            "(comfort, temp, power)",
            "replay_output_row",
            "lowest-index",
            "unbound",
            "RM-1150",
        ),
        forbidden=(
            "still without a decision contract",
            "still has no decision contract",
        ),
    ),
)


@dataclass(frozen=True)
class Failure:
    """One way a copy fell short of the manifest."""

    claim: str
    detail: str


def read_text(path: Path) -> str:
    """Read a card, or exit 2 naming what could not be read."""
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        print(f"could not read {path}: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


def _fold_dashes(text: str) -> str:
    """Treat en/em dashes as ASCII hyphens so a card cannot hide 85-95 mW."""
    return text.replace("\u2013", "-").replace("\u2014", "-")


def _required_failures(text: str, claim: Claim) -> Iterator[Failure]:
    for needle in claim.required:
        if needle not in text:
            yield Failure(claim.name, f"missing {needle!r}")


def _forbidden_failures(text: str, claim: Claim) -> Iterator[Failure]:
    for needle in claim.forbidden:
        if needle in text:
            yield Failure(claim.name, f"still carries {needle!r}")


def _unannotated_failures(text: str, claim: Claim) -> Iterator[Failure]:
    for stale, annotation in claim.forbidden_unless_same_line:
        for line in text.splitlines():
            if stale in line and annotation not in line:
                yield Failure(claim.name, f"still carries unannotated {stale!r}")
                break


def check(text: str, claims: tuple[Claim, ...] = CLAIMS) -> list[Failure]:
    """Every way `text` falls short of `claims`."""
    text = _fold_dashes(text)
    failures: list[Failure] = []
    for claim in claims:
        failures.extend(_required_failures(text, claim))
        failures.extend(_forbidden_failures(text, claim))
        failures.extend(_unannotated_failures(text, claim))
    return failures


def _manifest_count_matches(checked: int) -> bool:
    return checked == EXPECTED_CLAIMS


def _print_by_claim(failures: list[Failure]) -> None:
    by_claim: dict[str, list[str]] = {}
    for failure in failures:
        by_claim.setdefault(failure.claim, []).append(failure.detail)
    for claim in CLAIMS:
        details = by_claim.get(claim.name)
        if not details:
            continue
        print(f"\n  [{claim.name}]")
        for detail in details:
            print(f"    - {detail}")
        print(f"    why: {claim.why}")


def report(label: str, failures: list[Failure], checked: int) -> bool:
    """Print the verdict. Returns True when the copy is clean."""
    # A drifted manifest would report the wrong set of corrections, so refuse
    # that outcome rather than announce a verification that checked the
    # wrong thing.
    if not _manifest_count_matches(checked):
        print(
            f"FAIL {label}: manifest has {checked} claims, expected exactly "
            f"{EXPECTED_CLAIMS} -- refusing to report a clean card",
            file=sys.stderr,
        )
        return False

    if not failures:
        print(f"OK: {label} carries all {checked} landed corrections.")
        return True

    print(f"FAIL {label}: {len(failures)} problem(s) across {len({f.claim for f in failures})} claim(s).")
    _print_by_claim(failures)
    return False


def _strip_required(text: str, claim: Claim) -> str:
    broken = text
    for needle in claim.required:
        broken = broken.replace(needle, "")
        # check() folds en-dashes; isolation must strip the README form too.
        unfolded = needle.replace("-", "\u2013")
        if unfolded != needle:
            broken = broken.replace(unfolded, "")
    return broken


def _inject_forbidden(text: str, claim: Claim) -> str:
    extra = list(claim.forbidden)
    already = "\n".join(extra)
    for stale, _annotation in claim.forbidden_unless_same_line:
        if stale not in already:
            extra.append(stale)
    if not extra:
        return text
    return text + "".join(f"\n{needle}\n" for needle in extra)


def _isolation_variants(good: str, claim: Claim) -> list[str]:
    variants: list[str] = []
    if claim.required:
        variants.append(_strip_required(good, claim))
    if claim.forbidden or claim.forbidden_unless_same_line:
        variants.append(_inject_forbidden(good, claim))
    return variants


# Signal names the reversed-board case must keep, so the self-test proves
# verdict binding rather than a missing-name failure.
_TIER_A_SIGNAL_NAMES: tuple[str, ...] = (
    "memory_used_mb",
    "pcie_tx_kbps",
    "pcie_rx_kbps",
    "fan_speed_perc",
    "gpu_util_pct",
    "cpu_util_pct",
)

_TIER_A_CLAIM = "tier-a-stream-ready-not-axon-fill"

_CONTRADICTION_PROBES: dict[str, tuple[str, ...]] = {
    "limbic-critic-is-a-declared-dependency": (
        "limbic-critic is not a dependency",
        "limbic-critic discards negative TD dopamine",
    ),
    "synaptic-wiring-is-a-declared-experiment": (
        "synaptic-wiring replaces the shipped dense input matrix",
        "synaptic-wiring changes the .mem layout",
    ),
    "corpus-ipc-is-typed-and-transport-free": (
        "corpus-ipc transport features are enabled",
        "corpus-ipc runs a ZMQ server",
        "corpus-ipc automatically maps modulator vocabularies",
    ),
    "plasticity-lab-is-optional-host-training": (
        "plasticity-lab overwrites exp-025 artifacts",
        "plasticity-lab replaces the Julia Distill sidecar",
    ),
    "silicon-bridge-is-checked-signed-export": (
        "silicon-bridge UART is enabled",
        "silicon-bridge establishes live UART and FPGA parity",
        "adapts NxK exporter order to KxN silicon-hdl order",
    ),
}

# ASCII hyphens only -- tools/*.py must stay cp1252-safe (verify_q88 --self-test).
_REVERSED_TIER_A_BOARD: tuple[tuple[str, str], ...] = (
    ("`memory_used_mb` | **READY**", "`memory_used_mb` | **BLOCKED**"),
    (
        "Each of `pcie_tx_kbps` and `pcie_rx_kbps` is independently **READY**",
        "Each of `pcie_tx_kbps` and `pcie_rx_kbps` is independently **BLOCKED**",
    ),
    ("`fan_speed_perc` | **CONDITIONAL READY**", "`fan_speed_perc` | **BLOCKED**"),
    ("`gpu_util_pct` | **BLOCKED**", "`gpu_util_pct` | **READY**"),
    ("`cpu_util_pct` | **BLOCKED**", "`cpu_util_pct` | **READY**"),
    ("stay **BLOCKED**", "stay **READY**"),
    ("unused 5-15 stay 0", "unused 5-15 are filled"),
    ("Live bank remains exp-025 axons 0-4", "Live bank remains exp-025 axons 0-9"),
)


def _reversed_tier_a_board(good: str) -> str:
    """Keep every signal name; invert READY/BLOCKED so the board fails."""
    text = good
    for old, new in _REVERSED_TIER_A_BOARD:
        text = text.replace(old, new)
    return text


def _reversed_board_fails(good: str) -> bool:
    """True when a swapped READY/BLOCKED board fails this claim."""
    reversed_board = _reversed_tier_a_board(good)
    missing = [name for name in _TIER_A_SIGNAL_NAMES if name not in reversed_board]
    if missing:
        print(
            f"self-test: reversed board dropped {missing!r} -- cannot prove "
            "verdict binding",
            file=sys.stderr,
        )
        return False
    names = {failure.claim for failure in check(reversed_board)}
    if _TIER_A_CLAIM not in names:
        print(
            f"self-test: reversed Tier A board still passed {_TIER_A_CLAIM}",
            file=sys.stderr,
        )
        return False
    return True


def _contradiction_probes_fail(good: str) -> bool:
    """True when every explicit false claim trips its owning manifest claim."""
    for claim, probes in _CONTRADICTION_PROBES.items():
        for probe in probes:
            names = {failure.claim for failure in check(f"{good}\n{probe}\n")}
            if claim not in names:
                print(
                    f"self-test: contradiction {probe!r} did not trip {claim}",
                    file=sys.stderr,
                )
                return False
    return True


def _exercise_claim(good: str, claim: Claim) -> bool:
    """True when each isolation variant reports exactly this claim."""
    variants = _isolation_variants(good, claim)
    if not variants:
        print(f"self-test: {claim.name} has nothing to break", file=sys.stderr)
        return False
    for broken in variants:
        names = {failure.claim for failure in check(broken)}
        if names != {claim.name}:
            print(
                f"self-test: breaking {claim.name} reported {sorted(names)}",
                file=sys.stderr,
            )
            return False
    return True


def _with_stdio_silenced(fn):
    """Run `fn` with stdout/stderr discarded. Used by the manifest-count guard."""
    sink = io.StringIO()
    stderr, sys.stderr = sys.stderr, sink
    stdout, sys.stdout = sys.stdout, sink
    try:
        return fn()
    finally:
        sys.stderr, sys.stdout = stderr, stdout


def _guard_refuses(checked: int) -> bool:
    """True when report() refuses this count on an otherwise clean card."""
    return not _with_stdio_silenced(lambda: report("synthetic", [], checked=checked))


def self_test() -> bool:
    """Prove each claim can fail, and that the exact-count guard bites."""
    good = read_text(README)
    if check(good):
        print("self-test: the repository README does not satisfy its own manifest", file=sys.stderr)
        return False

    if check(good + "\nThe exp-025 cofire rate was measured on these five GPU sensors."):
        print("self-test: rejected accurate exp-025 attribution", file=sys.stderr)
        return False

    checked = 0
    for claim in CLAIMS:
        if not _exercise_claim(good, claim):
            return False
        checked += 1

    if checked != len(CLAIMS):
        print("self-test: did not exercise every claim", file=sys.stderr)
        return False

    if not _reversed_board_fails(good):
        return False

    if not _contradiction_probes_fail(good):
        return False

    # Wrong counts must refuse rather than pass. Their complaint is the
    # expected result here, so keep it off the console -- a self-test that
    # prints FAIL while succeeding trains readers to ignore the word.
    for wrong in (0, EXPECTED_CLAIMS - 1, EXPECTED_CLAIMS + 1):
        if not _guard_refuses(wrong):
            print(
                f"self-test: manifest count {wrong} reported clean "
                f"(expected exactly {EXPECTED_CLAIMS})",
                file=sys.stderr,
            )
            return False

    print(
        f"self-test: {checked} claims each fail when broken; "
        "contradictions and reversed Tier A board fail; exact manifest count enforced."
    )
    return True


def _card_label(path: Path) -> str:
    label = str(path)
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return label


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--card",
        type=Path,
        default=README,
        help="the copy to check (default: this repository's README.md)",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="prove each claim can fail, then exit",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        return 0 if self_test() else 1

    text = read_text(args.card)
    return 0 if report(_card_label(args.card), check(text), len(CLAIMS)) else 1


if __name__ == "__main__":
    sys.exit(main())
