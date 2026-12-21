"""Tests for library/suggest.py: configuration errors / warnings and role suggestions."""

from __future__ import annotations

from llmrouter.library.suggest import (
    LibraryModel,
    check_config,
    likely_role,
    suggest_roles,
)

PATTERNS = ["math", "mathstral", "wizardmath"]
MATH = LibraryModel(1, "qwen2-math:7b", None, 0.1, 0.1)
SMALL = LibraryModel(2, "llama3.1:8b", 2, 0.05, 0.08)
MID = LibraryModel(3, "mixtral:8x7b", 4, 0.3, 0.3)
STRONG = LibraryModel(4, "llama3.3:70b", 5, 0.6, 0.8)


def test_price_is_mean_of_input_and_output() -> None:
    assert STRONG.price == 0.7
    assert LibraryModel(9, "x").price is None


def test_three_roles_ok() -> None:
    check = check_config({"math": MATH, "small": SMALL, "strong": STRONG}, 25, n_tiers=5)
    assert check.ok and check.gate_on and check.router_on
    assert check.warnings == [] and check.notes == []


def test_mandatory_errors_come_from_role_config() -> None:
    assert not check_config({}, 25).ok
    assert "general model" in check_config({"math": MATH}, 25).errors[0]
    # Small tier must be below Strong tier.
    assert "lower" in check_config({"small": STRONG, "strong": SMALL}, 25).errors[0]
    # Small + Strong need tiers.
    no_tier = LibraryModel(5, "unknown", None)
    assert "tier" in check_config({"small": no_tier, "strong": STRONG}, 25).errors[0]


def test_tier_outside_router_range_is_an_error() -> None:
    check = check_config({"small": SMALL, "strong": STRONG}, 25, n_tiers=3)
    assert any("1..3" in error for error in check.errors)


def test_warnings() -> None:
    close = check_config({"small": MID, "strong": STRONG}, 25)
    assert close.ok and any("1 tier" in w for w in close.warnings)
    pricey_small = LibraryModel(6, "pricey", 2, 2.0, 2.0)
    swapped = check_config({"small": pricey_small, "strong": STRONG}, 25)
    assert any("vừa mạnh hơn vừa rẻ hơn" in w for w in swapped.warnings)
    same_price = LibraryModel(7, "same", 2, 0.6, 0.8)
    assert any(
        "không rẻ hơn" in w
        for w in check_config({"small": same_price, "strong": STRONG}, 25).warnings
    )
    pricey_math = LibraryModel(8, "wizardmath", None, 5.0, 5.0)
    assert any(
        "Math không rẻ" in w
        for w in check_config({"math": pricey_math, "strong": STRONG}, 25).warnings
    )


def test_notes_for_one_model_and_missing_prices() -> None:
    one = check_config({"strong": STRONG}, 25)
    assert one.ok and not one.gate_on and not one.router_on
    assert any("chỉ một model" in note for note in one.notes)
    unpriced = LibraryModel(9, "free", 5)
    assert any("chưa có giá" in n for n in check_config({"strong": unpriced}, 25).notes)


def test_likely_role() -> None:
    assert likely_role(MATH, 5, PATTERNS) == "math"
    assert likely_role(STRONG, 5, PATTERNS) == "strong"
    assert likely_role(MID, 5, PATTERNS) == "strong"
    assert likely_role(SMALL, 5, PATTERNS) == "small"
    assert likely_role(LibraryModel(9, "x", None), 5, PATTERNS) is None


def test_suggest_roles_picks_gap_and_price() -> None:
    cheap_strong_tier = LibraryModel(10, "cheap-70b", 5, 0.5, 0.5)
    choice, reasons = suggest_roles([MATH, SMALL, MID, STRONG, cheap_strong_tier], PATTERNS)
    # Strong: highest tier, cheapest of the tier-5 models; Small: cheapest >= 2 tiers lower.
    assert choice == {"math": MATH.id, "small": SMALL.id, "strong": cheap_strong_tier.id}
    assert len(reasons) == 3


def test_suggest_roles_without_gap_or_general_models() -> None:
    choice, reasons = suggest_roles([MID, STRONG], PATTERNS)
    assert choice["small"] == MID.id and "không model nào thấp hơn 2 tier" in reasons[-1]
    choice, reasons = suggest_roles([MATH], PATTERNS)
    assert choice == {"math": None, "small": None, "strong": None}
    choice, _ = suggest_roles([], PATTERNS)
    assert set(choice.values()) == {None}
    choice, _ = suggest_roles([STRONG], PATTERNS)
    assert choice["strong"] == STRONG.id and choice["small"] is None
