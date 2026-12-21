"""PII never leaves the pipeline unredacted, in text or in audio."""

from __future__ import annotations

import numpy as np

from ctcspeech.pii import (
    detect,
    luhn_ok,
    mask_audio_frames,
    redact_turn,
    spoken_digits_to_text,
    vocative_names,
)
from ctcspeech.types import Role, TimeRange, Turn, Word


def make_turn(text: str) -> Turn:
    tokens = text.split()
    words = tuple(Word(TimeRange(i * 0.3, i * 0.3 + 0.25), tok) for i, tok in enumerate(tokens))
    return Turn(0, TimeRange(0.0, 0.3 * len(tokens)), "S2", Role.CUSTOMER, text, words)


def test_a_typed_phone_number_is_redacted_and_audit_logged():
    turn, redactions = redact_turn(make_turn("reach me on 999-123-4567 please"))
    assert "999-123-4567" not in turn.text
    assert "<PHONE_NUMBER>" in turn.text
    assert [r.category for r in redactions] == ["PHONE_NUMBER"]
    assert redact_turn(make_turn("no pii here"))[1] == ()


def test_digits_spoken_one_by_one_are_still_a_phone_number():
    text = "my number is four one five nine zero one two seven eight five now"
    assert spoken_digits_to_text(text).split()[3] == "4159012785"
    categories = [d.category for d in detect(text)]
    assert "PHONE_NUMBER" in categories
    original = make_turn(text)
    turn, redactions = redact_turn(original)
    assert "four one five" not in turn.text.lower()
    # the audit trail points at the words that uttered it, for audio masking
    assert redactions[0].word_indexes
    uttered = original.words[redactions[0].word_indexes[0]]
    assert uttered.span.start > 0.3 and "four" in uttered.text
    # and the persisted words carry no trace of the digits either
    assert all("four" not in w.text for w in turn.words)


def test_a_card_number_needs_to_pass_the_luhn_check_to_be_typed_as_one():
    assert luhn_ok("4111111111111111")
    assert not luhn_ok("1111111111111111")
    valid = [d.category for d in detect("my card is 4111 1111 1111 1111")]
    assert valid == ["CREDIT_CARD"]
    junk = [d.category for d in detect("my code is 1111 2222 3333 4445")]
    assert "CREDIT_CARD" not in junk


def test_a_wide_hit_wins_over_a_narrower_one_on_the_same_span():
    categories = [d.category for d in detect("id 4111 1111 1111 1111 end")]
    assert categories == ["CREDIT_CARD"]  # not NATIONAL_ID (12-digit Aadhaar shape)


def test_dates_and_amounts_are_not_treated_as_phone_numbers():
    assert detect("the charge was on 12/03/2026 for 1,200.00") == []


def test_email_and_iban_are_caught():
    # DE89 3704 0044 0532 0130 00 is the ISO 13616 mod-97 reference example
    categories = {d.category for d in detect("write to user@example.com or pay DE89370400440532013000")}
    assert {"EMAIL_ADDRESS", "IBAN"} <= categories
    # a reference code with the same shape but a broken checksum stays put
    assert "IBAN" not in {d.category for d in detect("ticket DE89370400440532013001")}


def test_name_detection_is_a_recall_tripwire_and_not_a_committed_label():
    hits = vocative_names("Thanks, Priya for holding the line")
    assert [h.text for h in hits] == ["Priya"]
    assert all(h.confidence < 0.5 for h in hits)


def test_audio_masking_silences_exactly_the_spoken_span():
    pcm = (np.ones(16000, dtype="<i2")).tobytes()  # 1 s of full-scale square-ish signal
    masked = np.frombuffer(mask_audio_frames(pcm, 16000, [(0.2, 0.5)]), dtype="<i2")
    assert masked[100] != 0
    assert int(np.abs(masked[int(0.22 * 16000):int(0.48 * 16000)]).sum()) == 0
    assert masked[int(0.6 * 16000)] != 0


def test_beep_mode_leaves_an_audible_marker_of_the_removal():
    pcm = (np.ones(16000, dtype="<i2")).tobytes()
    beeped = np.frombuffer(mask_audio_frames(pcm, 16000, [(0.2, 0.5)], mode="beep"), dtype="<i2")
    span = beeped[int(0.2 * 16000) + 40:int(0.5 * 16000) - 40]  # past both ramps
    assert int(np.abs(span).max()) > 1000          # a tone, not silence
    assert abs(int(beeped[int(0.2 * 16000)])) < 100  # 5 ms ramp, no click
    assert int(beeped[int(0.5 * 16000) + 10]) == 1   # untouched outside the span
    try:
        mask_audio_frames(pcm, 16000, [(0.0, 0.1)], mode="noise")
    except ValueError as exc:
        assert "noise" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("unknown mask mode should raise")
