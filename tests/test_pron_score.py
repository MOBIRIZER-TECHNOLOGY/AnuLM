"""Pronunciation step 1: the pure parts (words, pauses), on the same signals as the app's PronTest.kt,
so the PC and phone twins agree."""
import numpy as np

from anulm.inference.pron_score import pauses, words_of


def tone(s):
    return (0.3 * np.sin(np.arange(int(s * 16000)) * 0.05)).astype(np.float32)


def quiet(s):
    return np.where(np.arange(int(s * 16000)) % 2 == 0, 0.001, -0.001).astype(np.float32)


def test_words_are_lowercase_with_apostrophes():
    assert words_of("I'm fine, thank you.") == ["i'm", "fine", "thank", "you"]
    assert words_of("WE CALL IT BEAR") == ["we", "call", "it", "bear"]
    assert words_of("…!") == []


def test_a_long_silence_inside_speech_is_a_pause():
    a = np.concatenate([quiet(0.5), tone(0.6), quiet(0.8), tone(0.6), quiet(0.1), tone(0.4), quiet(0.5)])
    p = pauses(a, 3)
    assert p["pauses"] == 1                        # 0.8 s counts; 0.1 s does not; edges do not
    assert abs(p["longest_pause"] - 0.8) <= 0.041
    assert abs(p["speech_s"] - 2.5) <= 0.05


def test_silence_has_no_pauses():
    assert pauses(np.zeros(16000, np.float32), 0)["pauses"] == 0
    assert pauses(np.zeros(10, np.float32), 0)["pauses"] == 0
