from eyeguard.temporal import perclos, classify_sequence, video_label, NORMAL, DROWSY, CRITICAL
from eyeguard.config import TemporalConfig

CFG = TemporalConfig(window=30, fps=30)


def test_perclos_formula():
    assert perclos([True] * 3 + [False] * 7) == 0.3
    assert perclos([]) == 0.0


def test_normal_blinks_do_not_trigger():
    seq = ([False] * 25 + [True] * 3 + [False] * 2) * 4   # kedipan 0,1 dtk, PERCLOS ~0,1
    assert video_label(classify_sequence(seq, CFG)) == NORMAL


def test_moderate_perclos_is_drowsy():
    seq = [False] * 30 + ([True] * 3 + [False] * 7) * 6      # PERCLOS 0,30 -> 0,25 <= P < 0,40
    assert video_label(classify_sequence(seq, CFG)) == DROWSY


def test_long_closure_is_critical():
    seq = [False] * 30 + [True] * 50                          # 1,67 dtk > 1,5 dtk
    assert video_label(classify_sequence(seq, CFG)) == CRITICAL


def test_duration_rule_with_longer_window():
    # Dengan jendela 30 frame @30 fps, penutupan > 0,5 dtk sudah membuat PERCLOS >= 0,40 (Kritis);
    # aturan durasi 0,5 dtk baru berperan bila jendela lebih panjang (mis. 90 frame).
    cfg = TemporalConfig(window=90, fps=30)
    seq = [False] * 90 + [True] * 17                          # 0,57 dtk, PERCLOS 0,19
    assert video_label(classify_sequence(seq, cfg)) == DROWSY


def test_high_perclos_critical():
    seq = ([True] * 5 + [False] * 7) * 6                   # PERCLOS ~0,42 tanpa penutupan panjang
    assert video_label(classify_sequence(seq, CFG)) == CRITICAL
