"""
Pengujian Terpisah untuk Multi-Level Drowsiness Warning System (13 Skenario)
Tidak mengubah bobot model YOLO26 maupun menjalankan webcam secara otomatis.
"""

import time
import unittest

from warning_system import (
    AsyncTTSManager,
    DrowsinessWarningManager,
    WarningConfig,
    WarningLevel,
)


class TestMultiLevelWarningSystem(unittest.TestCase):
    def setUp(self) -> None:
        self.spoken_messages = []
        self.tts = AsyncTTSManager(repeat_count=3, pause_sec=0.05)
        # Override agar pengujian cepat & deterministik tanpa audio blocking
        orig_speak = self.tts.speak_async

        def patched_speak(text, repeat=None, pause_sec=None, speak_fn=None):
            return orig_speak(
                text,
                repeat=repeat,
                pause_sec=pause_sec,
                speak_fn=lambda msg: self.spoken_messages.append(msg),
            )

        self.tts.speak_async = patched_speak  # type: ignore
        self.cfg = WarningConfig()
        self.mgr = DrowsinessWarningManager(config=self.cfg, tts_manager=self.tts)

    def test_01_normal_condition(self) -> None:
        lvl = self.mgr.update(now=10.0, face_detected=True, any_eye_detected=True, both_eyes_closed=False, is_yawning=False)
        self.assertEqual(lvl, WarningLevel.NORMAL)

    def test_02_first_drowsy_event_triggers_warning_1(self) -> None:
        self.mgr.update(now=10.0, face_detected=True, any_eye_detected=True, both_eyes_closed=True, is_yawning=False)
        lvl = self.mgr.update(now=12.1, face_detected=True, any_eye_detected=True, both_eyes_closed=True, is_yawning=False)
        self.assertEqual(lvl, WarningLevel.WARNING_1)
        self.assertTrue(self.mgr.is_warning1_banner_active(12.1))

    def test_03_closed_under_10s_does_not_trigger_warning_2(self) -> None:
        self.mgr.update(now=10.0, face_detected=True, any_eye_detected=True, both_eyes_closed=True, is_yawning=False)
        lvl = self.mgr.update(now=19.5, face_detected=True, any_eye_detected=True, both_eyes_closed=True, is_yawning=False)
        self.assertEqual(lvl, WarningLevel.WARNING_1)
        self.assertNotEqual(lvl, WarningLevel.WARNING_2)

    def test_04_closed_10s_triggers_warning_2_and_tts_3x(self) -> None:
        self.mgr.update(now=10.0, face_detected=True, any_eye_detected=True, both_eyes_closed=True, is_yawning=False)
        lvl = self.mgr.update(now=20.1, face_detected=True, any_eye_detected=True, both_eyes_closed=True, is_yawning=False)
        self.assertEqual(lvl, WarningLevel.WARNING_2)
        self.assertIn("10 detik", self.mgr.reason)
        time.sleep(0.3)
        self.assertEqual(len(self.spoken_messages), 3)

    def test_05_eyes_open_before_10s_resets_duration(self) -> None:
        self.mgr.update(now=10.0, face_detected=True, any_eye_detected=True, both_eyes_closed=True, is_yawning=False)
        self.mgr.update(now=15.0, face_detected=True, any_eye_detected=True, both_eyes_closed=True, is_yawning=False)
        self.assertGreaterEqual(self.mgr.closed_duration, 5.0)
        # Mata terbuka melewati blink_grace_sec (0.25s)
        self.mgr.update(now=15.5, face_detected=True, any_eye_detected=True, both_eyes_closed=False, is_yawning=False)
        self.mgr.update(now=15.9, face_detected=True, any_eye_detected=True, both_eyes_closed=False, is_yawning=False)
        self.assertEqual(self.mgr.closed_duration, 0.0)

    def test_06_yawn_4_times_in_60s_does_not_trigger_warning_2(self) -> None:
        t = 10.0
        for _ in range(4):
            self.mgr.update(now=t, face_detected=True, any_eye_detected=True, both_eyes_closed=False, is_yawning=True)
            self.mgr.update(now=t + 0.5, face_detected=True, any_eye_detected=True, both_eyes_closed=False, is_yawning=False)
            t += 3.0
        self.assertEqual(self.mgr.yawn_count_60s, 4)
        self.assertEqual(self.mgr.level, WarningLevel.NORMAL)

    def test_07_yawn_5_times_in_60s_triggers_warning_2_directly(self) -> None:
        t = 10.0
        for _ in range(5):
            self.mgr.update(now=t, face_detected=True, any_eye_detected=True, both_eyes_closed=False, is_yawning=True)
            self.mgr.update(now=t + 0.5, face_detected=True, any_eye_detected=True, both_eyes_closed=False, is_yawning=False)
            t += 3.0
        self.assertEqual(self.mgr.yawn_count_60s, 5)
        self.assertEqual(self.mgr.level, WarningLevel.WARNING_2)
        self.assertIn("5 kali menguap", self.mgr.reason)

    def test_08_single_yawn_across_multiple_frames_counted_once(self) -> None:
        for i in range(15):
            self.mgr.update(now=10.0 + i * 0.1, face_detected=True, any_eye_detected=True, both_eyes_closed=False, is_yawning=True)
        self.assertEqual(self.mgr.yawn_count_60s, 1)

    def test_09_new_drowsy_event_after_warning_2_triggers_warning_3(self) -> None:
        # Masuk Warning 2 via 10s mata tertutup
        self.mgr.update(now=10.0, face_detected=True, any_eye_detected=True, both_eyes_closed=True, is_yawning=False)
        self.mgr.update(now=20.2, face_detected=True, any_eye_detected=True, both_eyes_closed=True, is_yawning=False)
        self.assertEqual(self.mgr.level, WarningLevel.WARNING_2)

        # Mata kembali terbuka (episode selesai)
        self.mgr.update(now=21.0, face_detected=True, any_eye_detected=True, both_eyes_closed=False, is_yawning=False)
        self.mgr.update(now=21.5, face_detected=True, any_eye_detected=True, both_eyes_closed=False, is_yawning=False)

        # Kejadian kantuk baru setelah cooldown
        self.mgr.update(now=26.0, face_detected=True, any_eye_detected=True, both_eyes_closed=True, is_yawning=False)
        lvl = self.mgr.update(now=28.5, face_detected=True, any_eye_detected=True, both_eyes_closed=True, is_yawning=False)
        self.assertEqual(lvl, WarningLevel.WARNING_3)

    def test_10_same_episode_does_not_retrigger_every_frame(self) -> None:
        self.mgr.update(now=10.0, face_detected=True, any_eye_detected=True, both_eyes_closed=True, is_yawning=False)
        self.mgr.update(now=20.2, face_detected=True, any_eye_detected=True, both_eyes_closed=True, is_yawning=False)
        self.assertEqual(self.mgr.level, WarningLevel.WARNING_2)
        # Tetap tertutup pada episode yang sama -> tidak boleh langsung loncat ke Warning 3
        lvl = self.mgr.update(now=25.0, face_detected=True, any_eye_detected=True, both_eyes_closed=True, is_yawning=False)
        self.assertEqual(lvl, WarningLevel.WARNING_2)
        self.assertEqual(self.mgr.warning2_tts_triggers, 1)

    def test_11_tts_repeats_exactly_3_times_and_non_blocking(self) -> None:
        t0 = time.monotonic()
        tts_local = AsyncTTSManager(repeat_count=3, pause_sec=0.05)
        calls = []
        started = tts_local.speak_async("Tes", speak_fn=lambda m: (calls.append(m), time.sleep(0.05)))
        elapsed_call = time.monotonic() - t0
        self.assertTrue(started)
        self.assertLess(elapsed_call, 0.05)  # Tidak memblokir loop utama
        time.sleep(0.35)
        self.assertEqual(len(calls), 3)

    def test_12_warning_3_reset_requires_confirmation_and_contact_sim(self) -> None:
        self.mgr.level = WarningLevel.WARNING_3
        msg_call = self.mgr.contact.request_call_confirmation()
        self.assertIn("081378842129", msg_call)
        sim = self.mgr.contact.confirm_call_simulation()
        self.assertIn("Panggilan ke 081378842129 siap dilakukan", sim)

        msg_reset = self.mgr.contact.request_reset_confirmation()
        self.assertEqual(self.mgr.contact.pending_action, "RESET")
        self.assertIn("Konfirmasi", msg_reset)
        self.mgr.confirm_safe_stop_reset()
        self.assertEqual(self.mgr.level, WarningLevel.NORMAL)
        self.assertEqual(self.mgr.closed_duration, 0.0)
        self.assertEqual(self.mgr.yawn_count_60s, 0)

    def test_13_missing_face_or_eyes_not_counted_as_closed(self) -> None:
        lvl = self.mgr.update(now=10.0, face_detected=False, any_eye_detected=False, both_eyes_closed=False, is_yawning=False)
        self.assertEqual(lvl, WarningLevel.NORMAL)
        self.assertEqual(self.mgr.closed_duration, 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
