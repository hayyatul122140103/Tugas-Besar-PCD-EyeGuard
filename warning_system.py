"""
Modul Multi-Level Drowsiness Warning System (Warning 1, 2, 3)
- State Management: NORMAL -> WARNING_1 -> WARNING_2 -> WARNING_3
- Penghitungan durasi mata tertutup berbasis time.monotonic()
- Rolling time window 60 detik untuk transisi kejadian menguap
- Text-to-Speech (TTS) lokal/offline asynchronous (Windows SAPI / pyttsx3)
- Simulasi panggilan kontak darurat dengan konfirmasi pengguna
"""

import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Deque, Optional, Tuple


class WarningLevel(str, Enum):
    NORMAL = "NORMAL"
    WARNING_1 = "WARNING_1"
    WARNING_2 = "WARNING_2"
    WARNING_3 = "WARNING_3"


@dataclass
class WarningConfig:
    contact_number: str = "081378842129"
    drowsy_event_closed_sec: float = 2.0
    warning1_display_sec: float = 5.0
    warning2_closed_sec: float = 10.0
    warning2_yawn_count: int = 5
    yawn_window_sec: float = 60.0
    yawn_cooldown_sec: float = 2.0
    blink_grace_sec: float = 0.25
    event_cooldown_sec: float = 3.0
    tts_repeat_count: int = 3
    tts_pause_sec: float = 1.5


class AsyncTTSManager:
    """
    Pengelola Text-to-Speech lokal/offline secara asynchronous.
    Menjamin suara tidak bertumpuk dan tidak menghambat FPS webcam.
    """

    def __init__(self, repeat_count: int = 3, pause_sec: float = 1.5) -> None:
        self.repeat_count = repeat_count
        self.pause_sec = pause_sec
        self._lock = threading.Lock()
        self._is_speaking = False
        self._stop_event = threading.Event()
        self.last_error: Optional[str] = None
        self.spoken_count_last_run: int = 0

    @property
    def is_speaking(self) -> bool:
        return self._is_speaking

    def speak_async(
        self,
        text: str,
        repeat: Optional[int] = None,
        pause_sec: Optional[float] = None,
        speak_fn: Optional[Callable[[str], None]] = None,
    ) -> bool:
        """Memulai ucapan di background thread tanpa memblokir loop utama."""
        with self._lock:
            if self._is_speaking:
                return False
            self._is_speaking = True
            self._stop_event.clear()

        reps = self.repeat_count if repeat is None else repeat
        gap = self.pause_sec if pause_sec is None else pause_sec
        fn = speak_fn if speak_fn is not None else self._speak_offline_once

        def _worker() -> None:
            count = 0
            try:
                for i in range(reps):
                    if self._stop_event.is_set():
                        break
                    fn(text)
                    count += 1
                    if i < reps - 1 and gap > 0 and not self._stop_event.is_set():
                        self._stop_event.wait(gap)
                self.last_error = None
            except Exception as exc:
                self.last_error = f"TTS gagal: {exc}"
            finally:
                self.spoken_count_last_run = count
                with self._lock:
                    self._is_speaking = False

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        return True

    def stop(self) -> None:
        self._stop_event.set()

    @staticmethod
    def _speak_offline_once(text: str) -> None:
        """Mengucapkan teks menggunakan pyttsx3 jika tersedia, atau Windows System.Speech."""
        try:
            import pyttsx3  # type: ignore

            engine = pyttsx3.init()
            engine.say(text)
            engine.runAndWait()
            engine.stop()
            return
        except ImportError:
            pass

        safe_text = text.replace("'", "''")
        ps_cmd = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$s.Speak('{safe_text}')"
        )
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
            timeout=20,
        )


class ContactAlertService:
    """
    Layanan simulasi kontak darurat.
    Dirancang modular agar nantinya dapat dihubungkan ke gateway panggilan/SMS
    dengan persetujuan eksplisit pengguna.
    """

    def __init__(self, contact_number: str = "081378842129") -> None:
        self.contact_number = contact_number
        self.pending_action: Optional[str] = None  # "CALL" | "RESET" | None
        self.status_message: str = ""

    def request_call_confirmation(self) -> str:
        self.pending_action = "CALL"
        self.status_message = f"Konfirmasi: Hubungi {self.contact_number}?"
        return self.status_message

    def confirm_call_simulation(self) -> str:
        self.pending_action = None
        self.status_message = f"SIMULASI: Panggilan ke {self.contact_number} siap dilakukan"
        return self.status_message

    def request_reset_confirmation(self) -> str:
        self.pending_action = "RESET"
        self.status_message = "Konfirmasi: Sudah berhenti aman & reset?"
        return self.status_message

    def cancel_action(self) -> str:
        self.pending_action = None
        self.status_message = "Aksi dibatalkan. Tetap dalam status darurat."
        return self.status_message

    def clear(self) -> None:
        self.pending_action = None
        self.status_message = ""


class DrowsinessWarningManager:
    """State machine peringatan bertingkat (NORMAL, WARNING_1, WARNING_2, WARNING_3)."""

    def __init__(
        self,
        config: Optional[WarningConfig] = None,
        tts_manager: Optional[AsyncTTSManager] = None,
        contact_service: Optional[ContactAlertService] = None,
    ) -> None:
        self.cfg = config or WarningConfig()
        self.tts = tts_manager or AsyncTTSManager(
            repeat_count=self.cfg.tts_repeat_count,
            pause_sec=self.cfg.tts_pause_sec,
        )
        self.contact = contact_service or ContactAlertService(self.cfg.contact_number)

        self.level: WarningLevel = WarningLevel.NORMAL
        self.reason: str = ""

        # Pelacakan durasi mata tertutup
        self._closed_start_time: Optional[float] = None
        self._open_grace_start: Optional[float] = None
        self.closed_duration: float = 0.0

        # Pelacakan menguap (transisi + rolling window 60 detik)
        self._was_yawning: bool = False
        self._yawn_start_time: Optional[float] = None
        self.yawn_duration: float = 0.0
        self._last_yawn_event_time: float = -1e9
        self.yawn_timestamps: Deque[float] = deque()

        # Pelacakan kejadian kantuk diskrit & cooldown antar kejadian
        self._in_drowsy_episode: bool = False
        self._last_event_trigger_time: float = -1e9
        self._episode_triggered_level: bool = False

        # Durasi tampilan Warning 1
        self.warning1_triggered_at: Optional[float] = None
        self.warning2_tts_triggers: int = 0

    @property
    def yawn_count_60s(self) -> int:
        return len(self.yawn_timestamps)

    def _prune_yawn_window(self, now: float) -> None:
        cutoff = now - self.cfg.yawn_window_sec
        while self.yawn_timestamps and self.yawn_timestamps[0] < cutoff:
            self.yawn_timestamps.popleft()

    def update(
        self,
        now: float,
        face_detected: bool,
        any_eye_detected: bool,
        both_eyes_closed: bool,
        is_yawning: bool,
    ) -> WarningLevel:
        """
        Memperbarui state peringatan berdasarkan kondisi frame saat ini dan timestamp monotonic.
        """
        # 1. Hitung durasi mata tertutup (jangan anggap tertutup jika mata/wajah tidak terdeteksi)
        if face_detected and any_eye_detected:
            if both_eyes_closed:
                if self._closed_start_time is None:
                    self._closed_start_time = now
                self._open_grace_start = None
                self.closed_duration = now - self._closed_start_time
            else:
                # Mata terdeteksi terbuka: reset hanya setelah melewati blink grace
                if self._closed_start_time is not None:
                    if self._open_grace_start is None:
                        self._open_grace_start = now
                    if (now - self._open_grace_start) >= self.cfg.blink_grace_sec:
                        self._closed_start_time = None
                        self._open_grace_start = None
                        self.closed_duration = 0.0
        else:
            # Wajah/mata tidak terdeteksi: jangan tambah durasi, jangan reset sebelum terbuka
            if self._closed_start_time is not None and not face_detected:
                self._open_grace_start = None

        # 2. Hitung kejadian menguap (transisi False -> True + cooldown + rolling window 60s)
        self._prune_yawn_window(now)
        if face_detected and is_yawning:
            if self._yawn_start_time is None:
                self._yawn_start_time = now
            self.yawn_duration = now - self._yawn_start_time

            if not self._was_yawning and (now - self._last_yawn_event_time) >= self.cfg.yawn_cooldown_sec:
                self.yawn_timestamps.append(now)
                self._last_yawn_event_time = now
                self._prune_yawn_window(now)
            self._was_yawning = True
        else:
            self._was_yawning = False
            self._yawn_start_time = None
            self.yawn_duration = 0.0

        # 3. Deteksi kejadian kantuk diskrit (bukan setiap frame)
        is_drowsy_now = (
            self.closed_duration >= self.cfg.drowsy_event_closed_sec
            or (self.yawn_duration >= 1.5 and self.closed_duration >= 0.8)
        )
        new_drowsy_event = False
        if is_drowsy_now:
            if not self._in_drowsy_episode:
                self._in_drowsy_episode = True
                if (now - self._last_event_trigger_time) >= self.cfg.event_cooldown_sec:
                    new_drowsy_event = True
                    self._last_event_trigger_time = now
        else:
            self._in_drowsy_episode = False
            self._episode_triggered_level = False

        # 4. Kondisi pemicu Warning 2 (OR logic)
        w2_by_eyes = self.closed_duration >= self.cfg.warning2_closed_sec
        w2_by_yawn = self.yawn_count_60s >= self.cfg.warning2_yawn_count
        w2_condition = w2_by_eyes or w2_by_yawn

        # 5. State Machine Transisi Level Warning
        if self.level == WarningLevel.NORMAL:
            if w2_condition:
                self._activate_warning_2(w2_by_eyes, w2_by_yawn)
                self._episode_triggered_level = True
            elif new_drowsy_event and not self._episode_triggered_level:
                self.level = WarningLevel.WARNING_1
                self.reason = "Terdeteksi kantuk awal (mata tertutup berkelanjutan)."
                self.warning1_triggered_at = now
                self._episode_triggered_level = True

        elif self.level == WarningLevel.WARNING_1:
            if w2_condition:
                self._activate_warning_2(w2_by_eyes, w2_by_yawn)
                self._episode_triggered_level = True

        elif self.level == WarningLevel.WARNING_2:
            if new_drowsy_event and not self._episode_triggered_level:
                self.level = WarningLevel.WARNING_3
                self.reason = "Kantuk berulang setelah Peringatan 2."
                self._episode_triggered_level = True

        elif self.level == WarningLevel.WARNING_3:
            # Tetap di Warning 3 sampai pengguna konfirmasi berhenti aman
            pass

        return self.level

    def _activate_warning_2(self, by_eyes: bool, by_yawn: bool) -> None:
        self.level = WarningLevel.WARNING_2
        if by_eyes and by_yawn:
            self.reason = (
                f"Mata tertutup selama {int(self.cfg.warning2_closed_sec)} detik "
                f"& terdeteksi {self.cfg.warning2_yawn_count} kali menguap dalam 60 detik."
            )
        elif by_eyes:
            self.reason = f"Mata tertutup selama {int(self.cfg.warning2_closed_sec)} detik."
        else:
            self.reason = f"Terdeteksi {self.cfg.warning2_yawn_count} kali menguap dalam 60 detik."

        self.warning2_tts_triggers += 1
        self.tts.speak_async("Kamu lelah. Harap tepikan mobil di tempat yang aman.")

    def is_warning1_banner_active(self, now: float) -> bool:
        if self.level != WarningLevel.WARNING_1 or self.warning1_triggered_at is None:
            return False
        return (now - self.warning1_triggered_at) <= self.cfg.warning1_display_sec

    def confirm_safe_stop_reset(self) -> None:
        """Mereset sistem ke NORMAL setelah pengguna mengonfirmasi sudah berhenti aman."""
        self.tts.stop()
        self.level = WarningLevel.NORMAL
        self.reason = ""
        self._closed_start_time = None
        self._open_grace_start = None
        self.closed_duration = 0.0
        self._was_yawning = False
        self._yawn_start_time = None
        self.yawn_duration = 0.0
        self.yawn_timestamps.clear()
        self._in_drowsy_episode = False
        self._episode_triggered_level = False
        self.warning1_triggered_at = None
        self.contact.clear()

    def get_level_color_bgr(self) -> Tuple[int, int, int]:
        if self.level == WarningLevel.NORMAL:
            return (0, 200, 0)      # Hijau
        if self.level == WarningLevel.WARNING_1:
            return (0, 230, 255)    # Kuning
        if self.level == WarningLevel.WARNING_2:
            return (0, 140, 255)    # Oranye
        return (0, 0, 255)          # Merah
