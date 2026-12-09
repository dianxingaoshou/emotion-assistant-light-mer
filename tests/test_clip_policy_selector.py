import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.mark.parametrize(("enabled", "policy", "expected"), [
    (True, "light_mer_legacy_guarded", "combined"),
    (True, "light_mer", "light_mer"), (False, "light_mer", "original"),
    (True, "cmma_segment_supervised", "teacher"), (True, False, "v1"), (True, True, "v2"),
    (True, "teacher_targeted_review", "targeted"),
])
def test_file_selector_routes_policy_without_enabling_transcription(monkeypatch, tmp_path, enabled, policy, expected):
    from PySide6.QtWidgets import QApplication
    from emotion_assistant import local_media_widgets

    app = QApplication.instance() or QApplication([])
    page = local_media_widgets.LocalMediaPage()
    calls = []
    stub = {"kind": "video", "mode": "unavailable", "valid_count": 0,
            "sampled_count": 0, "scores": None, "reasons": {}}

    def original(path, **options):
        assert "adaptive" not in options and not options["transcribe"]
        calls.append("original")
        return stub

    def classify(path, *, adaptive=False, teacher=False, cascade=False, light_mer=False, combined=False, **options):
        assert not options["transcribe"]
        if light_mer:
            assert not teacher and not cascade and "review_mode" not in options
            calls.append("combined" if combined else "light_mer")
        elif cascade:
            calls.append("cascade")
        elif teacher:
            calls.append(options.get("review_mode", "teacher"))
        else:
            calls.append("v2" if adaptive else "v1")
        return stub

    monkeypatch.setattr(local_media_widgets, "analyze_media", original)
    monkeypatch.setattr(local_media_widgets, "analyze_foundation_media", classify)
    page.show()
    try:
        assert page.foundation.isChecked() and not page.foundation_policy.isHidden()
        assert page.foundation_policy.currentData() == local_media_widgets.LIGHT_MER_GUARDED_ROUTE
        assert page.foundation_policy.findData("uemo_teacher_cascade") == -1
        assert page.foundation_policy.findData("uemo_teacher_cascade_review") == -1
        page.foundation.setChecked(enabled)
        assert page.foundation_policy.isHidden() != enabled
        page.foundation_policy.setCurrentIndex(page.foundation_policy.findData(policy))
        assert page.start_file(tmp_path / "输入.mp4") and not page.foundation_policy.isEnabled()
        deadline = time.monotonic() + 5
        while page._worker is not None and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(.005)
        assert page._worker is None and page.foundation_policy.isEnabled()
        assert calls == [expected] and page.result == stub
    finally:
        page.close()
        app.processEvents()


@pytest.mark.parametrize(("route", "title"), [
    ("light_mer_only", "Light-MER"), ("light_mer_legacy_guarded", "Light-MER＋旧教师"),
])
def test_light_mer_file_result_does_not_read_legacy_timeline_fields(route, title):
    from PySide6.QtWidgets import QApplication
    from emotion_assistant import local_media_widgets

    app = QApplication.instance() or QApplication([])
    page = local_media_widgets.LocalMediaPage()
    try:
        page.result = {"kind": "video", "duration_s": 2.8, "foundation_clip": {
            "model": "light-mer-stage2", "route": route, "status": "ok", "label": "neutral",
            "scores": {"negative": .15, "neutral": .7, "positive": .15}, "used_modalities": ["audio", "visual"],
            "timing": {"total_s": 1.2},
        }}
        page._show_summary()
        assert page.status.text() == f"检测完成 · {title}"
        assert "Light-MER" in page.clip_readout.text() and "中性" in page.clip_readout.text()
        assert "片段 2.8 秒" in page.details.text() and "识别用时 1.20 秒" in page.details.text()
    finally:
        page.close()
        app.processEvents()
