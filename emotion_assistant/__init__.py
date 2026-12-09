"""Local, opt-in desktop observation and self-regulation prototype."""

from .paths import ROOT, STATE_ROOT


# Load local integration modules after the released desktop modules.
if STATE_ROOT != ROOT:
    __path__.append(str(STATE_ROOT / "emotion_assistant"))

__version__ = "0.1.0"
