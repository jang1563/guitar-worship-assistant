"""
Guitar Worship Assistant
========================

YouTube → Guitar TAB → POD Go Preset for Korean CCM Worship

Main modules:
- audio_extractor: YouTube → WAV
- source_separator: Demucs guitar separation
- pitch_tracker: GAPS model MIDI transcription
- tab_generator: MIDI → TAB with fingering optimization
- tone_analyzer: Tone characteristics analysis
- preset_matcher: POD Go preset recommendation
- exceptions: Custom exception classes
- retry_utils: Retry and cleanup utilities
"""

__version__ = "0.2.0"
__author__ = "JangKeun"

from .audio_extractor import AudioExtractor
from .source_separator import SourceSeparator
from .pitch_tracker import PitchTracker
from .tab_generator import TabGenerator
from .tone_analyzer import ToneAnalyzer
from .preset_matcher import PresetMatcher

# Exceptions
from .exceptions import (
    GuitarWorshipError,
    AudioExtractionError,
    InvalidURLError,
    VideoUnavailableError,
    NetworkError,
    RateLimitError,
    SourceSeparationError,
    ModelLoadError,
    OutOfMemoryError,
    AudioProcessingError,
    TranscriptionError,
    TabGenerationError,
)

# Utilities
from .retry_utils import retry, RetryContext, ProgressTracker

__all__ = [
    # Core classes
    "AudioExtractor",
    "SourceSeparator",
    "PitchTracker",
    "TabGenerator",
    "ToneAnalyzer",
    "PresetMatcher",
    # Exceptions
    "GuitarWorshipError",
    "AudioExtractionError",
    "InvalidURLError",
    "VideoUnavailableError",
    "NetworkError",
    "RateLimitError",
    "SourceSeparationError",
    "ModelLoadError",
    "OutOfMemoryError",
    "AudioProcessingError",
    "TranscriptionError",
    "TabGenerationError",
    # Utilities
    "retry",
    "RetryContext",
    "ProgressTracker",
]
