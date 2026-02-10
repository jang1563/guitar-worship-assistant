"""
테스트: Exception 및 Retry 유틸리티

에러 핸들링 모듈 테스트
"""

import pytest
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.exceptions import (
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
    classify_error
)
from src.retry_utils import retry, RetryContext, ProgressTracker


class TestCustomExceptions:
    """커스텀 예외 클래스 테스트"""

    def test_guitar_worship_error_basic(self):
        """기본 예외 생성"""
        error = GuitarWorshipError("테스트 에러")
        assert str(error) == "테스트 에러"
        assert error.recoverable is False

    def test_guitar_worship_error_recoverable(self):
        """복구 가능한 예외"""
        error = GuitarWorshipError("테스트", recoverable=True)
        assert error.recoverable is True

    def test_guitar_worship_error_with_original(self):
        """원본 예외 포함"""
        original = ValueError("원본 에러")
        error = GuitarWorshipError("래핑된 에러", original_error=original)
        assert "원본 에러" in str(error)

    def test_invalid_url_error(self):
        """잘못된 URL 예외"""
        error = InvalidURLError("http://invalid.com")
        assert "http://invalid.com" in str(error)
        assert error.recoverable is False

    def test_video_unavailable_error(self):
        """영상 접근 불가 예외"""
        error = VideoUnavailableError("http://youtube.com/...", reason="비공개")
        assert "비공개" in str(error)

    def test_network_error_recoverable(self):
        """네트워크 에러는 복구 가능"""
        error = NetworkError("연결 실패")
        assert error.recoverable is True

    def test_rate_limit_error(self):
        """속도 제한 예외"""
        error = RateLimitError(wait_seconds=120)
        assert error.wait_seconds == 120
        assert "120초" in str(error)

    def test_out_of_memory_error(self):
        """메모리 부족 예외"""
        error = OutOfMemoryError("GPU", "청크 처리 사용")
        assert error.device == "GPU"
        assert error.suggestion == "청크 처리 사용"

    def test_audio_processing_error(self):
        """오디오 처리 예외"""
        error = AudioProcessingError("/path/to/audio.wav", reason="손상됨")
        assert "/path/to/audio.wav" in str(error)
        assert "손상됨" in str(error)


class TestClassifyError:
    """에러 분류 테스트"""

    def test_classify_network_error(self):
        """네트워크 에러 분류"""
        original = Exception("Connection timeout occurred")
        classified = classify_error(original)
        assert isinstance(classified, NetworkError)

    def test_classify_memory_error(self):
        """메모리 에러 분류"""
        original = Exception("CUDA out of memory")
        classified = classify_error(original)
        assert isinstance(classified, OutOfMemoryError)

    def test_classify_rate_limit(self):
        """속도 제한 분류"""
        original = Exception("Too many requests, rate limit exceeded")
        classified = classify_error(original)
        assert isinstance(classified, RateLimitError)

    def test_classify_unknown(self):
        """알 수 없는 에러"""
        original = Exception("Unknown error XYZ")
        classified = classify_error(original)
        assert isinstance(classified, GuitarWorshipError)


class TestRetryDecorator:
    """재시도 데코레이터 테스트"""

    def test_retry_success_first_try(self):
        """첫 시도 성공"""
        call_count = 0

        @retry(max_attempts=3, delay=0.01)
        def success_func():
            nonlocal call_count
            call_count += 1
            return "success"

        result = success_func()
        assert result == "success"
        assert call_count == 1

    def test_retry_success_after_failures(self):
        """실패 후 재시도 성공"""
        call_count = 0

        @retry(max_attempts=3, delay=0.01, exceptions=(ValueError,))
        def fail_then_succeed():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise ValueError("일시적 에러")
            return "success"

        result = fail_then_succeed()
        assert result == "success"
        assert call_count == 3

    def test_retry_max_attempts_exceeded(self):
        """최대 재시도 초과"""
        @retry(max_attempts=2, delay=0.01, exceptions=(ValueError,))
        def always_fail():
            raise ValueError("항상 실패")

        with pytest.raises(ValueError):
            always_fail()

    def test_retry_only_specified_exceptions(self):
        """지정된 예외만 재시도"""
        call_count = 0

        @retry(max_attempts=3, delay=0.01, exceptions=(ValueError,))
        def raise_type_error():
            nonlocal call_count
            call_count += 1
            raise TypeError("다른 타입 에러")

        with pytest.raises(TypeError):
            raise_type_error()

        assert call_count == 1  # 재시도 없이 바로 실패


class TestRetryContext:
    """RetryContext 테스트"""

    def test_retry_context_success(self):
        """컨텍스트 매니저 성공"""
        attempt_count = 0

        with RetryContext(max_attempts=3, delay=0.01) as ctx:
            while ctx.should_retry():
                try:
                    attempt_count += 1
                    if attempt_count < 2:
                        raise ValueError("실패")
                    break
                except ValueError as e:
                    ctx.record_failure(e)

        assert attempt_count == 2

    def test_retry_context_max_exceeded(self):
        """컨텍스트 최대 재시도 초과"""
        with pytest.raises(ValueError):
            with RetryContext(max_attempts=2, delay=0.01) as ctx:
                while ctx.should_retry():
                    try:
                        raise ValueError("항상 실패")
                    except ValueError as e:
                        ctx.record_failure(e)


class TestProgressTracker:
    """ProgressTracker 테스트"""

    def test_progress_tracker_basic(self):
        """기본 진행률 추적"""
        with ProgressTracker(description="테스트 작업") as tracker:
            tracker.update(0.5)
            assert tracker.progress == 0.5

    def test_progress_tracker_clamp(self):
        """진행률 범위 제한"""
        with ProgressTracker() as tracker:
            tracker.update(1.5)  # 1.0 초과
            assert tracker.progress == 1.0

            tracker.update(-0.5)  # 0.0 미만
            assert tracker.progress == 0.0

    def test_progress_tracker_timeout(self):
        """타임아웃 테스트"""
        with pytest.raises(TimeoutError):
            with ProgressTracker(timeout=0.01, description="짧은 타임아웃") as tracker:
                time.sleep(0.02)
                tracker.check_timeout()


class TestYouTubeURLValidation:
    """YouTube URL 검증 테스트"""

    def test_validate_standard_url(self):
        """표준 YouTube URL"""
        from src.audio_extractor import validate_youtube_url

        url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
        result = validate_youtube_url(url)
        assert "dQw4w9WgXcQ" in result

    def test_validate_short_url(self):
        """단축 URL"""
        from src.audio_extractor import validate_youtube_url

        url = "https://youtu.be/dQw4w9WgXcQ"
        result = validate_youtube_url(url)
        assert "dQw4w9WgXcQ" in result

    def test_validate_shorts_url(self):
        """Shorts URL"""
        from src.audio_extractor import validate_youtube_url

        url = "https://www.youtube.com/shorts/dQw4w9WgXcQ"
        result = validate_youtube_url(url)
        assert "dQw4w9WgXcQ" in result

    def test_invalid_url_raises_error(self):
        """잘못된 URL"""
        from src.audio_extractor import validate_youtube_url

        with pytest.raises(InvalidURLError):
            validate_youtube_url("https://example.com/video")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
