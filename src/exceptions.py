"""
Guitar Worship Assistant - 커스텀 예외 클래스

명확한 에러 분류와 복구 가능성 판단을 위한 예외 계층 구조
"""

from typing import Optional


class GuitarWorshipError(Exception):
    """기본 예외 클래스"""

    def __init__(self, message: str, recoverable: bool = False, original_error: Optional[Exception] = None):
        """
        Args:
            message: 에러 메시지
            recoverable: 재시도 가능 여부
            original_error: 원본 예외
        """
        super().__init__(message)
        self.message = message
        self.recoverable = recoverable
        self.original_error = original_error

    def __str__(self):
        if self.original_error:
            return f"{self.message} (원인: {self.original_error})"
        return self.message


# === Audio Extraction Errors ===

class AudioExtractionError(GuitarWorshipError):
    """오디오 추출 관련 에러"""
    pass


class InvalidURLError(AudioExtractionError):
    """잘못된 YouTube URL"""

    def __init__(self, url: str):
        super().__init__(
            f"유효하지 않은 YouTube URL: {url}",
            recoverable=False
        )
        self.url = url


class VideoUnavailableError(AudioExtractionError):
    """영상 접근 불가 (삭제됨, 비공개, 지역제한 등)"""

    def __init__(self, url: str, reason: str = ""):
        message = f"영상에 접근할 수 없습니다: {url}"
        if reason:
            message += f" ({reason})"
        super().__init__(message, recoverable=False)
        self.url = url
        self.reason = reason


class NetworkError(AudioExtractionError):
    """네트워크 연결 오류"""

    def __init__(self, message: str = "네트워크 연결에 실패했습니다", original_error: Optional[Exception] = None):
        super().__init__(message, recoverable=True, original_error=original_error)


class RateLimitError(AudioExtractionError):
    """YouTube 속도 제한"""

    def __init__(self, wait_seconds: int = 60):
        super().__init__(
            f"YouTube 요청 제한에 걸렸습니다. {wait_seconds}초 후 재시도하세요.",
            recoverable=True
        )
        self.wait_seconds = wait_seconds


# === Source Separation Errors ===

class SourceSeparationError(GuitarWorshipError):
    """소스 분리 관련 에러"""
    pass


class ModelLoadError(SourceSeparationError):
    """모델 로드 실패"""

    def __init__(self, model_name: str, original_error: Optional[Exception] = None):
        super().__init__(
            f"'{model_name}' 모델을 로드할 수 없습니다",
            recoverable=True,  # 재다운로드 가능
            original_error=original_error
        )
        self.model_name = model_name


class OutOfMemoryError(SourceSeparationError):
    """메모리 부족"""

    def __init__(self, device: str = "GPU", suggestion: str = "청크 처리를 사용하세요"):
        super().__init__(
            f"{device} 메모리가 부족합니다. {suggestion}",
            recoverable=True
        )
        self.device = device
        self.suggestion = suggestion


class AudioProcessingError(SourceSeparationError):
    """오디오 처리 오류 (손상된 파일 등)"""

    def __init__(self, file_path: str, reason: str = ""):
        message = f"오디오 파일을 처리할 수 없습니다: {file_path}"
        if reason:
            message += f" ({reason})"
        super().__init__(message, recoverable=False)
        self.file_path = file_path
        self.reason = reason


# === MIDI Transcription Errors ===

class TranscriptionError(GuitarWorshipError):
    """MIDI 변환 관련 에러"""
    pass


class NoNotesDetectedError(TranscriptionError):
    """노트가 감지되지 않음"""

    def __init__(self, file_path: str):
        super().__init__(
            f"오디오에서 노트를 감지할 수 없습니다: {file_path}. 기타 트랙이 맞는지 확인하세요.",
            recoverable=False
        )
        self.file_path = file_path


class TranscriptionBackendError(TranscriptionError):
    """변환 백엔드 오류"""

    def __init__(self, backend: str, original_error: Optional[Exception] = None):
        super().__init__(
            f"'{backend}' 변환 엔진에서 오류가 발생했습니다",
            recoverable=True,
            original_error=original_error
        )
        self.backend = backend


# === Chord Detection Errors ===

class ChordDetectionError(GuitarWorshipError):
    """코드 인식 관련 에러"""
    pass


# === TAB Generation Errors ===

class TabGenerationError(GuitarWorshipError):
    """TAB 생성 관련 에러"""
    pass


class InvalidMIDIError(TabGenerationError):
    """잘못된 MIDI 파일"""

    def __init__(self, file_path: str, reason: str = ""):
        message = f"MIDI 파일을 읽을 수 없습니다: {file_path}"
        if reason:
            message += f" ({reason})"
        super().__init__(message, recoverable=False)
        self.file_path = file_path


# === File System Errors ===

class FileSystemError(GuitarWorshipError):
    """파일 시스템 관련 에러"""
    pass


class FileNotFoundError(FileSystemError):
    """파일을 찾을 수 없음"""

    def __init__(self, file_path: str):
        super().__init__(
            f"파일을 찾을 수 없습니다: {file_path}",
            recoverable=False
        )
        self.file_path = file_path


class PermissionError(FileSystemError):
    """파일 권한 오류"""

    def __init__(self, file_path: str, operation: str = "접근"):
        super().__init__(
            f"'{file_path}'에 {operation}할 권한이 없습니다",
            recoverable=False
        )
        self.file_path = file_path
        self.operation = operation


# === Utility Functions ===

def classify_error(error: Exception) -> GuitarWorshipError:
    """
    일반 예외를 적절한 커스텀 예외로 변환

    Args:
        error: 원본 예외

    Returns:
        분류된 GuitarWorshipError
    """
    error_str = str(error).lower()

    # 네트워크 에러
    if any(keyword in error_str for keyword in ['connection', 'timeout', 'network', 'dns']):
        return NetworkError(original_error=error)

    # 메모리 에러
    if any(keyword in error_str for keyword in ['out of memory', 'cuda error', 'memory']):
        return OutOfMemoryError(original_error=error)

    # YouTube 관련
    if 'video unavailable' in error_str:
        return VideoUnavailableError("", reason=str(error))

    if 'rate limit' in error_str or 'too many requests' in error_str:
        return RateLimitError()

    # 기본 에러
    return GuitarWorshipError(str(error), recoverable=False, original_error=error)
