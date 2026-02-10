"""
Audio Extractor - YouTube → WAV

에러 핸들링 개선:
- 커스텀 예외 클래스 사용
- 재시도 로직 (네트워크 에러)
- URL 유효성 검사
- 상세한 에러 메시지
"""

import subprocess
import tempfile
import re
import json
from pathlib import Path
from typing import Optional, Tuple
import logging

from .exceptions import (
    AudioExtractionError,
    InvalidURLError,
    VideoUnavailableError,
    NetworkError,
    RateLimitError,
    classify_error
)
from .retry_utils import retry, RetryContext

logger = logging.getLogger(__name__)


# YouTube URL 패턴
YOUTUBE_PATTERNS = [
    r'(?:https?://)?(?:www\.)?youtube\.com/watch\?v=([a-zA-Z0-9_-]{11})',
    r'(?:https?://)?(?:www\.)?youtube\.com/v/([a-zA-Z0-9_-]{11})',
    r'(?:https?://)?(?:www\.)?youtube\.com/embed/([a-zA-Z0-9_-]{11})',
    r'(?:https?://)?(?:www\.)?youtu\.be/([a-zA-Z0-9_-]{11})',
    r'(?:https?://)?(?:www\.)?youtube\.com/shorts/([a-zA-Z0-9_-]{11})',
]


def validate_youtube_url(url: str) -> str:
    """
    YouTube URL 유효성 검사 및 정규화

    Args:
        url: YouTube URL

    Returns:
        정규화된 URL

    Raises:
        InvalidURLError: 유효하지 않은 URL
    """
    for pattern in YOUTUBE_PATTERNS:
        match = re.search(pattern, url)
        if match:
            video_id = match.group(1)
            return f"https://www.youtube.com/watch?v={video_id}"

    raise InvalidURLError(url)


class AudioExtractor:
    """YouTube URL에서 오디오를 추출하는 클래스"""

    def __init__(self, output_dir: Optional[Path] = None, max_retries: int = 3):
        """
        Args:
            output_dir: 출력 디렉토리
            max_retries: 네트워크 에러 시 최대 재시도 횟수
        """
        self.output_dir = Path(output_dir) if output_dir else Path("./outputs")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.max_retries = max_retries

    def extract(
        self,
        url: str,
        output_name: Optional[str] = None,
        sample_rate: int = 44100
    ) -> Tuple[Path, dict]:
        """
        YouTube URL에서 오디오를 WAV로 추출

        Args:
            url: YouTube URL
            output_name: 출력 파일명 (확장자 제외)
            sample_rate: 샘플레이트 (기본 44100)

        Returns:
            (output_path, metadata) 튜플

        Raises:
            InvalidURLError: 잘못된 YouTube URL
            VideoUnavailableError: 영상 접근 불가
            NetworkError: 네트워크 오류
            RateLimitError: YouTube 속도 제한
            AudioExtractionError: 기타 추출 오류
        """
        # URL 유효성 검사
        validated_url = validate_youtube_url(url)
        logger.info(f"Validated URL: {validated_url}")

        if output_name is None:
            output_name = "audio"

        output_path = self.output_dir / f"{output_name}.wav"

        # yt-dlp 명령어 구성
        cmd = [
            "yt-dlp",
            "-x",  # 오디오만 추출
            "--audio-format", "wav",
            "--audio-quality", "0",  # 최고 품질
            "--postprocessor-args", f"ffmpeg:-ar {sample_rate} -ac 2",  # 리샘플링
            "-o", str(output_path.with_suffix(".%(ext)s")),
            "--no-playlist",  # 플레이리스트 무시
            "--print-json",  # 메타데이터 출력
            "--socket-timeout", "30",  # 소켓 타임아웃
            "--retries", "3",  # yt-dlp 내장 재시도
            validated_url
        ]

        logger.info(f"Extracting audio from: {validated_url}")

        # 재시도 로직
        with RetryContext(max_attempts=self.max_retries, delay=2.0, backoff=2.0) as ctx:
            while ctx.should_retry():
                try:
                    result = self._run_extraction(cmd)
                    metadata = self._parse_metadata(result.stdout)

                    logger.info(f"Audio extracted: {output_path}")
                    return output_path, metadata

                except NetworkError as e:
                    ctx.record_failure(e)
                except (InvalidURLError, VideoUnavailableError, RateLimitError):
                    # 재시도해도 해결되지 않는 에러
                    raise
                except AudioExtractionError as e:
                    if e.recoverable:
                        ctx.record_failure(e)
                    else:
                        raise

    def _run_extraction(self, cmd: list) -> subprocess.CompletedProcess:
        """
        실제 추출 실행

        Args:
            cmd: yt-dlp 명령어

        Returns:
            subprocess 결과

        Raises:
            적절한 예외 클래스
        """
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True,
                timeout=600  # 10분 타임아웃
            )
            return result

        except subprocess.TimeoutExpired:
            raise NetworkError("다운로드 타임아웃 (10분 초과)")

        except subprocess.CalledProcessError as e:
            error_msg = e.stderr.lower() if e.stderr else ""

            # 에러 분류
            if 'video unavailable' in error_msg or 'this video is unavailable' in error_msg:
                raise VideoUnavailableError(cmd[-1], reason="영상이 삭제되었거나 비공개입니다")

            if 'private video' in error_msg:
                raise VideoUnavailableError(cmd[-1], reason="비공개 영상입니다")

            if 'age-restricted' in error_msg:
                raise VideoUnavailableError(cmd[-1], reason="연령 제한 영상입니다")

            if 'geo restriction' in error_msg or 'not available in your country' in error_msg:
                raise VideoUnavailableError(cmd[-1], reason="지역 제한 영상입니다")

            if 'rate limit' in error_msg or 'too many requests' in error_msg:
                raise RateLimitError(wait_seconds=60)

            if any(keyword in error_msg for keyword in ['connection', 'timeout', 'network', 'dns']):
                raise NetworkError(f"네트워크 오류: {e.stderr[:200]}", original_error=e)

            # 기타 에러
            logger.error(f"yt-dlp failed: {e.stderr}")
            raise AudioExtractionError(
                f"오디오 추출 실패: {e.stderr[:200] if e.stderr else '알 수 없는 오류'}",
                recoverable=False,
                original_error=e
            )

    def _parse_metadata(self, stdout: str) -> dict:
        """
        yt-dlp 출력에서 메타데이터 파싱

        Args:
            stdout: yt-dlp 표준 출력

        Returns:
            메타데이터 딕셔너리
        """
        metadata = {}
        for line in stdout.strip().split('\n'):
            try:
                metadata = json.loads(line)
                break
            except json.JSONDecodeError:
                continue

        return metadata
            
    def extract_from_file(self, input_path: Path, output_name: Optional[str] = None) -> Path:
        """
        로컬 오디오/비디오 파일에서 WAV 추출
        
        Args:
            input_path: 입력 파일 경로
            output_name: 출력 파일명
            
        Returns:
            출력 WAV 경로
        """
        input_path = Path(input_path)
        
        if output_name is None:
            output_name = input_path.stem
            
        output_path = self.output_dir / f"{output_name}.wav"
        
        cmd = [
            "ffmpeg",
            "-i", str(input_path),
            "-ar", "44100",
            "-ac", "2",
            "-y",  # 덮어쓰기
            str(output_path)
        ]
        
        logger.info(f"Converting to WAV: {input_path}")
        
        try:
            subprocess.run(cmd, capture_output=True, check=True)
            logger.info(f"Converted: {output_path}")
            return output_path
        except subprocess.CalledProcessError as e:
            logger.error(f"ffmpeg failed: {e.stderr}")
            raise RuntimeError(f"Failed to convert audio: {e.stderr}")


# CLI 테스트
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python audio_extractor.py <youtube_url>")
        sys.exit(1)
        
    logging.basicConfig(level=logging.INFO)
    extractor = AudioExtractor()
    path, meta = extractor.extract(sys.argv[1])
    print(f"Output: {path}")
    print(f"Title: {meta.get('title', 'Unknown')}")
