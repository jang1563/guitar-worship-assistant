"""
Guitar Worship Assistant - 재시도 유틸리티

일시적 오류에 대한 자동 재시도 로직
"""

import time
import logging
from functools import wraps
from typing import Callable, Tuple, Type, Optional

logger = logging.getLogger(__name__)


def retry(
    max_attempts: int = 3,
    delay: float = 1.0,
    backoff: float = 2.0,
    exceptions: Tuple[Type[Exception], ...] = (Exception,),
    on_retry: Optional[Callable[[Exception, int], None]] = None
):
    """
    재시도 데코레이터

    Args:
        max_attempts: 최대 시도 횟수
        delay: 초기 대기 시간 (초)
        backoff: 대기 시간 증가 배수
        exceptions: 재시도할 예외 타입들
        on_retry: 재시도 시 호출할 콜백 (예외, 시도 횟수)

    Example:
        @retry(max_attempts=3, delay=1.0, exceptions=(NetworkError,))
        def download_file(url):
            ...
    """
    def decorator(func: Callable):
        @wraps(func)
        def wrapper(*args, **kwargs):
            current_delay = delay
            last_exception = None

            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e

                    if attempt < max_attempts:
                        logger.warning(
                            f"{func.__name__} 실패 (시도 {attempt}/{max_attempts}): {e}. "
                            f"{current_delay:.1f}초 후 재시도..."
                        )

                        if on_retry:
                            on_retry(e, attempt)

                        time.sleep(current_delay)
                        current_delay *= backoff
                    else:
                        logger.error(f"{func.__name__} 최종 실패 ({max_attempts}회 시도): {e}")

            raise last_exception

        return wrapper
    return decorator


class RetryContext:
    """
    컨텍스트 매니저 기반 재시도

    Example:
        with RetryContext(max_attempts=3) as ctx:
            while ctx.should_retry():
                try:
                    result = risky_operation()
                    break
                except NetworkError as e:
                    ctx.record_failure(e)
    """

    def __init__(
        self,
        max_attempts: int = 3,
        delay: float = 1.0,
        backoff: float = 2.0
    ):
        self.max_attempts = max_attempts
        self.delay = delay
        self.backoff = backoff
        self.attempts = 0
        self.current_delay = delay
        self.last_exception = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass

    def should_retry(self) -> bool:
        """재시도 해야 하는지 확인"""
        return self.attempts < self.max_attempts

    def record_failure(self, exception: Exception):
        """실패 기록 및 대기"""
        self.attempts += 1
        self.last_exception = exception

        if self.attempts < self.max_attempts:
            logger.warning(
                f"시도 {self.attempts}/{self.max_attempts} 실패: {exception}. "
                f"{self.current_delay:.1f}초 후 재시도..."
            )
            time.sleep(self.current_delay)
            self.current_delay *= self.backoff
        else:
            logger.error(f"최종 실패 ({self.max_attempts}회 시도): {exception}")
            raise exception


def with_cleanup(cleanup_func: Callable):
    """
    실패 시 정리 작업을 수행하는 데코레이터

    Args:
        cleanup_func: 정리 함수 (임시 파일 삭제 등)

    Example:
        @with_cleanup(lambda: Path('/tmp/temp.wav').unlink(missing_ok=True))
        def process_audio():
            ...
    """
    def decorator(func: Callable):
        @wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception:
                try:
                    cleanup_func()
                except Exception as cleanup_error:
                    logger.warning(f"정리 작업 실패: {cleanup_error}")
                raise

        return wrapper
    return decorator


class ProgressTracker:
    """
    진행률 추적 및 타임아웃 관리

    Example:
        tracker = ProgressTracker(timeout=300, description="오디오 분리")
        with tracker:
            for chunk in chunks:
                process(chunk)
                tracker.update(1 / len(chunks))
    """

    def __init__(
        self,
        timeout: Optional[float] = None,
        description: str = "작업"
    ):
        self.timeout = timeout
        self.description = description
        self.progress = 0.0
        self.start_time = None

    def __enter__(self):
        self.start_time = time.time()
        logger.info(f"{self.description} 시작...")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed = time.time() - self.start_time
        if exc_type is None:
            logger.info(f"{self.description} 완료 ({elapsed:.1f}초)")
        else:
            logger.error(f"{self.description} 실패 ({elapsed:.1f}초): {exc_val}")

    def update(self, progress: float):
        """진행률 업데이트 (0.0 ~ 1.0)"""
        self.progress = min(1.0, max(0.0, progress))

        if self.timeout and self.start_time:
            elapsed = time.time() - self.start_time
            if elapsed > self.timeout:
                raise TimeoutError(f"{self.description} 타임아웃 ({self.timeout}초)")

    def check_timeout(self):
        """타임아웃 체크"""
        if self.timeout and self.start_time:
            elapsed = time.time() - self.start_time
            if elapsed > self.timeout:
                raise TimeoutError(f"{self.description} 타임아웃 ({self.timeout}초)")
