"""
BPM Detector - 오디오에서 템포 자동 감지

librosa의 beat tracking 사용
"""

from pathlib import Path
from typing import Tuple, Optional, List
from dataclasses import dataclass
import logging
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class BPMResult:
    """BPM 감지 결과"""
    bpm: float                    # 추정 BPM
    confidence: float             # 신뢰도 (0-1)
    beat_times: List[float]       # 비트 시간 리스트
    downbeat_times: List[float]   # 다운비트 시간 리스트
    time_signature: Tuple[int, int]  # 박자 (예: (4, 4))


class BPMDetector:
    """오디오에서 BPM 자동 감지"""

    def __init__(self, sr: int = 22050):
        """
        Args:
            sr: 샘플레이트
        """
        self.sr = sr

    def detect(self, audio_path: Path) -> BPMResult:
        """
        오디오 파일에서 BPM 감지

        Args:
            audio_path: 오디오 파일 경로

        Returns:
            BPMResult 객체
        """
        import librosa

        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        logger.info(f"Detecting BPM: {audio_path}")

        # 오디오 로드
        y, sr = librosa.load(audio_path, sr=self.sr, mono=True)

        # 템포 및 비트 추적
        tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)

        # beat_frames를 시간으로 변환
        beat_times = librosa.frames_to_time(beat_frames, sr=sr).tolist()

        # 템포 신뢰도 계산 (onset strength 기반)
        onset_env = librosa.onset.onset_strength(y=y, sr=sr)
        confidence = self._calculate_confidence(onset_env, beat_frames)

        # 다운비트 감지 시도
        downbeat_times = self._detect_downbeats(y, sr, beat_times)

        # 박자 추정 (기본 4/4)
        time_signature = self._estimate_time_signature(beat_times, downbeat_times)

        # numpy scalar를 Python float로 변환
        bpm_value = float(tempo) if hasattr(tempo, 'item') else float(tempo)

        result = BPMResult(
            bpm=round(bpm_value, 1),
            confidence=confidence,
            beat_times=beat_times,
            downbeat_times=downbeat_times,
            time_signature=time_signature
        )

        logger.info(f"Detected BPM: {result.bpm} (confidence: {result.confidence:.2f})")
        return result

    def _calculate_confidence(self, onset_env: np.ndarray, beat_frames: np.ndarray) -> float:
        """비트 추적 신뢰도 계산"""
        if len(beat_frames) < 2:
            return 0.0

        # 비트 위치에서의 onset strength 평균
        beat_strengths = onset_env[beat_frames[beat_frames < len(onset_env)]]
        if len(beat_strengths) == 0:
            return 0.0

        # 전체 평균 대비 비트 위치 평균
        overall_mean = np.mean(onset_env)
        beat_mean = np.mean(beat_strengths)

        # 신뢰도: 비트 위치가 전체보다 얼마나 강한지
        confidence = min(beat_mean / (overall_mean + 1e-6), 2.0) / 2.0

        return float(confidence)

    def _detect_downbeats(
        self,
        y: np.ndarray,
        sr: int,
        beat_times: List[float]
    ) -> List[float]:
        """다운비트 감지 (첫 박자)"""
        if len(beat_times) < 4:
            return beat_times[::4] if beat_times else []

        # 간단한 휴리스틱: 4박자마다 다운비트로 가정
        # 더 정교한 방법은 madmom 라이브러리 사용
        downbeats = beat_times[::4]

        return downbeats

    def _estimate_time_signature(
        self,
        beat_times: List[float],
        downbeat_times: List[float]
    ) -> Tuple[int, int]:
        """박자 추정"""
        if len(downbeat_times) < 2 or len(beat_times) < 2:
            return (4, 4)  # 기본값

        # 다운비트 간격 내 비트 수 계산
        beats_per_measure = []
        for i in range(len(downbeat_times) - 1):
            start = downbeat_times[i]
            end = downbeat_times[i + 1]
            count = sum(1 for t in beat_times if start <= t < end)
            beats_per_measure.append(count)

        if not beats_per_measure:
            return (4, 4)

        # 가장 흔한 박자 수
        from collections import Counter
        most_common = Counter(beats_per_measure).most_common(1)[0][0]

        # 3박자 또는 4박자로 매핑
        if most_common == 3:
            return (3, 4)
        elif most_common == 6:
            return (6, 8)
        else:
            return (4, 4)

    def detect_with_madmom(self, audio_path: Path) -> BPMResult:
        """
        madmom 라이브러리로 더 정확한 BPM 감지 (옵션)

        madmom은 더 정확하지만 설치가 복잡할 수 있음
        """
        try:
            import madmom
            from madmom.features.beats import RNNBeatProcessor, BeatTrackingProcessor
            from madmom.features.tempo import TempoEstimationProcessor

            logger.info(f"Detecting BPM with madmom: {audio_path}")

            # Beat tracking
            proc = BeatTrackingProcessor(fps=100)
            act = RNNBeatProcessor()(str(audio_path))
            beat_times = proc(act).tolist()

            # Tempo estimation
            tempo_proc = TempoEstimationProcessor(fps=100)
            tempo_act = madmom.features.tempo.RNNTempoProcessor()(str(audio_path))
            tempos = tempo_proc(tempo_act)

            if len(tempos) > 0:
                bpm = tempos[0][0]
                confidence = tempos[0][1]
            else:
                bpm = 120.0
                confidence = 0.0

            return BPMResult(
                bpm=round(bpm, 1),
                confidence=confidence,
                beat_times=beat_times,
                downbeat_times=beat_times[::4],
                time_signature=(4, 4)
            )

        except ImportError:
            logger.warning("madmom not installed, falling back to librosa")
            return self.detect(audio_path)


# CLI 테스트
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python bpm_detector.py <audio_file>")
        sys.exit(1)

    logging.basicConfig(level=logging.INFO)

    detector = BPMDetector()
    result = detector.detect(Path(sys.argv[1]))

    print(f"\nBPM Detection Result:")
    print(f"  BPM: {result.bpm}")
    print(f"  Confidence: {result.confidence:.2%}")
    print(f"  Time Signature: {result.time_signature[0]}/{result.time_signature[1]}")
    print(f"  Beats detected: {len(result.beat_times)}")
