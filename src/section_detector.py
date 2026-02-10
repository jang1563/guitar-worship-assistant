"""
Section Detector - 곡 구조 분석 (인트로/버스/코러스/브릿지/아웃트로)

librosa의 self-similarity matrix와 novelty function을 사용하여
곡의 구조적 경계와 반복 패턴을 분석합니다.

예배곡 특화:
- 인트로/아웃트로 자동 감지
- 버스/코러스 구분
- 반복 구간 식별
"""

from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import logging
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class Section:
    """곡 섹션 정보"""
    name: str           # intro, verse, chorus, bridge, outro 등
    start_time: float   # 시작 시간 (초)
    end_time: float     # 종료 시간 (초)
    label: str          # 사용자 표시용 라벨 (예: "Verse 1", "Chorus")
    confidence: float   # 감지 신뢰도 (0-1)

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time

    def __repr__(self):
        return f"Section({self.label}: {self.start_time:.1f}s - {self.end_time:.1f}s)"


class SectionDetector:
    """
    곡 구조 분석 및 섹션 감지

    사용 알고리즘:
    1. Self-similarity matrix (SSM) 계산
    2. Novelty function으로 경계 감지
    3. Clustering으로 유사 섹션 그룹화
    """

    def __init__(
        self,
        min_section_duration: float = 8.0,  # 최소 섹션 길이 (초)
        max_sections: int = 20,             # 최대 섹션 수
        sensitivity: float = 0.5            # 경계 감지 민감도 (0-1)
    ):
        self.min_section_duration = min_section_duration
        self.max_sections = max_sections
        self.sensitivity = sensitivity

    def detect(self, audio_path: Path) -> List[Section]:
        """
        오디오 파일에서 섹션 감지

        Args:
            audio_path: 오디오 파일 경로

        Returns:
            Section 리스트
        """
        import librosa

        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        logger.info(f"Detecting sections: {audio_path}")

        # 오디오 로드
        y, sr = librosa.load(str(audio_path), sr=22050, mono=True)
        duration = librosa.get_duration(y=y, sr=sr)

        logger.info(f"Audio duration: {duration:.1f}s")

        # 특성 추출 (크로마 + MFCC)
        chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=512)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=512)

        # 특성 결합
        features = np.vstack([chroma, mfcc])

        # Self-similarity matrix 계산
        ssm = self._compute_ssm(features)

        # Novelty function 계산
        novelty = self._compute_novelty(ssm)

        # 경계 감지
        boundaries = self._detect_boundaries(novelty, sr)

        # 시작/끝 추가
        boundaries = [0.0] + boundaries + [duration]
        boundaries = sorted(set(boundaries))

        # 섹션 생성
        sections = self._create_sections(boundaries, features, sr)

        # 섹션 라벨링 (패턴 분석)
        sections = self._label_sections(sections, features, sr)

        logger.info(f"Detected {len(sections)} sections")
        return sections

    def _compute_ssm(self, features: np.ndarray) -> np.ndarray:
        """Self-similarity matrix 계산"""
        import librosa

        # 정규화
        features_norm = librosa.util.normalize(features, axis=0)

        # 코사인 유사도
        ssm = np.dot(features_norm.T, features_norm)

        return ssm

    def _compute_novelty(self, ssm: np.ndarray) -> np.ndarray:
        """Novelty function 계산 (체커보드 커널 사용)"""
        from scipy import ndimage

        # 체커보드 커널 생성
        kernel_size = 64
        kernel = np.ones((kernel_size, kernel_size))
        kernel[:kernel_size//2, kernel_size//2:] = -1
        kernel[kernel_size//2:, :kernel_size//2] = -1

        # 컨볼루션
        novelty = ndimage.convolve(ssm, kernel, mode='constant')

        # 대각선 추출
        novelty = np.diag(novelty)

        # 정규화
        novelty = (novelty - novelty.min()) / (novelty.max() - novelty.min() + 1e-8)

        return novelty

    def _detect_boundaries(
        self,
        novelty: np.ndarray,
        sr: int,
        hop_length: int = 512
    ) -> List[float]:
        """경계 시점 감지"""
        from scipy import signal

        # 피크 감지
        threshold = np.mean(novelty) + self.sensitivity * np.std(novelty)
        min_distance = int(self.min_section_duration * sr / hop_length)

        peaks, properties = signal.find_peaks(
            novelty,
            height=threshold,
            distance=min_distance,
            prominence=0.1
        )

        # 시간으로 변환
        times = librosa.frames_to_time(peaks, sr=sr, hop_length=hop_length)

        # 최대 섹션 수 제한
        if len(times) > self.max_sections:
            # 가장 강한 피크만 선택
            prominences = properties['prominences']
            top_indices = np.argsort(prominences)[-self.max_sections:]
            times = np.sort(times[top_indices])

        return times.tolist()

    def _create_sections(
        self,
        boundaries: List[float],
        features: np.ndarray,
        sr: int
    ) -> List[Section]:
        """경계에서 섹션 생성"""
        sections = []

        for i in range(len(boundaries) - 1):
            start = boundaries[i]
            end = boundaries[i + 1]

            # 너무 짧은 섹션 건너뛰기
            if end - start < self.min_section_duration:
                continue

            section = Section(
                name="section",
                start_time=start,
                end_time=end,
                label=f"Section {i + 1}",
                confidence=0.5
            )
            sections.append(section)

        return sections

    def _label_sections(
        self,
        sections: List[Section],
        features: np.ndarray,
        sr: int,
        hop_length: int = 512
    ) -> List[Section]:
        """
        섹션에 의미있는 라벨 부여

        - 첫 섹션 → Intro
        - 마지막 섹션 → Outro
        - 반복되는 패턴 → Chorus
        - 나머지 → Verse
        """
        import librosa

        if not sections:
            return sections

        # 섹션별 특성 평균 계산
        section_features = []
        for section in sections:
            start_frame = librosa.time_to_frames(section.start_time, sr=sr, hop_length=hop_length)
            end_frame = librosa.time_to_frames(section.end_time, sr=sr, hop_length=hop_length)
            end_frame = min(end_frame, features.shape[1])

            if start_frame < end_frame:
                feat = np.mean(features[:, start_frame:end_frame], axis=1)
            else:
                feat = np.zeros(features.shape[0])
            section_features.append(feat)

        section_features = np.array(section_features)

        # 유사도 계산
        n = len(sections)
        similarity = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i != j:
                    sim = np.dot(section_features[i], section_features[j])
                    sim /= (np.linalg.norm(section_features[i]) * np.linalg.norm(section_features[j]) + 1e-8)
                    similarity[i, j] = sim

        # 라벨링
        labeled = []
        verse_count = 0
        chorus_count = 0

        for i, section in enumerate(sections):
            new_section = Section(
                name=section.name,
                start_time=section.start_time,
                end_time=section.end_time,
                label=section.label,
                confidence=section.confidence
            )

            # 인트로/아웃트로 감지
            if i == 0 and section.duration < 30:
                new_section.name = "intro"
                new_section.label = "Intro"
                new_section.confidence = 0.8
            elif i == len(sections) - 1 and section.duration < 30:
                new_section.name = "outro"
                new_section.label = "Outro"
                new_section.confidence = 0.8
            else:
                # 반복 섹션 찾기 (유사도 0.8 이상이면 같은 섹션)
                similar_sections = [j for j in range(i) if similarity[i, j] > 0.8]

                if similar_sections:
                    # 이전에 비슷한 섹션이 있음 → Chorus 가능성 높음
                    ref_section = labeled[similar_sections[0]]
                    if ref_section.name == "chorus":
                        new_section.name = "chorus"
                        new_section.label = ref_section.label
                        new_section.confidence = 0.7
                    else:
                        # 같은 라벨 복사
                        new_section.name = ref_section.name
                        new_section.label = ref_section.label
                        new_section.confidence = 0.6
                else:
                    # 새로운 섹션
                    # 에너지가 높으면 Chorus, 낮으면 Verse
                    energy = np.mean(section_features[i][:12])  # 크로마 기준
                    avg_energy = np.mean([np.mean(sf[:12]) for sf in section_features])

                    if energy > avg_energy * 1.1:  # 평균보다 10% 이상 높음
                        chorus_count += 1
                        new_section.name = "chorus"
                        new_section.label = f"Chorus" if chorus_count == 1 else f"Chorus {chorus_count}"
                        new_section.confidence = 0.6
                    else:
                        verse_count += 1
                        new_section.name = "verse"
                        new_section.label = f"Verse {verse_count}"
                        new_section.confidence = 0.6

            labeled.append(new_section)

        return labeled

    def get_section_at_time(
        self,
        sections: List[Section],
        time: float
    ) -> Optional[Section]:
        """특정 시간의 섹션 반환"""
        for section in sections:
            if section.start_time <= time < section.end_time:
                return section
        return None

    def to_markers(self, sections: List[Section]) -> List[Dict]:
        """DAW 마커 형식으로 변환"""
        return [
            {
                'time': section.start_time,
                'label': section.label,
                'color': self._get_section_color(section.name)
            }
            for section in sections
        ]

    def _get_section_color(self, name: str) -> str:
        """섹션 종류별 색상"""
        colors = {
            'intro': '#4CAF50',    # 초록
            'verse': '#2196F3',    # 파랑
            'chorus': '#FF9800',   # 주황
            'bridge': '#9C27B0',   # 보라
            'outro': '#607D8B',    # 회색
            'section': '#795548',  # 갈색
        }
        return colors.get(name, '#000000')

    def format_structure(self, sections: List[Section]) -> str:
        """곡 구조를 텍스트로 표시"""
        if not sections:
            return "No sections detected"

        lines = ["=== 곡 구조 ==="]
        for section in sections:
            time_str = f"{int(section.start_time // 60)}:{int(section.start_time % 60):02d}"
            duration_str = f"({section.duration:.0f}s)"
            conf_str = f"[{section.confidence:.0%}]"
            lines.append(f"  {time_str} {section.label:12s} {duration_str:6s} {conf_str}")

        return '\n'.join(lines)


# 임포트 수정
import librosa


# CLI 테스트
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python section_detector.py <audio_file>")
        sys.exit(1)

    logging.basicConfig(level=logging.INFO)

    detector = SectionDetector()
    sections = detector.detect(Path(sys.argv[1]))

    print("\nDetected Sections:")
    print("-" * 50)
    print(detector.format_structure(sections))
