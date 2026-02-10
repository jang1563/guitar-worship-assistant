"""
Chord Detector - BTC (Bi-directional Transformer) 기반 코드 인식

BTC 모델 정보:
- ISMIR 2019 논문: "A Bi-Directional Transformer for Musical Chord Recognition"
- WCSR 정확도: ~80-87%
- 25개 메이저/마이너 코드 또는 170개 대어휘 코드 지원

참고: https://github.com/jayg996/BTC-ISMIR19
"""

import sys
from pathlib import Path
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass
import logging
import numpy as np

# BTC 모델 경로 추가
BTC_PATH = Path(__file__).parent.parent / "models" / "btc"
if BTC_PATH.exists():
    sys.path.insert(0, str(BTC_PATH))

logger = logging.getLogger(__name__)


@dataclass
class ChordEvent:
    """코드 이벤트"""
    start_time: float      # 시작 시간 (초)
    end_time: float        # 종료 시간 (초)
    chord_name: str        # 코드명 (예: 'C', 'A:min', 'N')

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time

    @property
    def root(self) -> str:
        """코드 루트 노트 (예: 'C', 'A')"""
        if self.chord_name == 'N':
            return ''
        return self.chord_name.split(':')[0]

    @property
    def quality(self) -> str:
        """코드 품질 (예: 'maj', 'min')"""
        if self.chord_name == 'N':
            return ''
        parts = self.chord_name.split(':')
        return parts[1] if len(parts) > 1 else 'maj'

    @property
    def display_name(self) -> str:
        """표시용 코드명 (상세 표기)"""
        if self.chord_name == 'N':
            return '-'
        root = self.root
        quality = self.quality

        # 상세 코드 표기 매핑
        quality_map = {
            'maj': '',           # C
            '': '',              # C
            'min': 'm',          # Cm
            '7': '7',            # C7 (도미넌트)
            'min7': 'm7',        # Cm7
            'maj7': 'M7',        # CM7 (메이저 세븐)
            'dim': 'dim',        # Cdim
            'dim7': 'dim7',      # Cdim7
            'hdim7': 'm7b5',     # Cm7b5 (하프 디미니시)
            'aug': 'aug',        # Caug
            'sus2': 'sus2',      # Csus2
            'sus4': 'sus4',      # Csus4
            'min6': 'm6',        # Cm6
            'maj6': '6',         # C6
            'minmaj7': 'mM7',    # CmM7 (마이너 메이저 세븐)
            '9': '9',            # C9
            'min9': 'm9',        # Cm9
            'maj9': 'M9',        # CM9
            'add9': 'add9',      # Cadd9
            '11': '11',          # C11
            '13': '13',          # C13
        }

        suffix = quality_map.get(quality, quality)
        return f"{root}{suffix}"

    @property
    def full_name(self) -> str:
        """전체 코드명 (한글 설명 포함)"""
        if self.chord_name == 'N':
            return '무음'

        quality_names = {
            'maj': '메이저',
            '': '메이저',
            'min': '마이너',
            '7': '도미넌트 세븐',
            'min7': '마이너 세븐',
            'maj7': '메이저 세븐',
            'dim': '디미니시',
            'dim7': '디미니시 세븐',
            'hdim7': '하프 디미니시',
            'aug': '어그먼티드',
            'sus2': '서스펜디드 투',
            'sus4': '서스펜디드 포',
        }

        name = quality_names.get(self.quality, self.quality)
        return f"{self.root} {name}"


# BTC 코드 인덱스 → 코드명 매핑
IDX2CHORD = ['C', 'C:min', 'C#', 'C#:min', 'D', 'D:min', 'D#', 'D#:min', 'E', 'E:min',
             'F', 'F:min', 'F#', 'F#:min', 'G', 'G:min', 'G#', 'G#:min', 'A', 'A:min',
             'A#', 'A#:min', 'B', 'B:min', 'N']


def get_device():
    """자동 디바이스 감지"""
    import torch
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    else:
        return "cpu"


class ChordDetector:
    """BTC (Bi-directional Transformer) 기반 코드 인식"""

    def __init__(
        self,
        large_voca: bool = False,
        device: str = "auto"
    ):
        """
        Args:
            large_voca: True면 170개 대어휘 코드, False면 25개 메이저/마이너
            device: cuda/mps/cpu/auto
        """
        self.large_voca = large_voca
        self.device = device if device != "auto" else get_device()
        self._model = None
        self._config = None
        self._mean = None
        self._std = None
        self._idx_to_chord = None

    def _load_model(self):
        """BTC 모델 로드"""
        if self._model is not None:
            return

        import torch

        try:
            from btc_model import BTC_model
            from utils.hparams import HParams
        except ImportError:
            raise RuntimeError(
                "BTC model not found. Make sure models/btc exists.\n"
                "Clone: git clone https://github.com/jayg996/BTC-ISMIR19.git models/btc"
            )

        logger.info(f"Loading BTC model on {self.device}...")

        # Config 로드
        config_path = BTC_PATH / "run_config.yaml"
        self._config = HParams.load(str(config_path))

        # Large vocab 설정
        if self.large_voca:
            self._config.feature['large_voca'] = True
            self._config.model['num_chords'] = 170
            model_file = BTC_PATH / "test" / "btc_model_large_voca.pt"
            self._idx_to_chord = self._get_large_voca_mapping()
        else:
            self._config.model['num_chords'] = 25
            model_file = BTC_PATH / "test" / "btc_model.pt"
            self._idx_to_chord = IDX2CHORD

        # 모델 생성
        self._model = BTC_model(config=self._config.model)

        # 가중치 로드
        if not model_file.exists():
            raise FileNotFoundError(f"Model file not found: {model_file}")

        # PyTorch 2.6+: weights_only=False 필요 (BTC 모델은 numpy 배열 포함)
        checkpoint = torch.load(model_file, map_location=self.device, weights_only=False)
        self._mean = checkpoint['mean']
        self._std = checkpoint['std']
        self._model.load_state_dict(checkpoint['model'])

        self._model.to(self.device)
        self._model.eval()

        logger.info(f"BTC model loaded ({self._config.model['num_chords']} chords)")

    def _get_large_voca_mapping(self) -> Dict[int, str]:
        """170개 대어휘 코드 매핑"""
        root_list = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
        quality_list = ['min', 'maj', 'dim', 'aug', 'min6', 'maj6', 'min7', 'minmaj7',
                       'maj7', '7', 'dim7', 'hdim7', 'sus2', 'sus4']

        idx2chord = {}
        idx2chord[169] = 'N'
        idx2chord[168] = 'X'

        for i in range(168):
            root = root_list[i // 14]
            quality = quality_list[i % 14]
            if i % 14 != 1:
                chord = f"{root}:{quality}"
            else:
                chord = root
            idx2chord[i] = chord

        return idx2chord

    def _audio_to_features(self, audio_path: Path) -> Tuple[np.ndarray, float, float]:
        """오디오 파일을 CQT 특성으로 변환"""
        import librosa

        config = self._config

        # 오디오 로드
        wav, sr = librosa.load(str(audio_path), sr=config.mp3['song_hz'], mono=True)

        # CQT 계산 (10초 단위로 처리)
        song_hz = config.mp3['song_hz']
        inst_len = config.mp3['inst_len']

        feature = None
        current_idx = 0

        while current_idx + song_hz * inst_len < len(wav):
            start_idx = int(current_idx)
            end_idx = int(current_idx + song_hz * inst_len)

            tmp = librosa.cqt(
                wav[start_idx:end_idx],
                sr=sr,
                n_bins=config.feature['n_bins'],
                bins_per_octave=config.feature['bins_per_octave'],
                hop_length=config.feature['hop_length']
            )

            if feature is None:
                feature = tmp
            else:
                feature = np.concatenate((feature, tmp), axis=1)

            current_idx = end_idx

        # 마지막 세그먼트
        if current_idx < len(wav):
            tmp = librosa.cqt(
                wav[current_idx:],
                sr=sr,
                n_bins=config.feature['n_bins'],
                bins_per_octave=config.feature['bins_per_octave'],
                hop_length=config.feature['hop_length']
            )
            if feature is None:
                feature = tmp
            else:
                feature = np.concatenate((feature, tmp), axis=1)

        # 로그 스케일
        feature = np.log(np.abs(feature) + 1e-6)

        feature_per_second = inst_len / config.model['timestep']
        song_length_second = len(wav) / song_hz

        return feature, feature_per_second, song_length_second

    def detect(self, audio_path: Path) -> List[ChordEvent]:
        """
        오디오 파일에서 코드 인식

        Args:
            audio_path: 오디오 파일 경로 (WAV/MP3)

        Returns:
            ChordEvent 리스트
        """
        import torch

        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        # 모델 로드
        self._load_model()

        logger.info(f"Detecting chords: {audio_path}")

        # 특성 추출
        feature, time_unit, song_length = self._audio_to_features(audio_path)
        logger.info(f"Feature shape: {feature.shape}, song length: {song_length:.1f}s")

        # 정규화
        feature = feature.T
        feature = (feature - self._mean) / self._std

        # 패딩
        n_timestep = self._config.model['timestep']
        num_pad = n_timestep - (feature.shape[0] % n_timestep)
        feature = np.pad(feature, ((0, num_pad), (0, 0)), mode="constant", constant_values=0)
        num_instance = feature.shape[0] // n_timestep

        # 추론
        chords = []
        start_time = 0.0
        prev_chord = None

        with torch.no_grad():
            feature_tensor = torch.tensor(feature, dtype=torch.float32).unsqueeze(0).to(self.device)

            for t in range(num_instance):
                # BTC 모델 추론
                segment = feature_tensor[:, n_timestep * t:n_timestep * (t + 1), :]
                encoder_output, _ = self._model.self_attn_layers(segment)
                prediction, _ = self._model.output_layer(encoder_output)
                prediction = prediction.squeeze()

                # 프레임별 코드 결정
                for i in range(n_timestep):
                    current_chord_idx = prediction[i].item()
                    current_time = time_unit * (n_timestep * t + i)

                    # 첫 프레임 처리
                    if prev_chord is None:
                        prev_chord = current_chord_idx
                        continue

                    # 코드 변경 감지
                    if current_chord_idx != prev_chord:
                        chord_name = self._idx_to_chord[prev_chord]
                        if isinstance(self._idx_to_chord, list):
                            chord_name = self._idx_to_chord[prev_chord]
                        else:
                            chord_name = self._idx_to_chord.get(prev_chord, 'N')

                        chords.append(ChordEvent(
                            start_time=start_time,
                            end_time=current_time,
                            chord_name=chord_name
                        ))
                        start_time = current_time
                        prev_chord = current_chord_idx

                    # 마지막 프레임 처리
                    if t == num_instance - 1 and i + num_pad == n_timestep:
                        if start_time != current_time:
                            chord_name = self._idx_to_chord[prev_chord] if isinstance(self._idx_to_chord, list) else self._idx_to_chord.get(prev_chord, 'N')
                            chords.append(ChordEvent(
                                start_time=start_time,
                                end_time=current_time,
                                chord_name=chord_name
                            ))
                        break

        # 너무 짧은 코드 필터링 (0.2초 미만)
        chords = [c for c in chords if c.duration >= 0.2]

        logger.info(f"Detected {len(chords)} chord events")
        return chords

    def get_chord_at_time(
        self,
        chords: List[ChordEvent],
        time: float
    ) -> Optional[ChordEvent]:
        """특정 시간의 코드 반환"""
        for chord in chords:
            if chord.start_time <= time < chord.end_time:
                return chord
        return None

    def get_chords_in_range(
        self,
        chords: List[ChordEvent],
        start_time: float,
        end_time: float
    ) -> List[ChordEvent]:
        """시간 범위 내 코드들 반환"""
        return [
            c for c in chords
            if c.start_time < end_time and c.end_time > start_time
        ]

    def to_lab_format(self, chords: List[ChordEvent]) -> str:
        """MIREX LAB 포맷으로 변환"""
        lines = []
        for chord in chords:
            lines.append(f"{chord.start_time:.6f}\t{chord.end_time:.6f}\t{chord.chord_name}")
        return '\n'.join(lines)

    def save_lab(self, chords: List[ChordEvent], output_path: Path):
        """LAB 파일로 저장"""
        output_path = Path(output_path)
        with open(output_path, 'w') as f:
            f.write(self.to_lab_format(chords))
        logger.info(f"Saved chord labels to {output_path}")


# CLI 테스트
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python chord_detector.py <audio_file>")
        sys.exit(1)

    logging.basicConfig(level=logging.INFO)

    detector = ChordDetector(large_voca=False)
    chords = detector.detect(Path(sys.argv[1]))

    print("\nDetected Chords:")
    print("-" * 40)
    for chord in chords:
        print(f"  {chord.start_time:6.2f}s - {chord.end_time:6.2f}s: {chord.display_name:6s} ({chord.duration:.2f}s)")
