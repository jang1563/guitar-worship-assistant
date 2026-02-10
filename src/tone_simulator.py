"""
Tone Simulator - POD Go 프리셋 사운드 시뮬레이션

기타 트랙에 이펙트를 적용하여 프리셋 사운드를 미리 들어볼 수 있습니다.

사용법:
    from src.tone_simulator import ToneSimulator
    from src.preset_matcher import PodGoPreset

    simulator = ToneSimulator()
    preview_path = simulator.apply_preset(guitar_path, preset)
"""

from pathlib import Path
from typing import Optional, List, Dict, Any
from dataclasses import dataclass
import logging
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SimulatedTone:
    """시뮬레이션된 톤 결과"""
    audio_path: Path
    preset_name: str
    duration: float
    sample_rate: int
    description: str = ""


class ToneSimulator:
    """POD Go 프리셋 사운드 시뮬레이터"""

    def __init__(self, output_dir: Path = None, sample_rate: int = 44100):
        """
        Args:
            output_dir: 시뮬레이션 오디오 출력 디렉토리
            sample_rate: 출력 샘플레이트
        """
        self.output_dir = Path(output_dir) if output_dir else Path("outputs/simulated")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.sample_rate = sample_rate

        # pedalboard 사용 가능 여부 확인
        self._pedalboard_available = self._check_pedalboard()

    def _check_pedalboard(self) -> bool:
        """pedalboard 라이브러리 확인"""
        try:
            import pedalboard
            return True
        except ImportError:
            logger.warning("pedalboard not installed. Run: pip install pedalboard")
            return False

    def apply_preset(
        self,
        audio_path: Path,
        preset: 'PodGoPreset',
        output_name: str = None
    ) -> SimulatedTone:
        """
        프리셋을 오디오에 적용하여 시뮬레이션

        Args:
            audio_path: 입력 기타 오디오 (클린 DI 권장)
            preset: POD Go 프리셋
            output_name: 출력 파일명 (없으면 프리셋명 사용)

        Returns:
            SimulatedTone 객체
        """
        if not self._pedalboard_available:
            raise RuntimeError("pedalboard library required. Run: pip install pedalboard")

        from pedalboard import (
            Pedalboard,
            Gain,
            Distortion,
            HighShelfFilter,
            LowShelfFilter,
            Reverb,
            Delay,
            Chorus,
            Compressor,
            Limiter
        )
        from pedalboard.io import AudioFile

        audio_path = Path(audio_path)

        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        # 출력 파일명
        if output_name is None:
            output_name = f"{preset.name}_preview"
        output_path = self.output_dir / f"{output_name}.wav"

        logger.info(f"Simulating preset: {preset.name}")

        # 이펙트 체인 구성
        board = self._build_pedalboard(preset)

        # 오디오 처리
        with AudioFile(str(audio_path)) as f:
            audio = f.read(f.frames)
            sr = f.samplerate

        # 이펙트 적용
        processed = board(audio, sr)

        # 출력 정규화 (클리핑 방지)
        processed = self._normalize(processed)

        # 저장
        with AudioFile(str(output_path), 'w', sr, processed.shape[0]) as f:
            f.write(processed)

        duration = processed.shape[1] / sr

        logger.info(f"Simulated audio saved: {output_path}")

        return SimulatedTone(
            audio_path=output_path,
            preset_name=preset.name,
            duration=duration,
            sample_rate=sr,
            description=preset.description
        )

    def _build_pedalboard(self, preset: 'PodGoPreset') -> 'Pedalboard':
        """프리셋에서 이펙트 체인 구성"""
        from pedalboard import (
            Pedalboard,
            Gain,
            Distortion,
            HighShelfFilter,
            LowShelfFilter,
            PeakFilter,
            Reverb,
            Delay,
            Chorus,
            Compressor,
            Limiter
        )

        effects = []

        # 1. 컴프레서 (있으면)
        for block in preset.effect_blocks:
            if block.type == 'Compressor':
                effects.append(Compressor(
                    threshold_db=-20,
                    ratio=block.params.get('peak_reduction', 3),
                    attack_ms=10,
                    release_ms=100
                ))

        # 2. 드라이브/디스토션
        drive = preset.drive / 10.0  # 0-1 범위로 변환

        if drive > 0.1:
            # 게인 카테고리에 따른 디스토션 양 조절
            if drive < 0.3:  # Clean
                effects.append(Gain(gain_db=drive * 6))  # 약간의 볼륨만
            elif drive < 0.5:  # Edge
                effects.append(Gain(gain_db=6))
                effects.append(Distortion(drive_db=drive * 15))
            elif drive < 0.7:  # Crunch
                effects.append(Gain(gain_db=9))
                effects.append(Distortion(drive_db=drive * 25))
            else:  # High Gain
                effects.append(Gain(gain_db=12))
                effects.append(Distortion(drive_db=drive * 35))

        # 3. EQ (톤 스택 시뮬레이션)
        bass_gain = (preset.bass - 5) * 3  # -15 ~ +15 dB
        mid_gain = (preset.mid - 5) * 3
        treble_gain = (preset.treble - 5) * 3
        presence_gain = (preset.presence - 5) * 2

        # Bass (80-200Hz)
        if abs(bass_gain) > 1:
            effects.append(LowShelfFilter(
                cutoff_frequency_hz=150,
                gain_db=bass_gain,
                q=0.7
            ))

        # Mid (400-2000Hz)
        if abs(mid_gain) > 1:
            effects.append(PeakFilter(
                cutoff_frequency_hz=800,
                gain_db=mid_gain,
                q=1.0
            ))

        # Treble (2000-6000Hz)
        if abs(treble_gain) > 1:
            effects.append(HighShelfFilter(
                cutoff_frequency_hz=3000,
                gain_db=treble_gain,
                q=0.7
            ))

        # Presence (4000-8000Hz)
        if abs(presence_gain) > 1:
            effects.append(HighShelfFilter(
                cutoff_frequency_hz=5000,
                gain_db=presence_gain,
                q=0.7
            ))

        # 4. 모듈레이션 (코러스)
        for block in preset.effect_blocks:
            if block.type == 'Modulation' and 'Chorus' in block.model:
                effects.append(Chorus(
                    rate_hz=block.params.get('speed', 1.0),
                    depth=block.params.get('depth', 0.5),
                    mix=block.params.get('mix', 0.5)
                ))

        # 5. 딜레이
        if preset.delay_type and preset.delay_mix > 0:
            delay_time = preset.delay_time_ms / 1000.0  # 초 단위
            effects.append(Delay(
                delay_seconds=min(delay_time, 2.0),  # 최대 2초
                feedback=preset.delay_feedback / 100.0,
                mix=preset.delay_mix / 100.0
            ))

        # 6. 리버브
        if preset.reverb_type and preset.reverb_mix > 0:
            # 리버브 타입에 따른 룸 사이즈
            room_sizes = {
                'Room': 0.3,
                'Plate': 0.5,
                'Hall': 0.7,
                'Spring': 0.4,
                'Glitz': 0.8,
                'Ganymede': 0.9,
                'Searchlights': 0.85
            }
            room_size = room_sizes.get(preset.reverb_type, 0.5)

            effects.append(Reverb(
                room_size=room_size,
                damping=0.5,
                wet_level=preset.reverb_mix / 100.0,
                dry_level=1.0 - (preset.reverb_mix / 200.0)  # 믹스에 따라 드라이 조절
            ))

        # 7. 리미터 (클리핑 방지)
        effects.append(Limiter(threshold_db=-1.0, release_ms=100))

        return Pedalboard(effects)

    def _normalize(self, audio: np.ndarray, target_db: float = -3.0) -> np.ndarray:
        """오디오 정규화"""
        peak = np.max(np.abs(audio))
        if peak > 0:
            target_linear = 10 ** (target_db / 20)
            audio = audio * (target_linear / peak)
        return audio

    def generate_preset_variations(
        self,
        audio_path: Path,
        base_preset: 'PodGoPreset',
        variations: List[Dict[str, Any]] = None
    ) -> List[SimulatedTone]:
        """
        프리셋의 여러 변형을 생성하여 비교할 수 있게 함

        Args:
            audio_path: 입력 오디오
            base_preset: 기본 프리셋
            variations: 변형 파라미터 목록 (없으면 기본 변형 사용)

        Returns:
            SimulatedTone 목록
        """
        from copy import deepcopy

        if variations is None:
            # 기본 변형: Drive, Reverb 양 변경
            variations = [
                {'name': 'Clean', 'drive_mult': 0.5, 'reverb_mult': 0.8},
                {'name': 'Original', 'drive_mult': 1.0, 'reverb_mult': 1.0},
                {'name': 'More Drive', 'drive_mult': 1.3, 'reverb_mult': 1.0},
                {'name': 'Wet', 'drive_mult': 1.0, 'reverb_mult': 1.5},
            ]

        results = []

        for var in variations:
            # 프리셋 복사 및 수정
            preset_copy = deepcopy(base_preset)

            # 이름 변경
            var_name = var.get('name', 'Variation')
            preset_copy.name = f"{base_preset.name}_{var_name}"

            # 파라미터 조정
            if 'drive_mult' in var:
                preset_copy.drive = min(10.0, preset_copy.drive * var['drive_mult'])

            if 'reverb_mult' in var:
                preset_copy.reverb_mix = min(100.0, preset_copy.reverb_mix * var['reverb_mult'])

            if 'delay_mult' in var:
                preset_copy.delay_mix = min(100.0, preset_copy.delay_mix * var['delay_mult'])

            # 시뮬레이션
            try:
                result = self.apply_preset(
                    audio_path,
                    preset_copy,
                    output_name=preset_copy.name
                )
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to generate variation {var_name}: {e}")

        return results

    def generate_style_comparison(
        self,
        audio_path: Path,
        styles: List[str] = None
    ) -> List[SimulatedTone]:
        """
        여러 스타일의 프리셋을 생성하여 비교

        Args:
            audio_path: 입력 오디오
            styles: 스타일 목록 (없으면 기본 4개 스타일)

        Returns:
            SimulatedTone 목록
        """
        from .preset_matcher import PresetMatcher
        from .tone_analyzer import ToneProfile, EffectChain

        if styles is None:
            styles = ['hillsong', 'bethel', 'markers', 'traditional']

        matcher = PresetMatcher()
        results = []

        for style in styles:
            # 각 스타일의 대표 프리셋 생성
            mock_profile = ToneProfile(
                gain_category='edge',
                eq_category='neutral',
                has_reverb=True,
                reverb_intensity=0.5,
                has_delay=True,
                style_estimate=style,
                confidence=1.0
            )
            mock_profile.effects = EffectChain()

            preset = matcher.match(mock_profile)
            preset.name = f"Style_{style.title()}"

            try:
                result = self.apply_preset(audio_path, preset)
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to generate style {style}: {e}")

        return results


class TonePreviewManager:
    """톤 프리뷰 관리자 - 여러 프리셋을 생성하고 관리"""

    def __init__(self, output_dir: Path = None):
        self.output_dir = Path(output_dir) if output_dir else Path("outputs/previews")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.simulator = ToneSimulator(output_dir=self.output_dir)
        self.previews: Dict[str, SimulatedTone] = {}

    def create_preview_set(
        self,
        guitar_path: Path,
        presets: List['PodGoPreset']
    ) -> Dict[str, SimulatedTone]:
        """
        여러 프리셋의 프리뷰 세트 생성

        Args:
            guitar_path: 기타 오디오 경로
            presets: 프리셋 목록

        Returns:
            {프리셋명: SimulatedTone} 딕셔너리
        """
        self.previews.clear()

        for preset in presets:
            try:
                tone = self.simulator.apply_preset(guitar_path, preset)
                self.previews[preset.name] = tone
            except Exception as e:
                logger.error(f"Failed to create preview for {preset.name}: {e}")

        return self.previews

    def get_comparison_html(self) -> str:
        """프리뷰 비교 HTML 생성"""
        if not self.previews:
            return "<p>No previews available</p>"

        html_parts = [
            '<div class="tone-preview-container">',
            '<h3>🎛️ 톤 프리뷰 비교</h3>',
            '<p>아래 프리셋들을 들어보고 원하는 톤을 선택하세요.</p>',
            '<div class="preview-grid">'
        ]

        for name, tone in self.previews.items():
            html_parts.append(f'''
            <div class="preview-card">
                <h4>{name}</h4>
                <p class="description">{tone.description}</p>
                <audio controls>
                    <source src="{tone.audio_path}" type="audio/wav">
                </audio>
                <button class="select-btn" data-preset="{name}">이 톤 선택</button>
            </div>
            ''')

        html_parts.extend(['</div>', '</div>'])

        return '\n'.join(html_parts)


# CLI 테스트
if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO)

    if len(sys.argv) < 2:
        print("Usage: python tone_simulator.py <guitar_audio.wav> [style]")
        print("Styles: hillsong, bethel, markers, traditional, modern")
        sys.exit(1)

    audio_path = Path(sys.argv[1])
    style = sys.argv[2] if len(sys.argv) > 2 else "hillsong"

    # 프리셋 생성
    from .preset_matcher import PresetMatcher
    from .tone_analyzer import ToneProfile, EffectChain

    matcher = PresetMatcher()

    mock_profile = ToneProfile(
        gain_category='edge',
        eq_category='neutral',
        has_reverb=True,
        reverb_intensity=0.5,
        has_delay=True,
        style_estimate=style,
        confidence=1.0
    )
    mock_profile.effects = EffectChain()

    preset = matcher.match(mock_profile)

    # 시뮬레이션
    simulator = ToneSimulator()
    result = simulator.apply_preset(audio_path, preset)

    print(f"\n✓ Simulated tone saved: {result.audio_path}")
    print(f"  Preset: {result.preset_name}")
    print(f"  Duration: {result.duration:.1f}s")
