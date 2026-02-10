#!/usr/bin/env python3
"""
Tone Matching Benchmark Tool

POD Go 톤 매칭 정확도를 측정하기 위한 벤치마크 시스템.

방법론:
1. Ground Truth 생성: 알려진 POD Go 프리셋으로 기타 녹음
2. 분석: 녹음된 오디오를 우리 시스템으로 분석
3. 비교: 추천된 프리셋 vs 실제 프리셋 비교
4. 지표: 정확도, F1 스코어 측정

Usage:
    # Ground truth 생성 (POD Go로 녹음 후)
    python scripts/benchmark_tone_matching.py create-ground-truth

    # 벤치마크 실행
    python scripts/benchmark_tone_matching.py run

    # 결과 보고서
    python scripts/benchmark_tone_matching.py report
"""

import sys
from pathlib import Path
import json
import logging
from dataclasses import dataclass, asdict, field
from typing import List, Dict, Optional, Tuple
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class GroundTruth:
    """Ground truth 데이터"""
    audio_path: str
    preset_name: str

    # Amp settings (실제 POD Go 설정)
    amp_model: str
    amp_drive: float  # 0-10
    amp_bass: float
    amp_mid: float
    amp_treble: float

    # Cab
    cab_model: str

    # Effects
    has_reverb: bool
    reverb_type: Optional[str] = None
    reverb_mix: float = 0.0

    has_delay: bool = False
    delay_type: Optional[str] = None
    delay_time_ms: float = 0.0
    delay_mix: float = 0.0

    has_chorus: bool = False
    has_compression: bool = False
    has_overdrive: bool = False
    overdrive_drive: float = 0.0

    # 메타데이터
    gain_category: str = ""  # clean, edge, crunch, high_gain
    style: str = ""  # hillsong, bethel, traditional, modern, markers, anointing, etc.
    song_reference: str = ""

    # YouTube URL (있으면 자동 다운로드)
    youtube_url: Optional[str] = None


@dataclass
class BenchmarkResult:
    """단일 테스트 결과"""
    ground_truth: GroundTruth
    predicted_amp: str
    predicted_cab: str
    predicted_gain_category: str
    predicted_style: str
    predicted_effects: Dict

    # 정확도 지표
    amp_match: bool = False
    gain_category_match: bool = False
    style_match: bool = False
    reverb_detected: bool = False
    delay_detected: bool = False
    chorus_detected: bool = False

    # 수치 오차
    drive_error: float = 0.0  # 실제 drive와 추천 drive의 차이


@dataclass
class BenchmarkReport:
    """전체 벤치마크 보고서"""
    total_tests: int

    # 정확도 (%)
    amp_accuracy: float
    gain_category_accuracy: float
    style_accuracy: float

    # Effect Detection F1
    reverb_precision: float
    reverb_recall: float
    reverb_f1: float

    delay_precision: float
    delay_recall: float
    delay_f1: float

    chorus_precision: float
    chorus_recall: float
    chorus_f1: float

    # 평균 오차
    avg_drive_error: float

    # 개별 결과
    results: List[BenchmarkResult] = field(default_factory=list)


# ========================================
# Ground Truth 데이터셋 (예시)
# ========================================

SAMPLE_GROUND_TRUTHS = [
    # Clean 톤들
    GroundTruth(
        audio_path="benchmark/clean_ambient.wav",
        preset_name="Hillsong Clean Ambient",
        amp_model="US Deluxe Nrm",
        amp_drive=2.5,
        amp_bass=5.0,
        amp_mid=5.5,
        amp_treble=6.0,
        cab_model="1x12 US Deluxe",
        has_reverb=True,
        reverb_type="Glitz",
        reverb_mix=0.35,
        has_delay=True,
        delay_type="Dual Delay",
        delay_time_ms=375,
        delay_mix=0.25,
        has_chorus=True,
        gain_category="clean",
        style="hillsong",
        song_reference="What A Beautiful Name"
    ),
    GroundTruth(
        audio_path="benchmark/clean_traditional.wav",
        preset_name="Traditional CCM Clean",
        amp_model="US Deluxe Nrm",
        amp_drive=1.5,
        amp_bass=4.5,
        amp_mid=5.0,
        amp_treble=5.5,
        cab_model="1x12 US Deluxe",
        has_reverb=True,
        reverb_type="Room",
        reverb_mix=0.20,
        has_delay=False,
        gain_category="clean",
        style="traditional",
        song_reference="주 하나님 지으신 모든 세계"
    ),

    # Edge 톤들
    GroundTruth(
        audio_path="benchmark/edge_bethel.wav",
        preset_name="Bethel Edge",
        amp_model="Litigator",
        amp_drive=4.5,
        amp_bass=5.0,
        amp_mid=6.0,
        amp_treble=6.5,
        cab_model="1x12 Cali V30",
        has_reverb=True,
        reverb_type="Plate",
        reverb_mix=0.30,
        has_delay=True,
        delay_type="Simple Delay",
        delay_time_ms=450,
        delay_mix=0.20,
        has_compression=True,
        gain_category="edge",
        style="bethel",
        song_reference="Goodness of God"
    ),
    GroundTruth(
        audio_path="benchmark/edge_hillsong.wav",
        preset_name="Hillsong Edge Shimmer",
        amp_model="Litigator",
        amp_drive=3.5,
        amp_bass=4.5,
        amp_mid=5.5,
        amp_treble=7.0,
        cab_model="1x12 Cali V30",
        has_reverb=True,
        reverb_type="Glitz",
        reverb_mix=0.40,
        has_delay=True,
        delay_type="Dual Delay",
        delay_time_ms=500,
        delay_mix=0.30,
        has_chorus=True,
        gain_category="edge",
        style="hillsong",
        song_reference="Who You Say I Am"
    ),

    # Crunch 톤들
    GroundTruth(
        audio_path="benchmark/crunch_modern.wav",
        preset_name="Modern Worship Crunch",
        amp_model="Matchstick Ch1",
        amp_drive=6.0,
        amp_bass=5.5,
        amp_mid=6.0,
        amp_treble=5.5,
        cab_model="4x12 Greenback 25",
        has_reverb=True,
        reverb_type="Room",
        reverb_mix=0.15,
        has_delay=True,
        delay_type="Simple Delay",
        delay_time_ms=300,
        delay_mix=0.15,
        has_overdrive=True,
        overdrive_drive=4.0,
        gain_category="crunch",
        style="modern",
        song_reference="Build My Life"
    ),
    GroundTruth(
        audio_path="benchmark/crunch_bethel.wav",
        preset_name="Bethel Drive",
        amp_model="Essex A30",
        amp_drive=5.5,
        amp_bass=5.0,
        amp_mid=7.0,
        amp_treble=6.0,
        cab_model="2x12 Blue Bell",
        has_reverb=True,
        reverb_type="Plate",
        reverb_mix=0.25,
        has_delay=True,
        delay_type="Mod Delay",
        delay_time_ms=380,
        delay_mix=0.20,
        has_compression=True,
        gain_category="crunch",
        style="bethel",
        song_reference="Raise A Hallelujah"
    ),

    # High Gain 톤
    GroundTruth(
        audio_path="benchmark/high_gain_modern.wav",
        preset_name="Modern High Gain",
        amp_model="Cali Rectifire",
        amp_drive=7.5,
        amp_bass=6.0,
        amp_mid=5.0,
        amp_treble=6.5,
        cab_model="4x12 XXL V30",
        has_reverb=True,
        reverb_type="Room",
        reverb_mix=0.10,
        has_delay=False,
        has_compression=True,
        has_overdrive=True,
        overdrive_drive=6.0,
        gain_category="high_gain",
        style="modern",
        song_reference="King of Kings (빌드업)"
    ),
]


# ========================================
# 한국 예배 곡 유튜브 벤치마크 데이터셋
# ========================================

KOREAN_WORSHIP_GROUND_TRUTHS = [
    # === 마커스 워십 ===
    # 여호와의 집으로 올라가 - 공식 유튜브 (검증됨)
    GroundTruth(
        audio_path="benchmark/markers_1.wav",
        preset_name="Markers 여호와의 집으로",
        amp_model="US Deluxe Nrm",
        amp_drive=2.5,
        amp_bass=4.5,
        amp_mid=5.0,
        amp_treble=6.0,
        cab_model="1x12 US Deluxe",
        has_reverb=True,
        reverb_type="Hall",
        reverb_mix=0.40,
        has_delay=True,
        delay_type="Dual Delay",
        delay_time_ms=375,
        delay_mix=0.30,
        has_chorus=True,
        gain_category="edge",
        style="markers",
        song_reference="여호와의 집으로 올라가",
        youtube_url="https://www.youtube.com/watch?v=lCeGMsFkXUE"
    ),
    # 주만 의지해 - 마커스워십 공식 (검증됨)
    GroundTruth(
        audio_path="benchmark/markers_2.wav",
        preset_name="Markers 주만 의지해",
        amp_model="Litigator",
        amp_drive=3.5,
        amp_bass=5.0,
        amp_mid=5.5,
        amp_treble=6.0,
        cab_model="1x12 Cali IV",
        has_reverb=True,
        reverb_type="Hall",
        reverb_mix=0.35,
        has_delay=True,
        delay_time_ms=420,
        delay_mix=0.25,
        has_chorus=True,
        gain_category="edge",
        style="markers",
        song_reference="주만 의지해 (Trust Him)",
        youtube_url="https://www.youtube.com/watch?v=Dy82rJfUvNQ"
    ),

    # === 어노인팅 ===
    # 소원 (One Thing) - 어노인팅 예배캠프 2016 공식
    GroundTruth(
        audio_path="benchmark/anointing_1.wav",
        preset_name="Anointing 소원",
        amp_model="US Deluxe Nrm",
        amp_drive=2.0,
        amp_bass=5.5,
        amp_mid=5.0,
        amp_treble=5.0,
        cab_model="1x12 US Deluxe",
        has_reverb=True,
        reverb_type="Plate",
        reverb_mix=0.30,
        has_delay=True,
        delay_time_ms=350,
        delay_mix=0.20,
        has_chorus=False,
        gain_category="clean",
        style="anointing",
        song_reference="소원 (One Thing)",
        youtube_url="https://www.youtube.com/watch?v=HHupVXtnjRs"
    ),
    # 예수 우리들의 밝은 빛 - 어노인팅 2021 공식
    GroundTruth(
        audio_path="benchmark/anointing_2.wav",
        preset_name="Anointing 예수 밝은 빛",
        amp_model="US Deluxe Nrm",
        amp_drive=2.5,
        amp_bass=5.0,
        amp_mid=5.5,
        amp_treble=5.5,
        cab_model="1x12 US Deluxe",
        has_reverb=True,
        reverb_type="Plate",
        reverb_mix=0.35,
        has_delay=True,
        delay_time_ms=380,
        delay_mix=0.25,
        has_chorus=False,
        gain_category="clean",
        style="anointing",
        song_reference="예수 우리들의 밝은 빛",
        youtube_url="https://www.youtube.com/watch?v=bBsVACE3tkQ"
    ),
    # 하나님이 원하시는 예배는 - 어노인팅 2024 공식
    GroundTruth(
        audio_path="benchmark/anointing_3.wav",
        preset_name="Anointing 원하시는 예배",
        amp_model="US Deluxe Nrm",
        amp_drive=2.0,
        amp_bass=5.5,
        amp_mid=5.0,
        amp_treble=5.0,
        cab_model="1x12 US Deluxe",
        has_reverb=True,
        reverb_type="Plate",
        reverb_mix=0.30,
        has_delay=True,
        delay_time_ms=350,
        delay_mix=0.20,
        has_chorus=False,
        gain_category="clean",
        style="anointing",
        song_reference="하나님이 원하시는 예배는",
        youtube_url="https://www.youtube.com/watch?v=2Po4TGNM_24"
    ),

    # === 힐송 (Hillsong) ===
    # What A Beautiful Name - Hillsong Worship (이전 테스트에서 작동 확인)
    GroundTruth(
        audio_path="benchmark/hillsong_1.wav",
        preset_name="Hillsong Beautiful Name",
        amp_model="Litigator",
        amp_drive=3.0,
        amp_bass=5.0,
        amp_mid=5.5,
        amp_treble=6.5,
        cab_model="1x12 Cali IV",
        has_reverb=True,
        reverb_type="Hall",
        reverb_mix=0.40,
        has_delay=True,
        delay_time_ms=450,
        delay_mix=0.30,
        has_chorus=True,
        gain_category="edge",
        style="hillsong",
        song_reference="What A Beautiful Name",
        youtube_url="https://www.youtube.com/watch?v=nQWFzMvCfLE"
    ),
    # In Control - Hillsong Worship
    GroundTruth(
        audio_path="benchmark/hillsong_2.wav",
        preset_name="Hillsong In Control",
        amp_model="Litigator",
        amp_drive=3.5,
        amp_bass=5.0,
        amp_mid=5.5,
        amp_treble=6.0,
        cab_model="1x12 Cali IV",
        has_reverb=True,
        reverb_type="Hall",
        reverb_mix=0.35,
        has_delay=True,
        delay_time_ms=400,
        delay_mix=0.25,
        has_chorus=True,
        gain_category="edge",
        style="hillsong",
        song_reference="In Control",
        youtube_url="https://www.youtube.com/watch?v=rW9MbYQrTUI"
    ),

    # === 마커스 워십 추가 ===
    # 믿음과 삶 - 마커스워십 공식
    GroundTruth(
        audio_path="benchmark/markers_3.wav",
        preset_name="Markers 믿음과 삶",
        amp_model="US Deluxe Nrm",
        amp_drive=2.5,
        amp_bass=5.0,
        amp_mid=5.0,
        amp_treble=5.5,
        cab_model="1x12 US Deluxe",
        has_reverb=True,
        reverb_type="Hall",
        reverb_mix=0.35,
        has_delay=True,
        delay_time_ms=360,
        delay_mix=0.25,
        has_chorus=True,
        gain_category="edge",
        style="markers",
        song_reference="믿음과 삶 (Faith and Life)",
        youtube_url="https://www.youtube.com/watch?v=cSu0JoIWP7g"
    ),
    # 예수 늘 함께 하시네 - 마커스워십 공식
    GroundTruth(
        audio_path="benchmark/markers_4.wav",
        preset_name="Markers 예수 늘 함께",
        amp_model="US Deluxe Nrm",
        amp_drive=2.0,
        amp_bass=5.0,
        amp_mid=5.5,
        amp_treble=5.5,
        cab_model="1x12 US Deluxe",
        has_reverb=True,
        reverb_type="Hall",
        reverb_mix=0.40,
        has_delay=True,
        delay_time_ms=400,
        delay_mix=0.30,
        has_chorus=True,
        gain_category="clean",
        style="markers",
        song_reference="예수 늘 함께 하시네",
        youtube_url="https://www.youtube.com/watch?v=4v0oHeJ8-2k"
    ),

    # === 어노인팅 추가 ===
    # 내 마음 속 전부를 - 어노인팅 예배캠프 2015
    GroundTruth(
        audio_path="benchmark/anointing_4.wav",
        preset_name="Anointing 내 마음 속 전부를",
        amp_model="US Deluxe Nrm",
        amp_drive=2.0,
        amp_bass=5.5,
        amp_mid=5.0,
        amp_treble=5.0,
        cab_model="1x12 US Deluxe",
        has_reverb=True,
        reverb_type="Plate",
        reverb_mix=0.30,
        has_delay=True,
        delay_time_ms=340,
        delay_mix=0.20,
        has_chorus=False,
        gain_category="clean",
        style="anointing",
        song_reference="내 마음 속 전부를",
        youtube_url="https://www.youtube.com/watch?v=UQvk71-ELeI"
    ),

    # === 위러브 (WELOVE) ===
    # 어둔날 다 지나고 - 위러브 공식
    GroundTruth(
        audio_path="benchmark/welove_1.wav",
        preset_name="WeLove 어둔날 다 지나고",
        amp_model="Litigator",
        amp_drive=3.0,
        amp_bass=4.5,
        amp_mid=5.5,
        amp_treble=6.5,
        cab_model="1x12 Cali IV",
        has_reverb=True,
        reverb_type="Hall",
        reverb_mix=0.45,
        has_delay=True,
        delay_time_ms=420,
        delay_mix=0.30,
        has_chorus=True,
        gain_category="edge",
        style="welove",
        song_reference="어둔날 다 지나고",
        youtube_url="https://www.youtube.com/watch?v=EqDL2-OW1Z4"
    ),

    # === 예수전도단 (YWAM) ===
    # 나의 하나님은 - 예수전도단 화요모임 2024
    GroundTruth(
        audio_path="benchmark/ywam_1.wav",
        preset_name="YWAM 나의 하나님은",
        amp_model="Litigator",
        amp_drive=3.5,
        amp_bass=5.0,
        amp_mid=5.5,
        amp_treble=6.0,
        cab_model="1x12 Cali IV",
        has_reverb=True,
        reverb_type="Hall",
        reverb_mix=0.35,
        has_delay=True,
        delay_time_ms=380,
        delay_mix=0.25,
        has_chorus=False,
        gain_category="edge",
        style="ywam",
        song_reference="나의 하나님은",
        youtube_url="https://www.youtube.com/watch?v=ullZBF3CkiY"
    ),

    # === 팀룩워십 (TLMW) ===
    # 주께 붙들립니다 - 팀룩워십 라이브
    GroundTruth(
        audio_path="benchmark/teamlook_1.wav",
        preset_name="TeamLook 주께 붙들립니다",
        amp_model="Litigator",
        amp_drive=3.0,
        amp_bass=5.0,
        amp_mid=6.0,
        amp_treble=6.0,
        cab_model="1x12 Cali IV",
        has_reverb=True,
        reverb_type="Hall",
        reverb_mix=0.35,
        has_delay=True,
        delay_time_ms=400,
        delay_mix=0.25,
        has_chorus=True,
        gain_category="edge",
        style="teamlook",
        song_reference="주께 붙들립니다",
        youtube_url="https://www.youtube.com/watch?v=Fii5b6zvM6o"
    ),

    # === 제이어스 (J-US / GCN 경배와찬양) ===
    # 문들아 머리 들어라 - 제이어스 라이브
    GroundTruth(
        audio_path="benchmark/gcn_1.wav",
        preset_name="GCN 문들아 머리 들어라",
        amp_model="US Deluxe Nrm",
        amp_drive=2.5,
        amp_bass=5.0,
        amp_mid=5.5,
        amp_treble=5.5,
        cab_model="1x12 US Deluxe",
        has_reverb=True,
        reverb_type="Room",
        reverb_mix=0.25,
        has_delay=True,
        delay_time_ms=350,
        delay_mix=0.20,
        has_chorus=False,
        gain_category="edge",
        style="gcn",
        song_reference="문들아 머리 들어라",
        youtube_url="https://www.youtube.com/watch?v=p3BBGQMSjNc"
    ),
]


class ToneBenchmark:
    """톤 매칭 벤치마크 실행기"""

    def __init__(self, ground_truths: List[GroundTruth] = None, use_korean: bool = False):
        if use_korean:
            self.ground_truths = ground_truths or KOREAN_WORSHIP_GROUND_TRUTHS
        else:
            self.ground_truths = ground_truths or SAMPLE_GROUND_TRUTHS
        self.results: List[BenchmarkResult] = []

    def _download_youtube(self, url: str, output_path: Path) -> Optional[Path]:
        """YouTube에서 기타 트랙 추출"""
        try:
            from src.audio_extractor import AudioExtractor
            from src.source_separator import SourceSeparator

            output_dir = output_path.parent
            output_dir.mkdir(parents=True, exist_ok=True)

            # 1. YouTube 오디오 추출
            extractor = AudioExtractor(output_dir=output_dir)
            audio_path, metadata = extractor.extract(url, output_name="temp_audio")

            # 2. 기타 분리
            separator = SourceSeparator(
                model="htdemucs_6s",
                output_dir=output_dir / "separated"
            )
            guitar_path = separator.get_guitar(audio_path)

            # 3. 파일 이동
            import shutil
            shutil.move(str(guitar_path), str(output_path))

            logger.info(f"Downloaded and separated: {output_path}")
            return output_path

        except Exception as e:
            logger.error(f"Failed to download {url}: {e}")
            return None

    def run(self, audio_dir: Path = None, download_if_missing: bool = True) -> BenchmarkReport:
        """벤치마크 실행"""
        from src.tone_analyzer import ToneAnalyzer
        from src.preset_matcher import PresetMatcher

        analyzer = ToneAnalyzer()
        matcher = PresetMatcher()

        self.results = []

        for gt in self.ground_truths:
            # 오디오 파일 경로 확인
            if audio_dir:
                audio_path = audio_dir / Path(gt.audio_path).name
            else:
                audio_path = Path(gt.audio_path)

            # 파일이 없고 YouTube URL이 있으면 다운로드
            if not audio_path.exists():
                if download_if_missing and gt.youtube_url:
                    logger.info(f"Downloading from YouTube: {gt.song_reference}")
                    downloaded = self._download_youtube(gt.youtube_url, audio_path)
                    if not downloaded:
                        logger.warning(f"Download failed, skipping: {gt.preset_name}")
                        continue
                else:
                    logger.warning(f"Audio not found: {audio_path}, skipping...")
                    continue

            logger.info(f"Testing: {gt.preset_name}")

            # 분석
            try:
                tone_profile = analyzer.analyze(str(audio_path))
                preset = matcher.match(tone_profile)
            except Exception as e:
                logger.error(f"Analysis failed for {gt.preset_name}: {e}")
                continue

            # 결과 비교
            result = BenchmarkResult(
                ground_truth=gt,
                predicted_amp=preset.amp_model,
                predicted_cab=preset.cab_model,
                predicted_gain_category=tone_profile.gain_category,
                predicted_style=tone_profile.style_estimate,
                predicted_effects={
                    'reverb': tone_profile.has_reverb,
                    'delay': tone_profile.has_delay,
                    'chorus': tone_profile.effects.has_chorus if tone_profile.effects else False
                }
            )

            # 정확도 계산
            result.amp_match = (preset.amp_model == gt.amp_model)
            result.gain_category_match = (tone_profile.gain_category == gt.gain_category)
            result.style_match = (tone_profile.style_estimate == gt.style)
            result.reverb_detected = (tone_profile.has_reverb == gt.has_reverb)
            result.delay_detected = (tone_profile.has_delay == gt.has_delay)

            if tone_profile.effects:
                result.chorus_detected = (tone_profile.effects.has_chorus == gt.has_chorus)

            # Drive 오차
            result.drive_error = abs(preset.drive - gt.amp_drive)

            self.results.append(result)

            # 로그
            status = "✓" if result.gain_category_match else "✗"
            logger.info(f"  {status} Gain: {gt.gain_category} → {tone_profile.gain_category}")
            status = "✓" if result.style_match else "✗"
            logger.info(f"  {status} Style: {gt.style} → {tone_profile.style_estimate}")

        return self._generate_report()

    def _generate_report(self) -> BenchmarkReport:
        """벤치마크 보고서 생성"""
        if not self.results:
            return BenchmarkReport(
                total_tests=0,
                amp_accuracy=0, gain_category_accuracy=0, style_accuracy=0,
                reverb_precision=0, reverb_recall=0, reverb_f1=0,
                delay_precision=0, delay_recall=0, delay_f1=0,
                chorus_precision=0, chorus_recall=0, chorus_f1=0,
                avg_drive_error=0
            )

        n = len(self.results)

        # 정확도 계산
        amp_accuracy = sum(1 for r in self.results if r.amp_match) / n * 100
        gain_accuracy = sum(1 for r in self.results if r.gain_category_match) / n * 100
        style_accuracy = sum(1 for r in self.results if r.style_match) / n * 100

        # Effect Detection F1 계산
        def calc_f1(detected_key: str, gt_key: str):
            tp = sum(1 for r in self.results
                     if getattr(r, detected_key) and getattr(r.ground_truth, gt_key))
            fp = sum(1 for r in self.results
                     if getattr(r, detected_key) and not getattr(r.ground_truth, gt_key))
            fn = sum(1 for r in self.results
                     if not getattr(r, detected_key) and getattr(r.ground_truth, gt_key))

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

            return precision, recall, f1

        reverb_p, reverb_r, reverb_f1 = calc_f1('reverb_detected', 'has_reverb')
        delay_p, delay_r, delay_f1 = calc_f1('delay_detected', 'has_delay')
        chorus_p, chorus_r, chorus_f1 = calc_f1('chorus_detected', 'has_chorus')

        # 평균 Drive 오차
        avg_drive_error = np.mean([r.drive_error for r in self.results])

        return BenchmarkReport(
            total_tests=n,
            amp_accuracy=amp_accuracy,
            gain_category_accuracy=gain_accuracy,
            style_accuracy=style_accuracy,
            reverb_precision=reverb_p * 100,
            reverb_recall=reverb_r * 100,
            reverb_f1=reverb_f1 * 100,
            delay_precision=delay_p * 100,
            delay_recall=delay_r * 100,
            delay_f1=delay_f1 * 100,
            chorus_precision=chorus_p * 100,
            chorus_recall=chorus_r * 100,
            chorus_f1=chorus_f1 * 100,
            avg_drive_error=avg_drive_error,
            results=self.results
        )

    def print_report(self, report: BenchmarkReport):
        """보고서 출력"""
        print("\n" + "=" * 60)
        print("🎛️  POD Go Tone Matching Benchmark Report")
        print("=" * 60)
        print(f"\n총 테스트: {report.total_tests}개\n")

        print("📊 Classification Accuracy:")
        print(f"  • Gain Category: {report.gain_category_accuracy:.1f}%")
        print(f"  • Style:         {report.style_accuracy:.1f}%")
        print(f"  • Exact Amp:     {report.amp_accuracy:.1f}%")

        print("\n🎚️ Effect Detection (Precision / Recall / F1):")
        print(f"  • Reverb: {report.reverb_precision:.1f}% / {report.reverb_recall:.1f}% / {report.reverb_f1:.1f}%")
        print(f"  • Delay:  {report.delay_precision:.1f}% / {report.delay_recall:.1f}% / {report.delay_f1:.1f}%")
        print(f"  • Chorus: {report.chorus_precision:.1f}% / {report.chorus_recall:.1f}% / {report.chorus_f1:.1f}%")

        print(f"\n🎸 Avg Drive Error: ±{report.avg_drive_error:.2f}")

        print("\n" + "-" * 60)
        print("개별 결과:")
        for r in report.results:
            status = "✓" if r.gain_category_match else "✗"
            print(f"  {status} {r.ground_truth.preset_name}")
            print(f"      Expected: {r.ground_truth.gain_category}/{r.ground_truth.style}")
            print(f"      Got:      {r.predicted_gain_category}/{r.predicted_style}")

        print("=" * 60)


def create_synthetic_test_audio():
    """
    테스트용 합성 오디오 생성

    실제 POD Go 녹음이 없을 때 사용하는 시뮬레이션 오디오.
    각 톤 카테고리의 특성을 재현.
    """
    import numpy as np
    import soundfile as sf

    output_dir = Path("benchmark")
    output_dir.mkdir(exist_ok=True)

    sr = 44100
    duration = 10.0  # 10초
    t = np.linspace(0, duration, int(sr * duration))

    def generate_tone(
        gain_level: float,  # 0-1
        brightness: float,  # 0-1
        has_reverb: bool,
        has_delay: bool,
        has_chorus: bool,
        filename: str
    ):
        # 기본 기타 신호 (여러 하모닉)
        f0 = 110.0  # A2
        signal = np.zeros_like(t)

        # 하모닉 추가
        harmonics = [1, 2, 3, 4, 5, 6]
        for h in harmonics:
            amplitude = 1.0 / (h ** (1.5 - brightness))
            signal += amplitude * np.sin(2 * np.pi * f0 * h * t)

        # 코드 시뮬레이션 (여러 노트)
        chord_notes = [110, 138.59, 164.81, 220]  # Am chord
        for note in chord_notes:
            for h in harmonics[:3]:
                signal += 0.3 / h * np.sin(2 * np.pi * note * h * t)

        # Gain/Distortion 시뮬레이션
        if gain_level > 0.3:
            # Soft clipping
            threshold = 1.0 - gain_level * 0.5
            signal = np.tanh(signal / threshold) * threshold

            # 하모닉 왜곡 추가
            signal += gain_level * 0.2 * np.sin(2 * np.pi * f0 * 3 * t)

        # Reverb 시뮬레이션 (간단한 딜레이 합성)
        if has_reverb:
            reverb = np.zeros_like(signal)
            delays_ms = [23, 47, 73, 97, 131]  # 초기 반사
            for d in delays_ms:
                delay_samples = int(d * sr / 1000)
                decay = 0.3 * np.exp(-d / 100)
                reverb[delay_samples:] += signal[:-delay_samples] * decay
            signal += reverb * 0.4

        # Delay 시뮬레이션
        if has_delay:
            delay_ms = 375
            delay_samples = int(delay_ms * sr / 1000)
            delayed = np.zeros_like(signal)
            for tap in range(1, 4):
                offset = delay_samples * tap
                decay = 0.4 ** tap
                if offset < len(signal):
                    delayed[offset:] += signal[:-offset] * decay
            signal += delayed * 0.3

        # Chorus 시뮬레이션 (LFO 모듈레이션)
        if has_chorus:
            lfo_rate = 1.5  # Hz
            lfo = 0.002 * np.sin(2 * np.pi * lfo_rate * t)  # 2ms 변조
            modulated = np.interp(
                t + lfo,
                t,
                signal
            )
            signal = 0.7 * signal + 0.3 * modulated

        # 노멀라이즈
        signal = signal / np.max(np.abs(signal)) * 0.9

        # 저장
        output_path = output_dir / filename
        sf.write(str(output_path), signal.astype(np.float32), sr)
        logger.info(f"Generated: {output_path}")

        return output_path

    # Clean 톤
    generate_tone(0.1, 0.5, True, True, True, "clean_ambient.wav")
    generate_tone(0.1, 0.4, True, False, False, "clean_traditional.wav")

    # Edge 톤
    generate_tone(0.35, 0.6, True, True, False, "edge_bethel.wav")
    generate_tone(0.3, 0.7, True, True, True, "edge_hillsong.wav")

    # Crunch 톤
    generate_tone(0.55, 0.5, True, True, False, "crunch_modern.wav")
    generate_tone(0.5, 0.6, True, True, False, "crunch_bethel.wav")

    # High Gain 톤
    generate_tone(0.8, 0.6, True, False, False, "high_gain_modern.wav")

    print(f"\n✓ Generated {len(list(output_dir.glob('*.wav')))} test audio files in {output_dir}/")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="POD Go Tone Matching Benchmark")
    parser.add_argument(
        "command",
        choices=["create-test-audio", "run", "run-korean", "report", "list-korean"],
        help="Command to execute"
    )
    parser.add_argument(
        "--audio-dir",
        type=Path,
        default=Path("benchmark"),
        help="Directory containing test audio files"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmark_results.json"),
        help="Output file for results"
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Don't download from YouTube (skip missing files)"
    )

    args = parser.parse_args()

    if args.command == "create-test-audio":
        print("🎸 Generating synthetic test audio files...")
        create_synthetic_test_audio()

    elif args.command == "run":
        print("🎛️ Running Tone Matching Benchmark (Synthetic)...")
        benchmark = ToneBenchmark(use_korean=False)
        report = benchmark.run(args.audio_dir)
        benchmark.print_report(report)

        # 결과 저장
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump({
                'total_tests': report.total_tests,
                'gain_category_accuracy': report.gain_category_accuracy,
                'style_accuracy': report.style_accuracy,
                'amp_accuracy': report.amp_accuracy,
                'reverb_f1': report.reverb_f1,
                'delay_f1': report.delay_f1,
                'chorus_f1': report.chorus_f1,
                'avg_drive_error': float(report.avg_drive_error)
            }, f, indent=2)
        print(f"\n결과 저장: {args.output}")

    elif args.command == "run-korean":
        print("🇰🇷🎛️ Running Korean Worship Benchmark (YouTube)...")
        print("=" * 60)
        print("한국 예배 사역단체별 톤 매칭 벤치마크")
        print("마커스, 어노인팅, 위러브, 팀룩, 아이워십, 예수전도단")
        print("=" * 60)

        benchmark = ToneBenchmark(use_korean=True)
        report = benchmark.run(
            args.audio_dir,
            download_if_missing=not args.no_download
        )
        benchmark.print_report(report)

        # 결과 저장
        output = args.output.with_stem("benchmark_korean_results")
        with open(output, 'w', encoding='utf-8') as f:
            json.dump({
                'type': 'korean_worship',
                'total_tests': report.total_tests,
                'gain_category_accuracy': report.gain_category_accuracy,
                'style_accuracy': report.style_accuracy,
                'amp_accuracy': report.amp_accuracy,
                'reverb_f1': report.reverb_f1,
                'delay_f1': report.delay_f1,
                'chorus_f1': report.chorus_f1,
                'avg_drive_error': float(report.avg_drive_error) if report.avg_drive_error else 0
            }, f, indent=2, ensure_ascii=False)
        print(f"\n결과 저장: {output}")

    elif args.command == "list-korean":
        print("🇰🇷 한국 예배 벤치마크 곡 목록:")
        print("=" * 60)
        for i, gt in enumerate(KOREAN_WORSHIP_GROUND_TRUTHS, 1):
            print(f"{i}. [{gt.style.upper()}] {gt.song_reference}")
            print(f"   Gain: {gt.gain_category}, Style: {gt.style}")
            if gt.youtube_url:
                print(f"   YouTube: {gt.youtube_url}")
            print()

    elif args.command == "report":
        if args.output.exists():
            with open(args.output, 'r') as f:
                results = json.load(f)
            print(json.dumps(results, indent=2, ensure_ascii=False))
        else:
            print(f"No results file found: {args.output}")
            print("Run 'python benchmark_tone_matching.py run' first")


if __name__ == "__main__":
    main()
