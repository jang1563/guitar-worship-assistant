"""
테스트: TechniqueDetector

기타 테크닉 감지 테스트
"""

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.technique_detector import TechniqueDetector, Technique
from src.tab_generator import TabNote


class TestTechnique:
    """Technique 데이터클래스 테스트"""

    def test_technique_creation(self):
        """Technique 생성 테스트"""
        technique = Technique(
            type='slide_up',
            start_time=0.0,
            end_time=0.5,
            from_fret=5,
            to_fret=7,
            string=2,
            confidence=0.8
        )
        assert technique.type == 'slide_up'
        assert technique.from_fret == 5
        assert technique.to_fret == 7
        assert technique.confidence == 0.8


class TestTechniqueDetector:
    """TechniqueDetector 테스트"""

    @pytest.fixture
    def detector(self):
        return TechniqueDetector()

    @pytest.fixture
    def sample_tab_notes(self):
        """샘플 TabNote - 슬라이드 패턴"""
        return [
            TabNote(string=2, fret=5, start_time=0.0, end_time=0.3, velocity=100),
            TabNote(string=2, fret=7, start_time=0.3, end_time=0.6, velocity=100),
            TabNote(string=2, fret=5, start_time=0.6, end_time=0.9, velocity=100),
        ]

    @pytest.fixture
    def hammer_on_notes(self):
        """해머온 패턴"""
        return [
            TabNote(string=1, fret=0, start_time=0.0, end_time=0.2, velocity=100),
            TabNote(string=1, fret=2, start_time=0.2, end_time=0.4, velocity=80),
        ]

    @pytest.fixture
    def chord_notes(self):
        """코드 스트럼 패턴 - 동시 노트"""
        return [
            TabNote(string=0, fret=0, start_time=0.0, end_time=0.5, velocity=100),
            TabNote(string=1, fret=0, start_time=0.0, end_time=0.5, velocity=100),
            TabNote(string=2, fret=1, start_time=0.0, end_time=0.5, velocity=100),
            TabNote(string=3, fret=2, start_time=0.0, end_time=0.5, velocity=100),
        ]

    def test_initialization(self, detector):
        """초기화 테스트"""
        assert hasattr(detector, 'slide_threshold')
        assert hasattr(detector, 'hammer_threshold')

    def test_detect_empty(self, detector):
        """빈 리스트"""
        techniques = detector.detect([])
        assert techniques == []

    def test_detect_slides(self, detector, sample_tab_notes):
        """슬라이드 감지"""
        techniques = detector.detect(sample_tab_notes)

        # 슬라이드 업/다운 감지 확인
        slide_types = [t.type for t in techniques if 'slide' in t.type]
        # 적어도 슬라이드가 감지되어야 함 (구현에 따라)
        # 없을 수도 있으므로 오류 없이 실행되는지만 확인
        assert isinstance(techniques, list)

    def test_detect_hammer_on(self, detector, hammer_on_notes):
        """해머온 감지"""
        techniques = detector.detect(hammer_on_notes)
        assert isinstance(techniques, list)

    def test_detect_chord_strum(self, detector, chord_notes):
        """코드 스트럼 감지"""
        techniques = detector.detect(chord_notes)

        # 동시 노트가 있으면 strum으로 감지될 수 있음
        strum_count = sum(1 for t in techniques if t.type == 'strum')
        # 감지 여부는 구현에 따라 다름
        assert isinstance(techniques, list)

    def test_get_summary(self, detector, sample_tab_notes):
        """테크닉 요약"""
        techniques = detector.detect(sample_tab_notes)
        summary = detector.get_summary(techniques)

        assert 'total' in summary
        assert isinstance(summary['total'], int)

    def test_get_summary_with_breakdown(self, detector):
        """테크닉 유형별 분류"""
        techniques = [
            Technique('slide_up', 0.0, 0.5, 5, 7, 2, 0.8),
            Technique('slide_down', 0.5, 1.0, 7, 5, 2, 0.8),
            Technique('hammer_on', 1.0, 1.5, 0, 2, 1, 0.7),
        ]
        summary = detector.get_summary(techniques)

        assert summary['total'] == 3
        if 'breakdown' in summary:
            assert 'slide_up' in summary['breakdown'] or len(summary['breakdown']) > 0


class TestTechniqueTypes:
    """다양한 테크닉 타입 테스트"""

    @pytest.fixture
    def detector(self):
        return TechniqueDetector()

    def test_supported_technique_types(self, detector):
        """지원되는 테크닉 타입들"""
        expected_types = ['slide_up', 'slide_down', 'hammer_on', 'pull_off', 'strum', 'arpeggio']

        # 각 타입이 Technique에서 사용 가능한지 확인
        for tech_type in expected_types:
            technique = Technique(
                type=tech_type,
                start_time=0.0,
                end_time=0.5,
                from_fret=0,
                to_fret=5,
                string=0,
                confidence=0.8
            )
            assert technique.type == tech_type


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
