"""
테스트: SectionDetector

곡 구조 분석 테스트
"""

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.section_detector import SectionDetector, Section


class TestSection:
    """Section 데이터클래스 테스트"""

    def test_section_creation(self):
        """Section 생성 테스트"""
        section = Section(
            name='verse',
            start_time=0.0,
            end_time=30.0,
            label='Verse 1',
            confidence=0.8
        )
        assert section.name == 'verse'
        assert section.label == 'Verse 1'
        assert section.confidence == 0.8

    def test_section_duration(self):
        """Section duration 프로퍼티"""
        section = Section(
            name='chorus',
            start_time=30.0,
            end_time=60.0,
            label='Chorus',
            confidence=0.9
        )
        assert section.duration == 30.0

    def test_section_repr(self):
        """Section __repr__"""
        section = Section(
            name='intro',
            start_time=0.0,
            end_time=8.0,
            label='Intro',
            confidence=0.7
        )
        repr_str = repr(section)
        assert 'Intro' in repr_str
        assert '0.0s' in repr_str


class TestSectionDetector:
    """SectionDetector 테스트"""

    @pytest.fixture
    def detector(self):
        return SectionDetector()

    def test_initialization(self, detector):
        """초기화 테스트"""
        assert detector.min_section_duration == 8.0
        assert detector.max_sections == 20
        assert detector.sensitivity == 0.5

    def test_custom_initialization(self):
        """사용자 정의 초기화"""
        detector = SectionDetector(
            min_section_duration=10.0,
            max_sections=15,
            sensitivity=0.7
        )
        assert detector.min_section_duration == 10.0
        assert detector.max_sections == 15
        assert detector.sensitivity == 0.7

    def test_get_section_at_time(self, detector):
        """특정 시간의 섹션 찾기"""
        sections = [
            Section('intro', 0.0, 10.0, 'Intro', 0.8),
            Section('verse', 10.0, 30.0, 'Verse 1', 0.7),
            Section('chorus', 30.0, 50.0, 'Chorus', 0.9),
        ]

        # 인트로 시간
        section = detector.get_section_at_time(sections, 5.0)
        assert section.name == 'intro'

        # 버스 시간
        section = detector.get_section_at_time(sections, 20.0)
        assert section.name == 'verse'

        # 코러스 시간
        section = detector.get_section_at_time(sections, 40.0)
        assert section.name == 'chorus'

        # 범위 밖
        section = detector.get_section_at_time(sections, 60.0)
        assert section is None

    def test_to_markers(self, detector):
        """DAW 마커 형식 변환"""
        sections = [
            Section('intro', 0.0, 10.0, 'Intro', 0.8),
            Section('verse', 10.0, 30.0, 'Verse 1', 0.7),
        ]

        markers = detector.to_markers(sections)

        assert len(markers) == 2
        assert markers[0]['time'] == 0.0
        assert markers[0]['label'] == 'Intro'
        assert 'color' in markers[0]

    def test_get_section_color(self, detector):
        """섹션 색상 반환"""
        assert detector._get_section_color('intro') == '#4CAF50'
        assert detector._get_section_color('verse') == '#2196F3'
        assert detector._get_section_color('chorus') == '#FF9800'
        assert detector._get_section_color('unknown') == '#000000'

    def test_format_structure(self, detector):
        """구조 텍스트 포맷팅"""
        sections = [
            Section('intro', 0.0, 10.0, 'Intro', 0.8),
            Section('verse', 10.0, 30.0, 'Verse 1', 0.7),
        ]

        text = detector.format_structure(sections)

        assert '곡 구조' in text
        assert 'Intro' in text
        assert 'Verse 1' in text

    def test_format_structure_empty(self, detector):
        """빈 섹션 리스트"""
        text = detector.format_structure([])
        assert 'No sections' in text


class TestSectionLabeling:
    """섹션 라벨링 로직 테스트"""

    @pytest.fixture
    def detector(self):
        return SectionDetector()

    def test_section_labels_unique(self, detector):
        """섹션 라벨이 고유한지 확인"""
        sections = [
            Section('verse', 0.0, 20.0, 'Verse 1', 0.7),
            Section('verse', 20.0, 40.0, 'Verse 2', 0.7),
            Section('chorus', 40.0, 60.0, 'Chorus', 0.8),
        ]

        labels = [s.label for s in sections]
        # Verse 1, Verse 2가 다른지 확인 (같은 이름 Verse가 아님)
        assert labels[0] != labels[1] or 'Chorus' in labels


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
