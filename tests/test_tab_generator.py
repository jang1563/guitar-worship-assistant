"""
테스트: TabGenerator

TAB 생성기 핵심 기능 테스트
"""

import pytest
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.tab_generator import (
    TabGenerator, TabNote, Note, FingeringOptimizer,
    STANDARD_TUNING, STRING_NAMES
)


class TestNote:
    """Note 데이터클래스 테스트"""

    def test_note_creation(self):
        """Note 생성 테스트"""
        note = Note(pitch=60, start_time=0.0, end_time=1.0, velocity=100)
        assert note.pitch == 60
        assert note.start_time == 0.0
        assert note.end_time == 1.0
        assert note.velocity == 100


class TestTabNote:
    """TabNote 데이터클래스 테스트"""

    def test_tab_note_creation(self):
        """TabNote 생성 테스트"""
        tab_note = TabNote(string=2, fret=5, start_time=0.0, end_time=1.0, velocity=100)
        assert tab_note.string == 2
        assert tab_note.fret == 5


class TestFingeringOptimizer:
    """FingeringOptimizer 테스트"""

    @pytest.fixture
    def optimizer(self):
        return FingeringOptimizer()

    def test_get_possible_positions_open_e(self, optimizer):
        """E2 (MIDI 40) 가능한 포지션"""
        positions = optimizer.get_possible_positions(40)  # Low E open
        assert (0, 0) in positions  # 6번줄 오픈

    def test_get_possible_positions_multiple(self, optimizer):
        """여러 포지션이 가능한 노트"""
        positions = optimizer.get_possible_positions(52)  # E3
        # 여러 줄에서 연주 가능
        assert len(positions) >= 2

    def test_get_possible_positions_out_of_range(self, optimizer):
        """연주 불가능한 노트"""
        positions = optimizer.get_possible_positions(20)  # 너무 낮은 음
        assert len(positions) == 0

    def test_fingering_cost_open_string_bonus(self, optimizer):
        """오픈 스트링 보너스"""
        cost_open = optimizer.fingering_cost(None, (0, 0))
        cost_fret = optimizer.fingering_cost(None, (0, 5))
        assert cost_open < cost_fret

    def test_fingering_cost_distance_penalty(self, optimizer):
        """거리에 따른 페널티"""
        cost_close = optimizer.fingering_cost((0, 5), (0, 6))
        cost_far = optimizer.fingering_cost((0, 5), (0, 12))
        assert cost_close < cost_far

    def test_optimize_sequence_empty(self, optimizer):
        """빈 시퀀스"""
        result = optimizer.optimize_sequence([])
        assert result == []

    def test_optimize_sequence_single_note(self, optimizer):
        """단일 노트 최적화"""
        notes = [Note(pitch=52, start_time=0.0, end_time=1.0, velocity=100)]
        result = optimizer.optimize_sequence(notes)
        assert len(result) == 1


class TestTabGenerator:
    """TabGenerator 테스트"""

    @pytest.fixture
    def generator(self):
        return TabGenerator(tempo=120)

    def test_initialization(self, generator):
        """초기화 테스트"""
        assert generator.tempo == 120
        assert generator.capo == 0
        assert generator.transpose == 0

    def test_transpose_notes(self, generator):
        """노트 트랜스포즈"""
        notes = [Note(pitch=60, start_time=0.0, end_time=1.0, velocity=100)]
        transposed = generator.transpose_notes(notes, 2)
        assert transposed[0].pitch == 62

    def test_transpose_notes_zero(self, generator):
        """트랜스포즈 0은 원본 반환"""
        notes = [Note(pitch=60, start_time=0.0, end_time=1.0, velocity=100)]
        transposed = generator.transpose_notes(notes, 0)
        assert transposed == notes

    def test_get_section_icon(self, generator):
        """섹션 아이콘 반환"""
        assert generator._get_section_icon('intro') == '🎬'
        assert generator._get_section_icon('verse') == '📖'
        assert generator._get_section_icon('chorus') == '🎵'
        assert generator._get_section_icon('unknown') == '📍'


class TestTabGeneratorOutput:
    """TabGenerator 출력 테스트"""

    @pytest.fixture
    def generator(self):
        return TabGenerator(tempo=120)

    @pytest.fixture
    def sample_tab_notes(self):
        """샘플 TabNote 리스트"""
        return [
            TabNote(string=0, fret=0, start_time=0.0, end_time=0.5, velocity=100),
            TabNote(string=1, fret=2, start_time=0.5, end_time=1.0, velocity=100),
            TabNote(string=2, fret=2, start_time=1.0, end_time=1.5, velocity=100),
        ]

    def test_to_ascii(self, generator, sample_tab_notes):
        """ASCII TAB 생성"""
        ascii_tab = generator.to_ascii(sample_tab_notes)
        assert ascii_tab is not None
        assert 'Measure' in ascii_tab
        assert 'E' in ascii_tab  # 줄 이름

    def test_to_ascii_empty(self, generator):
        """빈 노트 리스트"""
        ascii_tab = generator.to_ascii([])
        assert 'No notes' in ascii_tab

    def test_to_html(self, generator, sample_tab_notes):
        """HTML 생성"""
        with tempfile.NamedTemporaryFile(suffix='.html', delete=False) as f:
            html_path = Path(f.name)

        generator.to_html(sample_tab_notes, html_path, title="Test TAB")

        assert html_path.exists()
        content = html_path.read_text()
        assert '<html' in content
        assert 'Test TAB' in content
        html_path.unlink()


class TestCapoSuggestion:
    """카포 추천 테스트"""

    @pytest.fixture
    def generator(self):
        return TabGenerator()

    @pytest.fixture
    def mock_chords(self):
        """테스트용 ChordEvent 모의 객체"""
        class MockChordEvent:
            def __init__(self, name):
                self.chord_name = name
                self.display_name = name
                self.start_time = 0.0
                self.end_time = 1.0
                self.root = name[0] if name else ''
                self.quality = name[1:] if len(name) > 1 else ''

        return [
            MockChordEvent('C'),
            MockChordEvent('G'),
            MockChordEvent('Am'),
            MockChordEvent('F'),
        ]

    def test_suggest_capo(self, generator, mock_chords):
        """카포 추천 기본 테스트"""
        result = generator.suggest_capo(mock_chords)

        assert 'capo' in result
        assert 'original_key' in result
        assert 'new_key' in result
        assert 'easy_chord_ratio' in result

    def test_suggest_capo_empty(self, generator):
        """빈 코드 리스트"""
        result = generator.suggest_capo([])
        assert result['capo'] == 0
        assert result['original_key'] == 'Unknown'


class TestSectionMarkers:
    """섹션 마커 테스트"""

    @pytest.fixture
    def generator(self):
        return TabGenerator(tempo=120)

    @pytest.fixture
    def sample_tab_notes(self):
        return [
            TabNote(string=0, fret=0, start_time=0.0, end_time=0.5, velocity=100),
            TabNote(string=1, fret=2, start_time=2.0, end_time=2.5, velocity=100),
        ]

    @pytest.fixture
    def mock_sections(self):
        """테스트용 Section 모의 객체"""
        class MockSection:
            def __init__(self, name, label, start_time, end_time):
                self.name = name
                self.label = label
                self.start_time = start_time
                self.end_time = end_time

        return [
            MockSection('intro', 'Intro', 0.0, 8.0),
            MockSection('verse', 'Verse 1', 8.0, 24.0),
        ]

    def test_html_with_sections(self, generator, sample_tab_notes, mock_sections):
        """섹션 마커가 HTML에 포함되는지 확인"""
        with tempfile.NamedTemporaryFile(suffix='.html', delete=False) as f:
            html_path = Path(f.name)

        generator.to_html(
            sample_tab_notes,
            html_path,
            title="Test",
            sections=mock_sections
        )

        content = html_path.read_text()
        assert 'section-marker' in content
        assert 'Intro' in content
        html_path.unlink()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
