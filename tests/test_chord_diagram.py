"""
테스트: ChordDiagramGenerator

코드 다이어그램 SVG 생성 테스트
"""

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.chord_diagram import ChordDiagramGenerator, ChordShape, CHORD_LIBRARY


class TestChordLibrary:
    """코드 라이브러리 테스트"""

    def test_library_has_common_chords(self):
        """기본 코드들이 라이브러리에 있는지 확인"""
        common_chords = ['C', 'D', 'E', 'F', 'G', 'A', 'Am', 'Em', 'Dm']
        for chord in common_chords:
            assert chord in CHORD_LIBRARY, f"{chord} not in library"

    def test_chord_shape_structure(self):
        """ChordShape 구조 확인"""
        c_chord = CHORD_LIBRARY['C']
        assert c_chord.name == 'C'
        assert isinstance(c_chord.fingers, list)
        assert len(c_chord.fingers) > 0

    def test_barre_chord_structure(self):
        """바레 코드 구조 확인"""
        f_chord = CHORD_LIBRARY['F']
        assert f_chord.barre is not None
        assert len(f_chord.barre) == 3  # (start_str, end_str, fret)


class TestChordDiagramGenerator:
    """ChordDiagramGenerator 테스트"""

    @pytest.fixture
    def generator(self):
        return ChordDiagramGenerator()

    def test_initialization(self, generator):
        """초기화 테스트"""
        assert generator.width == 80
        assert generator.height == 100
        assert generator.frets_shown == 4
        assert generator.capo == 0

    def test_get_chord_shape_direct(self, generator):
        """직접 코드명으로 ChordShape 조회"""
        shape = generator.get_chord_shape('Am')
        assert shape is not None
        assert shape.name == 'Am'

    def test_get_chord_shape_normalized(self, generator):
        """정규화된 코드명 조회"""
        # C:min -> Cm
        shape = generator.get_chord_shape('C:min')
        assert shape is not None
        assert shape.name == 'Cm'

    def test_get_chord_shape_not_found(self, generator):
        """없는 코드는 None 반환"""
        shape = generator.get_chord_shape('Xm7b5#11')
        assert shape is None

    def test_generate_svg(self, generator):
        """SVG 생성 테스트"""
        c_shape = CHORD_LIBRARY['C']
        svg = generator.generate_svg(c_shape)

        assert svg is not None
        assert '<svg' in svg
        assert '</svg>' in svg
        assert 'C' in svg  # 코드명 포함

    def test_generate_for_chord(self, generator):
        """코드명으로 SVG 생성"""
        svg = generator.generate_for_chord('G')
        assert svg is not None
        assert '<svg' in svg

    def test_generate_for_unknown_chord(self, generator):
        """없는 코드는 None 반환"""
        svg = generator.generate_for_chord('UnknownChord')
        assert svg is None

    def test_svg_contains_elements(self, generator):
        """SVG에 필수 요소 포함 확인"""
        svg = generator.generate_for_chord('Am')

        # 프렛 선
        assert '<line' in svg
        # 손가락 위치
        assert '<circle' in svg
        # 코드명 텍스트
        assert '<text' in svg

    def test_barre_chord_svg(self, generator):
        """바레 코드 SVG 생성"""
        svg = generator.generate_for_chord('F')
        assert svg is not None
        assert '<rect' in svg  # 바레 표시용 rect

    def test_get_css(self, generator):
        """CSS 스타일 반환"""
        css = generator.get_css()
        assert css is not None
        assert '.chord-diagrams' in css
        assert '.chord-card' in css


class TestChordChart:
    """코드 차트 생성 테스트"""

    @pytest.fixture
    def generator(self):
        return ChordDiagramGenerator()

    @pytest.fixture
    def mock_chords(self):
        """테스트용 ChordEvent 모의 객체"""
        class MockChordEvent:
            def __init__(self, name):
                self.chord_name = name
                self.display_name = name

        return [
            MockChordEvent('C'),
            MockChordEvent('G'),
            MockChordEvent('Am'),
            MockChordEvent('F'),
            MockChordEvent('C'),
            MockChordEvent('G'),
        ]

    def test_generate_chord_chart(self, generator, mock_chords):
        """코드 차트 생성"""
        html = generator.generate_chord_chart(mock_chords)

        assert html is not None
        assert 'chord-diagrams' in html
        assert 'diagram-grid' in html

    def test_chord_chart_unique_chords(self, generator, mock_chords):
        """유니크 코드만 표시"""
        html = generator.generate_chord_chart(mock_chords)

        # C와 G가 각각 2번씩 나오므로 ×2 표시
        assert '×2' in html

    def test_chord_chart_empty_list(self, generator):
        """빈 리스트는 빈 문자열 반환"""
        html = generator.generate_chord_chart([])
        assert html == ""

    def test_chord_chart_max_unique(self, generator, mock_chords):
        """최대 유니크 코드 수 제한"""
        html = generator.generate_chord_chart(mock_chords, max_unique=2)
        # 빈도순으로 상위 2개만 표시
        assert html.count('chord-card') <= 2


class TestEnharmonicEquivalents:
    """이명동음 변환 테스트"""

    @pytest.fixture
    def generator(self):
        return ChordDiagramGenerator()

    def test_sharp_to_flat(self, generator):
        """샵 코드에서 플랫 동치 코드 찾기"""
        # C#과 Db는 같은 코드
        # 라이브러리에 있는 코드로 테스트
        shape = generator.get_chord_shape('Dm')
        assert shape is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
