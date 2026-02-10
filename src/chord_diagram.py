"""
Chord Diagram Generator - 기타 코드 다이어그램 생성

SVG 기반 코드 다이어그램 생성
- 오픈 코드 / 바레 코드 지원
- 카포 적용 다이어그램
- HTML 삽입용 인라인 SVG
"""

from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class ChordShape:
    """코드 모양 정보"""
    name: str                    # 표시 코드명 (예: "Am", "G")
    fingers: List[Tuple[int, int, Optional[int]]]  # [(줄, 프렛, 손가락번호), ...]
    barre: Optional[Tuple[int, int, int]] = None   # (시작줄, 끝줄, 프렛) 바레
    muted: List[int] = None      # 뮤트할 줄 (0-indexed)
    open_strings: List[int] = None  # 오픈 줄 (0-indexed)
    base_fret: int = 1           # 시작 프렛 (높은 프렛 코드용)


# 기본 코드 라이브러리 (예배곡에서 자주 사용되는 코드)
CHORD_LIBRARY = {
    # 메이저 코드
    'C': ChordShape(
        name='C',
        fingers=[(1, 1, 1), (2, 2, 2), (4, 3, 3)],
        muted=[5],
        open_strings=[0, 2, 3]
    ),
    'D': ChordShape(
        name='D',
        fingers=[(0, 2, 1), (1, 3, 3), (2, 2, 2)],
        muted=[4, 5],
        open_strings=[3]
    ),
    'E': ChordShape(
        name='E',
        fingers=[(2, 2, 2), (3, 2, 3), (4, 1, 1)],
        open_strings=[0, 1, 5]
    ),
    'F': ChordShape(
        name='F',
        fingers=[(2, 2, 2), (3, 3, 3), (4, 3, 4)],
        barre=(0, 5, 1),
        base_fret=1
    ),
    'G': ChordShape(
        name='G',
        fingers=[(0, 3, 3), (4, 2, 1), (5, 3, 2)],
        open_strings=[1, 2, 3]
    ),
    'A': ChordShape(
        name='A',
        fingers=[(1, 2, 1), (2, 2, 2), (3, 2, 3)],
        muted=[5],
        open_strings=[0, 4]
    ),
    'B': ChordShape(
        name='B',
        fingers=[(1, 4, 2), (2, 4, 3), (3, 4, 4)],
        barre=(0, 4, 2),
        muted=[5],
        base_fret=2
    ),

    # 마이너 코드
    'Am': ChordShape(
        name='Am',
        fingers=[(1, 1, 1), (2, 2, 3), (3, 2, 2)],
        muted=[5],
        open_strings=[0, 4]
    ),
    'Bm': ChordShape(
        name='Bm',
        fingers=[(1, 3, 2), (2, 4, 4), (3, 4, 3)],
        barre=(0, 4, 2),
        muted=[5],
        base_fret=2
    ),
    'Cm': ChordShape(
        name='Cm',
        fingers=[(1, 4, 2), (2, 5, 4), (3, 5, 3)],
        barre=(0, 4, 3),
        muted=[5],
        base_fret=3
    ),
    'Dm': ChordShape(
        name='Dm',
        fingers=[(0, 1, 1), (1, 3, 3), (2, 2, 2)],
        muted=[4, 5],
        open_strings=[3]
    ),
    'Em': ChordShape(
        name='Em',
        fingers=[(3, 2, 2), (4, 2, 3)],
        open_strings=[0, 1, 2, 5]
    ),
    'Fm': ChordShape(
        name='Fm',
        fingers=[(2, 3, 3), (3, 3, 4)],
        barre=(0, 5, 1),
        base_fret=1
    ),
    'Gm': ChordShape(
        name='Gm',
        fingers=[(1, 3, 2), (2, 3, 3)],
        barre=(0, 5, 3),
        base_fret=3
    ),

    # 세븐스 코드
    'C7': ChordShape(
        name='C7',
        fingers=[(1, 1, 1), (2, 2, 2), (3, 3, 3), (4, 3, 4)],
        muted=[5],
        open_strings=[0]
    ),
    'D7': ChordShape(
        name='D7',
        fingers=[(0, 2, 2), (1, 1, 1), (2, 2, 3)],
        muted=[4, 5],
        open_strings=[3]
    ),
    'E7': ChordShape(
        name='E7',
        fingers=[(2, 2, 2), (4, 1, 1)],
        open_strings=[0, 1, 3, 5]
    ),
    'G7': ChordShape(
        name='G7',
        fingers=[(0, 1, 1), (4, 2, 2), (5, 3, 3)],
        open_strings=[1, 2, 3]
    ),
    'A7': ChordShape(
        name='A7',
        fingers=[(1, 2, 1), (3, 2, 2)],
        muted=[5],
        open_strings=[0, 2, 4]
    ),
    'B7': ChordShape(
        name='B7',
        fingers=[(0, 2, 2), (2, 2, 3), (3, 1, 1), (4, 2, 4)],
        muted=[5],
        open_strings=[1]
    ),

    # 마이너 세븐스
    'Am7': ChordShape(
        name='Am7',
        fingers=[(1, 1, 1), (2, 2, 2)],
        muted=[5],
        open_strings=[0, 3, 4]
    ),
    'Bm7': ChordShape(
        name='Bm7',
        fingers=[(1, 3, 2), (2, 2, 1), (3, 4, 4)],
        barre=(0, 4, 2),
        muted=[5],
        base_fret=2
    ),
    'Dm7': ChordShape(
        name='Dm7',
        fingers=[(0, 1, 1), (1, 1, 1), (2, 2, 2)],
        muted=[4, 5],
        open_strings=[3]
    ),
    'Em7': ChordShape(
        name='Em7',
        fingers=[(4, 2, 2)],
        open_strings=[0, 1, 2, 3, 5]
    ),

    # 서스펜디드
    'Dsus4': ChordShape(
        name='Dsus4',
        fingers=[(0, 3, 3), (1, 3, 4), (2, 2, 2)],
        muted=[4, 5],
        open_strings=[3]
    ),
    'Asus4': ChordShape(
        name='Asus4',
        fingers=[(1, 2, 1), (2, 2, 2), (3, 3, 3)],
        muted=[5],
        open_strings=[0, 4]
    ),
    'Asus2': ChordShape(
        name='Asus2',
        fingers=[(2, 2, 1), (3, 2, 2)],
        muted=[5],
        open_strings=[0, 1, 4]
    ),
    'Dsus2': ChordShape(
        name='Dsus2',
        fingers=[(1, 3, 3), (2, 2, 2)],
        muted=[4, 5],
        open_strings=[0, 3]
    ),

    # 메이저 세븐스
    'Cmaj7': ChordShape(
        name='Cmaj7',
        fingers=[(2, 2, 2), (4, 3, 3)],
        muted=[5],
        open_strings=[0, 1, 3]
    ),
    'Dmaj7': ChordShape(
        name='Dmaj7',
        fingers=[(0, 2, 1), (1, 2, 2), (2, 2, 3)],
        muted=[4, 5],
        open_strings=[3]
    ),
    'Gmaj7': ChordShape(
        name='Gmaj7',
        fingers=[(0, 2, 1), (4, 2, 2), (5, 3, 3)],
        open_strings=[1, 2, 3]
    ),
    'Amaj7': ChordShape(
        name='Amaj7',
        fingers=[(1, 2, 1), (2, 1, 1), (3, 2, 2)],
        muted=[5],
        open_strings=[0, 4]
    ),

    # Add9
    'Cadd9': ChordShape(
        name='Cadd9',
        fingers=[(1, 1, 1), (2, 2, 2), (4, 3, 3), (5, 3, 4)],
        muted=[],
        open_strings=[0, 3]
    ),
    'Gadd9': ChordShape(
        name='Gadd9',
        fingers=[(0, 3, 3), (1, 3, 4), (4, 2, 1), (5, 3, 2)],
        open_strings=[2, 3]
    ),
}


class ChordDiagramGenerator:
    """기타 코드 다이어그램 SVG 생성기"""

    def __init__(
        self,
        width: int = 80,
        height: int = 100,
        frets_shown: int = 4,
        capo: int = 0
    ):
        self.width = width
        self.height = height
        self.frets_shown = frets_shown
        self.capo = capo

        # 레이아웃 계산
        self.padding = 15
        self.string_spacing = (width - 2 * self.padding) / 5
        self.fret_spacing = (height - 2 * self.padding - 15) / frets_shown

    def get_chord_shape(self, chord_name: str) -> Optional[ChordShape]:
        """코드명으로 ChordShape 조회"""
        # 정규화: Cm → Cm, C:min → Cm
        normalized = chord_name.replace(':min', 'm').replace(':maj', '')
        normalized = normalized.replace(':7', '7').replace(':min7', 'm7')
        normalized = normalized.replace(':maj7', 'maj7').replace(':sus4', 'sus4')
        normalized = normalized.replace(':sus2', 'sus2').replace(':add9', 'add9')

        if normalized in CHORD_LIBRARY:
            return CHORD_LIBRARY[normalized]

        # 샵/플랫 변환 시도
        enharmonic = {
            'C#': 'Db', 'D#': 'Eb', 'F#': 'Gb', 'G#': 'Ab', 'A#': 'Bb',
            'Db': 'C#', 'Eb': 'D#', 'Gb': 'F#', 'Ab': 'G#', 'Bb': 'A#',
        }

        for orig, alt in enharmonic.items():
            alt_name = normalized.replace(orig, alt)
            if alt_name in CHORD_LIBRARY:
                return CHORD_LIBRARY[alt_name]

        return None

    def generate_svg(self, chord_shape: ChordShape) -> str:
        """ChordShape에서 SVG 다이어그램 생성"""
        svg_parts = []

        # SVG 시작
        svg_parts.append(f'''<svg width="{self.width}" height="{self.height}" viewBox="0 0 {self.width} {self.height}" xmlns="http://www.w3.org/2000/svg">''')

        # 배경
        svg_parts.append(f'<rect width="{self.width}" height="{self.height}" fill="none"/>')

        # 코드명
        svg_parts.append(f'<text x="{self.width/2}" y="12" text-anchor="middle" font-family="Arial, sans-serif" font-size="12" font-weight="bold" fill="#333">{chord_shape.name}</text>')

        # 너트 (1프렛) 또는 프렛 번호
        nut_y = self.padding + 15
        if chord_shape.base_fret == 1:
            # 너트 (두꺼운 선)
            svg_parts.append(f'<line x1="{self.padding}" y1="{nut_y}" x2="{self.width - self.padding}" y2="{nut_y}" stroke="#333" stroke-width="3"/>')
        else:
            # 프렛 번호 표시
            svg_parts.append(f'<text x="{self.padding - 8}" y="{nut_y + self.fret_spacing/2 + 4}" font-family="Arial" font-size="10" fill="#666">{chord_shape.base_fret}fr</text>')

        # 프렛 선
        for i in range(self.frets_shown + 1):
            y = nut_y + i * self.fret_spacing
            svg_parts.append(f'<line x1="{self.padding}" y1="{y}" x2="{self.width - self.padding}" y2="{y}" stroke="#999" stroke-width="1"/>')

        # 줄 (6줄)
        for i in range(6):
            x = self.padding + i * self.string_spacing
            svg_parts.append(f'<line x1="{x}" y1="{nut_y}" x2="{x}" y2="{nut_y + self.frets_shown * self.fret_spacing}" stroke="#666" stroke-width="1"/>')

        # 바레 표시
        if chord_shape.barre:
            start_str, end_str, barre_fret = chord_shape.barre
            fret_offset = barre_fret - chord_shape.base_fret + 1
            barre_y = nut_y + (fret_offset - 0.5) * self.fret_spacing
            start_x = self.padding + (5 - end_str) * self.string_spacing
            end_x = self.padding + (5 - start_str) * self.string_spacing
            svg_parts.append(f'<rect x="{start_x - 4}" y="{barre_y - 6}" width="{end_x - start_x + 8}" height="12" rx="6" fill="#333"/>')

        # 손가락 위치
        for string, fret, finger in chord_shape.fingers:
            if fret == 0:
                continue  # 오픈 스트링은 별도 표시

            fret_offset = fret - chord_shape.base_fret + 1
            x = self.padding + (5 - string) * self.string_spacing
            y = nut_y + (fret_offset - 0.5) * self.fret_spacing

            # 바레 위치와 겹치면 스킵
            if chord_shape.barre and fret == chord_shape.barre[2]:
                if chord_shape.barre[0] <= string <= chord_shape.barre[1]:
                    continue

            svg_parts.append(f'<circle cx="{x}" cy="{y}" r="6" fill="#333"/>')
            if finger:
                svg_parts.append(f'<text x="{x}" y="{y + 3.5}" text-anchor="middle" font-family="Arial" font-size="9" fill="white">{finger}</text>')

        # 오픈 스트링 (O)
        if chord_shape.open_strings:
            for string in chord_shape.open_strings:
                x = self.padding + (5 - string) * self.string_spacing
                svg_parts.append(f'<circle cx="{x}" cy="{nut_y - 8}" r="4" fill="none" stroke="#333" stroke-width="1.5"/>')

        # 뮤트 스트링 (X)
        if chord_shape.muted:
            for string in chord_shape.muted:
                x = self.padding + (5 - string) * self.string_spacing
                svg_parts.append(f'<text x="{x}" y="{nut_y - 5}" text-anchor="middle" font-family="Arial" font-size="12" fill="#333">×</text>')

        svg_parts.append('</svg>')
        return '\n'.join(svg_parts)

    def generate_for_chord(self, chord_name: str) -> Optional[str]:
        """코드명에서 SVG 생성"""
        shape = self.get_chord_shape(chord_name)
        if shape:
            return self.generate_svg(shape)
        return None

    def generate_chord_chart(
        self,
        chords: List,
        max_unique: int = 12
    ) -> str:
        """
        코드 리스트에서 유니크 코드 다이어그램 차트 생성

        Args:
            chords: ChordEvent 리스트
            max_unique: 최대 표시 코드 수

        Returns:
            HTML 문자열
        """
        if not chords:
            return ""

        # 유니크 코드 추출 (빈도순)
        chord_counts = {}
        for chord in chords:
            name = chord.display_name
            if name != '-' and name != 'N':
                chord_counts[name] = chord_counts.get(name, 0) + 1

        # 빈도순 정렬
        sorted_chords = sorted(chord_counts.items(), key=lambda x: x[1], reverse=True)[:max_unique]

        # HTML 생성
        html_parts = ['<div class="chord-diagrams">']
        html_parts.append('<h3>🎸 코드 다이어그램</h3>')
        html_parts.append('<div class="diagram-grid">')

        for chord_name, count in sorted_chords:
            svg = self.generate_for_chord(chord_name)
            if svg:
                html_parts.append(f'''
                <div class="chord-card">
                    {svg}
                    <span class="chord-count">×{count}</span>
                </div>''')
            else:
                # 다이어그램 없는 코드
                html_parts.append(f'''
                <div class="chord-card unknown">
                    <div class="chord-name">{chord_name}</div>
                    <div class="chord-unknown">?</div>
                    <span class="chord-count">×{count}</span>
                </div>''')

        html_parts.append('</div></div>')

        return '\n'.join(html_parts)

    def get_css(self) -> str:
        """코드 다이어그램용 CSS"""
        return '''
        .chord-diagrams {
            background: var(--bg-tertiary, #21262d);
            border-radius: 12px;
            padding: 20px;
            margin: 20px 0;
        }
        .chord-diagrams h3 {
            color: var(--text-primary, #e6edf3);
            margin: 0 0 15px 0;
            font-size: 1.1rem;
        }
        .diagram-grid {
            display: flex;
            flex-wrap: wrap;
            gap: 15px;
            justify-content: flex-start;
        }
        .chord-card {
            background: var(--bg-secondary, #161b22);
            border: 1px solid var(--border-color, #30363d);
            border-radius: 8px;
            padding: 10px;
            text-align: center;
            position: relative;
            min-width: 90px;
        }
        .chord-card svg {
            display: block;
            margin: 0 auto;
        }
        .chord-count {
            position: absolute;
            top: 5px;
            right: 5px;
            background: var(--accent-blue, #58a6ff);
            color: white;
            font-size: 10px;
            padding: 2px 5px;
            border-radius: 10px;
        }
        .chord-card.unknown {
            opacity: 0.6;
        }
        .chord-card .chord-name {
            font-weight: bold;
            font-size: 14px;
            color: var(--text-primary, #e6edf3);
            margin-bottom: 10px;
        }
        .chord-card .chord-unknown {
            font-size: 40px;
            color: var(--text-muted, #6e7681);
            height: 70px;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        @media print {
            .chord-diagrams {
                background: #f5f5f5;
                border: 1px solid #ddd;
            }
            .chord-card {
                background: white;
                border: 1px solid #ccc;
            }
        }
        '''


# CLI 테스트
if __name__ == "__main__":
    import sys

    generator = ChordDiagramGenerator()

    # 테스트 코드들
    test_chords = ['C', 'G', 'Am', 'F', 'Dm7', 'E7', 'Bm', 'Cadd9']

    print("=== Chord Diagram Test ===\n")

    for chord in test_chords:
        svg = generator.generate_for_chord(chord)
        if svg:
            print(f"✓ {chord}: Generated ({len(svg)} chars)")
        else:
            print(f"✗ {chord}: Not found in library")

    # HTML 테스트 출력
    print("\n=== Sample HTML Output ===")
    print(generator.get_css()[:500] + "...")
