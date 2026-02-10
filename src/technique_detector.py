"""
Technique Detector - 기타 연주 테크닉 자동 감지

MIDI 노트 패턴 분석으로 다음 테크닉 감지:
- Slide (슬라이드): 연속된 노트, 같은 줄, 점진적 피치 변화
- Hammer-on (해머온): 상승 피치, 짧은 간격, 두번째 노트 벨로시티 낮음
- Pull-off (풀오프): 하강 피치, 짧은 간격, 두번째 노트 벨로시티 낮음
- Bend (벤딩): 피치 변화 (MIDI pitch bend)
- Vibrato (비브라토): 빠른 피치 진동
- Mute (뮤트): 짧은 duration, 낮은 벨로시티

예배곡 특성:
- 아르페지오 패턴 감지
- 스트러밍 vs 핑거피킹 구분
"""

from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import logging
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class Technique:
    """연주 테크닉 정보"""
    type: str           # slide, hammer_on, pull_off, bend, vibrato, mute, strum, arpeggio
    start_time: float
    end_time: float
    start_note: int     # 시작 노트 인덱스
    end_note: int       # 종료 노트 인덱스
    confidence: float   # 감지 신뢰도 (0-1)

    # TAB 표기
    @property
    def notation(self) -> str:
        """TAB 표기 기호"""
        symbols = {
            'slide_up': '/',
            'slide_down': '\\',
            'hammer_on': 'h',
            'pull_off': 'p',
            'bend': 'b',
            'vibrato': '~',
            'mute': 'x',
            'strum': '↓',
            'arpeggio': '↗',
        }
        return symbols.get(self.type, '')

    @property
    def display_name(self) -> str:
        """표시용 이름"""
        names = {
            'slide_up': 'Slide Up',
            'slide_down': 'Slide Down',
            'hammer_on': 'Hammer-on',
            'pull_off': 'Pull-off',
            'bend': 'Bend',
            'vibrato': 'Vibrato',
            'mute': 'Mute',
            'strum': 'Strum',
            'arpeggio': 'Arpeggio',
        }
        return names.get(self.type, self.type)


class TechniqueDetector:
    """
    기타 테크닉 감지기

    MIDI 노트의 시간, 피치, 벨로시티 패턴을 분석하여 테크닉 감지
    """

    def __init__(
        self,
        legato_threshold: float = 0.08,    # 레가토 간주 최대 간격 (초)
        slide_threshold: float = 0.15,      # 슬라이드 최대 시간
        velocity_ratio: float = 0.7,        # H/P 벨로시티 비율
        min_confidence: float = 0.5         # 최소 신뢰도
    ):
        self.legato_threshold = legato_threshold
        self.slide_threshold = slide_threshold
        self.velocity_ratio = velocity_ratio
        self.min_confidence = min_confidence

    def detect(
        self,
        tab_notes: List,
        audio_path: Optional[Path] = None
    ) -> List[Technique]:
        """
        TAB 노트에서 테크닉 감지

        Args:
            tab_notes: TabNote 리스트
            audio_path: 오디오 파일 (선택, 추가 분석용)

        Returns:
            Technique 리스트
        """
        if not tab_notes:
            return []

        techniques = []

        # 시간순 정렬
        notes = sorted(tab_notes, key=lambda n: n.start_time)

        # 연속 노트 쌍 분석
        for i in range(len(notes) - 1):
            curr = notes[i]
            next_note = notes[i + 1]

            # 시간 간격
            gap = next_note.start_time - curr.end_time
            interval = next_note.start_time - curr.start_time

            # 같은 줄인지 확인
            same_string = curr.string == next_note.string

            # 피치 차이
            pitch_diff = next_note.fret - curr.fret

            # 벨로시티 비율
            vel_ratio = next_note.velocity / max(curr.velocity, 1)

            # === 슬라이드 감지 ===
            if same_string and abs(pitch_diff) >= 2 and interval <= self.slide_threshold:
                if pitch_diff > 0:
                    tech_type = 'slide_up'
                else:
                    tech_type = 'slide_down'

                # 신뢰도: 시간 간격이 짧을수록, 프렛 거리가 적당할수록 높음
                conf = min(1.0, 1.0 - interval / self.slide_threshold)
                if 2 <= abs(pitch_diff) <= 5:
                    conf *= 0.9
                elif abs(pitch_diff) > 5:
                    conf *= 0.7

                if conf >= self.min_confidence:
                    techniques.append(Technique(
                        type=tech_type,
                        start_time=curr.start_time,
                        end_time=next_note.start_time,
                        start_note=i,
                        end_note=i + 1,
                        confidence=conf
                    ))

            # === 해머온 감지 ===
            elif same_string and pitch_diff > 0 and gap <= self.legato_threshold:
                if vel_ratio <= self.velocity_ratio:
                    conf = 0.8 * (1 - vel_ratio / self.velocity_ratio)
                    if 1 <= pitch_diff <= 3:
                        conf *= 1.0
                    else:
                        conf *= 0.7

                    if conf >= self.min_confidence:
                        techniques.append(Technique(
                            type='hammer_on',
                            start_time=curr.start_time,
                            end_time=next_note.start_time,
                            start_note=i,
                            end_note=i + 1,
                            confidence=conf
                        ))

            # === 풀오프 감지 ===
            elif same_string and pitch_diff < 0 and gap <= self.legato_threshold:
                if vel_ratio <= self.velocity_ratio:
                    conf = 0.8 * (1 - vel_ratio / self.velocity_ratio)
                    if -3 <= pitch_diff <= -1:
                        conf *= 1.0
                    else:
                        conf *= 0.7

                    if conf >= self.min_confidence:
                        techniques.append(Technique(
                            type='pull_off',
                            start_time=curr.start_time,
                            end_time=next_note.start_time,
                            start_note=i,
                            end_note=i + 1,
                            confidence=conf
                        ))

        # === 스트럼/아르페지오 감지 ===
        # 동시에 여러 노트가 울리는 패턴 분석
        chord_groups = self._group_simultaneous_notes(notes)

        for group in chord_groups:
            if len(group) >= 3:  # 3개 이상 노트
                # 시작 시간 분산 확인
                start_times = [notes[i].start_time for i in group]
                spread = max(start_times) - min(start_times)

                if spread < 0.02:
                    # 거의 동시 → 스트럼
                    techniques.append(Technique(
                        type='strum',
                        start_time=min(start_times),
                        end_time=max([notes[i].end_time for i in group]),
                        start_note=group[0],
                        end_note=group[-1],
                        confidence=0.8
                    ))
                elif 0.02 <= spread <= 0.15:
                    # 약간의 시간차 → 아르페지오
                    techniques.append(Technique(
                        type='arpeggio',
                        start_time=min(start_times),
                        end_time=max([notes[i].end_time for i in group]),
                        start_note=group[0],
                        end_note=group[-1],
                        confidence=0.7
                    ))

        # === 뮤트 감지 ===
        for i, note in enumerate(notes):
            # 짧은 duration + 낮은 velocity
            duration = note.end_time - note.start_time
            if duration < 0.1 and note.velocity < 60:
                techniques.append(Technique(
                    type='mute',
                    start_time=note.start_time,
                    end_time=note.end_time,
                    start_note=i,
                    end_note=i,
                    confidence=0.6
                ))

        # 시간순 정렬
        techniques.sort(key=lambda t: t.start_time)

        logger.info(f"Detected {len(techniques)} techniques")
        return techniques

    def _group_simultaneous_notes(
        self,
        notes: List,
        threshold: float = 0.05
    ) -> List[List[int]]:
        """동시에 울리는 노트 그룹화"""
        if not notes:
            return []

        groups = []
        current_group = [0]
        current_time = notes[0].start_time

        for i in range(1, len(notes)):
            if notes[i].start_time - current_time <= threshold:
                current_group.append(i)
            else:
                if len(current_group) >= 2:
                    groups.append(current_group)
                current_group = [i]
                current_time = notes[i].start_time

        if len(current_group) >= 2:
            groups.append(current_group)

        return groups

    def apply_to_tab(
        self,
        tab_notes: List,
        techniques: List[Technique]
    ) -> List:
        """
        TAB 노트에 테크닉 표기 추가

        각 TabNote에 'technique' 속성 추가
        """
        # 인덱스로 빠른 검색을 위한 맵
        note_techniques = {}
        for tech in techniques:
            for idx in range(tech.start_note, tech.end_note + 1):
                if idx not in note_techniques:
                    note_techniques[idx] = []
                note_techniques[idx].append(tech)

        # 테크닉 정보 추가
        enhanced_notes = []
        for i, note in enumerate(tab_notes):
            # 복사본 생성 (원본 수정 방지)
            enhanced = type(note)(
                string=note.string,
                fret=note.fret,
                start_time=note.start_time,
                end_time=note.end_time,
                velocity=note.velocity
            )

            # 테크닉 추가 (hasattr 대신 직접 속성 설정)
            if i in note_techniques:
                setattr(enhanced, 'techniques', note_techniques[i])
            else:
                setattr(enhanced, 'techniques', [])

            enhanced_notes.append(enhanced)

        return enhanced_notes

    def format_ascii(
        self,
        tab_notes: List,
        techniques: List[Technique]
    ) -> str:
        """테크닉 포함 ASCII TAB 포맷"""
        # 테크닉 기호 맵
        tech_by_note = {}
        for tech in techniques:
            if tech.start_note not in tech_by_note:
                tech_by_note[tech.start_note] = tech.notation

        # 노트별 테크닉 표시
        result = []
        for i, note in enumerate(tab_notes):
            symbol = tech_by_note.get(i, '')
            if symbol:
                result.append(f"{note.fret}{symbol}")
            else:
                result.append(str(note.fret))

        return '-'.join(result)

    def get_summary(self, techniques: List[Technique]) -> Dict:
        """테크닉 요약 통계"""
        if not techniques:
            return {'total': 0}

        counts = {}
        for tech in techniques:
            tech_type = tech.type
            counts[tech_type] = counts.get(tech_type, 0) + 1

        return {
            'total': len(techniques),
            'breakdown': counts,
            'most_common': max(counts.items(), key=lambda x: x[1])[0] if counts else None
        }


# CLI 테스트
if __name__ == "__main__":
    import sys
    from pathlib import Path

    logging.basicConfig(level=logging.INFO)

    # 테스트용 더미 데이터
    from dataclasses import dataclass

    @dataclass
    class DummyNote:
        string: int
        fret: int
        start_time: float
        end_time: float
        velocity: int

    # 테스트 노트 (해머온 패턴)
    test_notes = [
        DummyNote(0, 0, 0.0, 0.5, 100),   # E 오픈
        DummyNote(0, 2, 0.5, 1.0, 60),    # F# (해머온)
        DummyNote(0, 4, 1.0, 1.5, 50),    # G# (해머온)
        DummyNote(1, 5, 2.0, 2.5, 100),   # 다른 줄
        DummyNote(1, 3, 2.5, 3.0, 55),    # 풀오프
    ]

    detector = TechniqueDetector()
    techniques = detector.detect(test_notes)

    print("\nDetected Techniques:")
    print("-" * 50)
    for tech in techniques:
        print(f"  {tech.display_name}: {tech.start_time:.2f}s - {tech.end_time:.2f}s [{tech.confidence:.0%}]")

    print("\nSummary:")
    print(detector.get_summary(techniques))
