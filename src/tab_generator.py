"""
TAB Generator - MIDI → Guitar TAB with Fingering Optimization

핵심 모듈: 
- MIDI 노트를 기타 TAB으로 변환
- 운지법 최적화 (비용 함수 기반)
- Guitar Pro 5 형식 출력
"""

from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass
import logging
import numpy as np

logger = logging.getLogger(__name__)


# === 기타 튜닝 설정 ===
STANDARD_TUNING = [40, 45, 50, 55, 59, 64]  # E2, A2, D3, G3, B3, E4 (MIDI notes)
STRING_NAMES = ['E', 'A', 'D', 'G', 'B', 'e']
MAX_FRET = 19


@dataclass
class Note:
    """MIDI 노트 정보"""
    pitch: int          # MIDI pitch (0-127)
    start_time: float   # 시작 시간 (초)
    end_time: float     # 종료 시간 (초)
    velocity: int       # 벨로시티 (0-127)


@dataclass
class TabNote:
    """TAB 노트 정보"""
    string: int         # 줄 번호 (0=Low E, 5=High E)
    fret: int           # 프렛 번호 (0=오픈)
    start_time: float
    end_time: float
    velocity: int


class FingeringOptimizer:
    """
    운지법 최적화 클래스
    
    비용 함수를 사용하여 가장 연주하기 쉬운 운지법 선택
    """
    
    def __init__(
        self,
        tuning: List[int] = STANDARD_TUNING,
        max_fret: int = MAX_FRET,
        capo: int = 0,
        prefer_open: bool = True,  # 오픈 코드 선호 (예배곡)
        max_stretch: int = 4       # 최대 스트레치 (프렛)
    ):
        self.tuning = [t + capo for t in tuning]  # 카포 적용
        self.max_fret = max_fret - capo
        self.prefer_open = prefer_open
        self.max_stretch = max_stretch
        
    def get_possible_positions(self, midi_pitch: int) -> List[Tuple[int, int]]:
        """
        주어진 MIDI 피치를 연주할 수 있는 모든 (string, fret) 위치 반환
        
        Args:
            midi_pitch: MIDI 피치 (0-127)
            
        Returns:
            [(string_idx, fret), ...] 리스트
        """
        positions = []
        
        for string_idx, open_pitch in enumerate(self.tuning):
            fret = midi_pitch - open_pitch
            if 0 <= fret <= self.max_fret:
                positions.append((string_idx, fret))
                
        return positions
        
    def fingering_cost(
        self, 
        prev_pos: Optional[Tuple[int, int]], 
        curr_pos: Tuple[int, int],
        is_chord: bool = False
    ) -> float:
        """
        운지법 전환 비용 계산
        
        Args:
            prev_pos: 이전 위치 (string, fret) 또는 None
            curr_pos: 현재 위치 (string, fret)
            is_chord: 코드의 일부인지 여부
            
        Returns:
            비용 값 (낮을수록 좋음)
        """
        string, fret = curr_pos
        cost = 0.0
        
        # 1. 기본 프렛 위치 비용 (높은 프렛일수록 약간의 페널티)
        cost += fret * 0.05
        
        # 2. 오픈 코드 보너스 (예배곡에서 선호)
        if self.prefer_open and fret == 0:
            cost -= 0.5
            
        # 3. 1-4 프렛 범위 보너스 (기본 포지션)
        if 1 <= fret <= 4:
            cost -= 0.2
            
        # 4. 이전 위치와의 관계
        if prev_pos is not None:
            prev_string, prev_fret = prev_pos
            
            # 프렛 이동 거리
            fret_distance = abs(fret - prev_fret)
            cost += fret_distance * 0.3
            
            # 줄 이동 거리
            string_distance = abs(string - prev_string)
            cost += string_distance * 0.2
            
            # 스트레치 페널티
            if fret > 4 and fret_distance > self.max_stretch:
                cost += (fret_distance - self.max_stretch) * 1.0
                
            # 같은 줄에서 큰 점프 페널티
            if string == prev_string and fret_distance > 5:
                cost += 0.5

            # 급격한 포지션 점프 페널티 (7프렛 이상)
            if fret_distance > 7:
                cost += (fret_distance - 7) * 2.0  # 강화된 페널티

        # 5. 고음줄 페널티 (Low E, A 선호 - 베이스라인)
        # 예배곡에서는 중간 줄 (D, G) 선호할 수 있음
        if string >= 4:  # B, high E
            cost += 0.1
            
        return cost
        
    def _preprocess_notes(
        self,
        notes: List[Note],
        min_interval: float = 0.03,  # 30ms 최소 간격
        merge_threshold: float = 0.02  # 20ms 이내 노트 병합
    ) -> List[Note]:
        """
        노트 전처리: 노이즈 제거, 빠른 연속 노트 병합

        Args:
            notes: 원본 노트 리스트
            min_interval: 최소 노트 간격 (초)
            merge_threshold: 병합 임계값 (초)

        Returns:
            전처리된 노트 리스트
        """
        if not notes:
            return []

        # 시간순 정렬
        notes = sorted(notes, key=lambda n: n.start_time)

        # 1단계: 너무 가까운 노트 병합
        merged = []
        i = 0
        while i < len(notes):
            current = notes[i]

            # 병합 그룹 찾기
            group = [current]
            j = i + 1
            while j < len(notes) and (notes[j].start_time - current.start_time) < merge_threshold:
                group.append(notes[j])
                j += 1

            if len(group) > 1:
                # 가장 강한 벨로시티 노트 선택, 또는 피치가 다르면 가장 낮은 피치
                unique_pitches = set(n.pitch for n in group)
                if len(unique_pitches) > 1:
                    # 다른 피치면 가장 낮은 것 선택 (베이스)
                    best = min(group, key=lambda n: n.pitch)
                else:
                    # 같은 피치면 가장 강한 벨로시티
                    best = max(group, key=lambda n: n.velocity)
                merged.append(best)
            else:
                merged.append(current)

            i = j

        # 2단계: 최소 간격 필터링
        filtered = [merged[0]] if merged else []
        for note in merged[1:]:
            if note.start_time - filtered[-1].start_time >= min_interval:
                filtered.append(note)

        original_count = len(notes)
        filtered_count = len(filtered)
        if original_count != filtered_count:
            logger.info(f"Preprocessed notes: {original_count} → {filtered_count} ({original_count - filtered_count} merged/filtered)")

        return filtered

    def optimize_sequence(self, notes: List[Note]) -> List[TabNote]:
        """
        노트 시퀀스에 대한 최적 운지법 탐색

        동적 프로그래밍 기반 최적화

        Args:
            notes: MIDI 노트 리스트 (시간순 정렬)

        Returns:
            최적화된 TabNote 리스트
        """
        if not notes:
            return []

        # 전처리: 노이즈 제거 및 빠른 노트 병합
        notes = self._preprocess_notes(notes)

        # 시간순 정렬
        notes = sorted(notes, key=lambda n: n.start_time)

        # 연주 가능한 노트만 필터링
        playable_notes = []
        skipped_count = 0
        for note in notes:
            positions = self.get_possible_positions(note.pitch)
            if positions:
                playable_notes.append(note)
            else:
                skipped_count += 1

        if skipped_count > 0:
            logger.info(f"Skipped {skipped_count} unplayable notes out of {len(notes)}")

        if not playable_notes:
            logger.warning("No playable notes found")
            return []

        notes = playable_notes

        # 각 노트에 대한 가능한 포지션들
        all_positions = [self.get_possible_positions(note.pitch) for note in notes]

        # 동적 프로그래밍
        n = len(notes)
        
        # dp[i][j] = i번째 노트를 j번째 포지션으로 연주할 때의 최소 비용
        # path[i][j] = 최적 경로 추적
        dp = [{} for _ in range(n)]
        path = [{} for _ in range(n)]
        
        # 첫 노트 초기화
        if all_positions[0]:
            for pos in all_positions[0]:
                dp[0][pos] = self.fingering_cost(None, pos)
                path[0][pos] = None
                
        # DP 진행
        for i in range(1, n):
            for curr_pos in all_positions[i]:
                min_cost = float('inf')
                best_prev = None

                # 이전 노트의 모든 포지션에서 현재로의 비용 계산
                for prev_pos in all_positions[i-1]:
                    if prev_pos in dp[i-1]:
                        cost = dp[i-1][prev_pos] + self.fingering_cost(prev_pos, curr_pos)
                        if cost < min_cost:
                            min_cost = cost
                            best_prev = prev_pos

                if min_cost < float('inf'):
                    dp[i][curr_pos] = min_cost
                    path[i][curr_pos] = best_prev
                
        # 최적 경로 역추적
        result = []
        
        # 마지막 노트에서 최소 비용 포지션 찾기
        if not dp[-1]:
            logger.warning("No valid fingering found")
            return []
            
        min_final_cost = float('inf')
        final_pos = None
        
        for pos, cost in dp[-1].items():
            if cost < min_final_cost:
                min_final_cost = cost
                final_pos = pos
                
        # 역추적
        positions = [None] * n
        curr_pos = final_pos
        
        for i in range(n - 1, -1, -1):
            if curr_pos is not None:
                positions[i] = curr_pos
                curr_pos = path[i].get(curr_pos)
                
        # TabNote 생성
        for i, (note, pos) in enumerate(zip(notes, positions)):
            if pos is not None:
                result.append(TabNote(
                    string=pos[0],
                    fret=pos[1],
                    start_time=note.start_time,
                    end_time=note.end_time,
                    velocity=note.velocity
                ))

        # 후처리: 동시 노트 충돌 해결
        result = self._resolve_conflicts(result)

        return result

    def _resolve_conflicts(self, tab_notes: List[TabNote]) -> List[TabNote]:
        """
        동일 시간, 동일 줄에서의 노트 충돌 해결

        Args:
            tab_notes: TabNote 리스트

        Returns:
            충돌 해결된 TabNote 리스트
        """
        if not tab_notes:
            return []

        # 시간+줄 기준으로 그룹화
        time_string_map = {}
        for note in tab_notes:
            key = (round(note.start_time, 3), note.string)
            if key not in time_string_map:
                time_string_map[key] = []
            time_string_map[key].append(note)

        # 충돌 해결: 각 그룹에서 하나만 선택
        resolved = []
        conflict_count = 0

        for key, notes in time_string_map.items():
            if len(notes) > 1:
                # 가장 강한 벨로시티 선택
                best = max(notes, key=lambda n: n.velocity)
                resolved.append(best)
                conflict_count += len(notes) - 1
            else:
                resolved.append(notes[0])

        if conflict_count > 0:
            logger.info(f"Resolved {conflict_count} note conflicts")

        # 시간순 정렬
        resolved.sort(key=lambda n: n.start_time)

        return resolved


class TabGenerator:
    """
    TAB 악보 생성기

    MIDI → TAB 변환 및 다양한 형식으로 출력
    """

    # 키 이름 매핑
    KEY_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
    KEY_NAMES_FLAT = ['C', 'Db', 'D', 'Eb', 'E', 'F', 'Gb', 'G', 'Ab', 'A', 'Bb', 'B']

    # 예배곡에서 선호하는 키 (오픈 코드 연주 용이)
    WORSHIP_FRIENDLY_KEYS = ['C', 'G', 'D', 'A', 'E', 'Am', 'Em', 'Dm']

    def __init__(
        self,
        tuning: List[int] = STANDARD_TUNING,
        capo: int = 0,
        tempo: int = 120,
        transpose: int = 0  # 반음 단위 트랜스포즈
    ):
        self.tuning = tuning
        self.capo = capo
        self.tempo = tempo
        self.transpose = transpose
        self.optimizer = FingeringOptimizer(tuning=tuning, capo=capo)

    def transpose_notes(self, notes: List[Note], semitones: int) -> List[Note]:
        """
        노트를 반음 단위로 트랜스포즈

        Args:
            notes: 원본 Note 리스트
            semitones: 트랜스포즈할 반음 수 (+/-)

        Returns:
            트랜스포즈된 Note 리스트
        """
        if semitones == 0:
            return notes

        transposed = []
        for note in notes:
            transposed.append(Note(
                pitch=note.pitch + semitones,
                start_time=note.start_time,
                end_time=note.end_time,
                velocity=note.velocity
            ))

        logger.info(f"Transposed {len(notes)} notes by {semitones:+d} semitones")
        return transposed

    def transpose_chords(self, chords: List, semitones: int) -> List:
        """
        코드를 반음 단위로 트랜스포즈

        Args:
            chords: ChordEvent 리스트
            semitones: 트랜스포즈할 반음 수 (+/-)

        Returns:
            트랜스포즈된 ChordEvent 리스트
        """
        if semitones == 0 or not chords:
            return chords

        # 루트 노트 인덱스 매핑
        root_to_idx = {name: i for i, name in enumerate(self.KEY_NAMES)}
        root_to_idx.update({name: i for i, name in enumerate(self.KEY_NAMES_FLAT)})

        transposed = []
        for chord in chords:
            if chord.chord_name == 'N':
                transposed.append(chord)
                continue

            # 루트 추출
            root = chord.root
            quality = chord.quality

            if root in root_to_idx:
                new_idx = (root_to_idx[root] + semitones) % 12
                new_root = self.KEY_NAMES[new_idx]

                if quality:
                    new_chord_name = f"{new_root}:{quality}"
                else:
                    new_chord_name = new_root

                # 새 ChordEvent 생성 (dataclass 복사)
                from src.chord_detector import ChordEvent
                transposed.append(ChordEvent(
                    start_time=chord.start_time,
                    end_time=chord.end_time,
                    chord_name=new_chord_name
                ))
            else:
                transposed.append(chord)

        logger.info(f"Transposed {len(chords)} chords by {semitones:+d} semitones")
        return transposed

    def suggest_capo(self, chords: List, target_key: str = None) -> Dict:
        """
        코드 진행에 기반한 카포 위치 추천

        Args:
            chords: ChordEvent 리스트
            target_key: 원하는 타겟 키 (없으면 자동 추천)

        Returns:
            {'capo': 프렛, 'original_key': 원본키, 'new_key': 연주키, 'easy_chords': [...]}
        """
        if not chords:
            return {'capo': 0, 'original_key': 'Unknown', 'new_key': 'Unknown', 'easy_chords': []}

        # 코드 빈도 분석
        chord_counts = {}
        for chord in chords:
            name = chord.display_name
            if name != '-':
                chord_counts[name] = chord_counts.get(name, 0) + 1

        if not chord_counts:
            return {'capo': 0, 'original_key': 'Unknown', 'new_key': 'Unknown', 'easy_chords': []}

        # 가장 많이 사용된 코드가 보통 키를 나타냄
        most_common = max(chord_counts.items(), key=lambda x: x[1])[0]

        # 루트 추출
        original_key = most_common.replace('m', '').replace('7', '').replace('M', '')[:2]
        if len(original_key) > 1 and original_key[1] not in '#b':
            original_key = original_key[0]

        # 각 카포 위치에서 쉬운 코드 비율 계산
        best_capo = 0
        best_score = 0
        best_key = original_key

        easy_roots = {'C', 'G', 'D', 'A', 'E', 'Am', 'Em', 'Dm', 'F'}

        root_to_idx = {name: i for i, name in enumerate(self.KEY_NAMES)}
        root_to_idx.update({name: i for i, name in enumerate(self.KEY_NAMES_FLAT)})

        for capo in range(12):
            transposed_counts = {}
            for chord_name, count in chord_counts.items():
                # 간단한 루트 추출
                root = chord_name.replace('m', '').replace('7', '').replace('M', '').replace('dim', '').replace('aug', '')[:2]
                if len(root) > 1 and root[1] not in '#b':
                    root = root[0]

                suffix = chord_name[len(root):]

                if root in root_to_idx:
                    new_idx = (root_to_idx[root] - capo) % 12
                    new_root = self.KEY_NAMES[new_idx]
                    new_chord = new_root + suffix
                    transposed_counts[new_chord] = count

            # 쉬운 코드 비율 계산
            total = sum(transposed_counts.values())
            easy_count = sum(c for name, c in transposed_counts.items()
                           if any(name.startswith(easy) for easy in easy_roots))

            score = easy_count / total if total > 0 else 0

            if score > best_score:
                best_score = score
                best_capo = capo
                # 키 계산
                if original_key in root_to_idx:
                    new_idx = (root_to_idx[original_key] - capo) % 12
                    best_key = self.KEY_NAMES[new_idx]

        # 추천 결과 생성
        result = {
            'capo': best_capo,
            'original_key': original_key,
            'new_key': best_key,
            'easy_chord_ratio': f"{best_score:.0%}",
            'recommendation': f"카포 {best_capo}프렛에서 {best_key} 키로 연주"
        }

        logger.info(f"Capo suggestion: {result}")
        return result
        
    def load_midi(self, midi_path: Path, apply_transpose: bool = True) -> List[Note]:
        """
        MIDI 파일에서 노트 로드

        Args:
            midi_path: MIDI 파일 경로
            apply_transpose: 트랜스포즈 적용 여부

        Returns:
            Note 리스트
        """
        import pretty_midi

        midi = pretty_midi.PrettyMIDI(str(midi_path))
        notes = []

        for instrument in midi.instruments:
            if instrument.is_drum:
                continue

            for note in instrument.notes:
                # 트랜스포즈 적용
                pitch = note.pitch + self.transpose if apply_transpose else note.pitch
                notes.append(Note(
                    pitch=pitch,
                    start_time=note.start,
                    end_time=note.end,
                    velocity=note.velocity
                ))
                
        # 시간순 정렬
        notes.sort(key=lambda n: n.start_time)
        
        # 템포 추출
        tempo_changes = midi.get_tempo_changes()
        if len(tempo_changes[1]) > 0:
            self.tempo = int(tempo_changes[1][0])
            
        logger.info(f"Loaded {len(notes)} notes from MIDI, tempo={self.tempo}")
        return notes
        
    def generate(self, midi_path: Path) -> List[TabNote]:
        """
        MIDI 파일에서 TAB 생성
        
        Args:
            midi_path: MIDI 파일 경로
            
        Returns:
            TabNote 리스트
        """
        notes = self.load_midi(midi_path)
        tab_notes = self.optimizer.optimize_sequence(notes)
        
        logger.info(f"Generated {len(tab_notes)} tab notes")
        return tab_notes
        
    def to_ascii(
        self,
        tab_notes: List[TabNote],
        beats_per_line: int = 8,
        beats_per_measure: int = 4,
        subdivisions: int = 4,  # 16분음표 (4분음표당 4개)
        chords: Optional[List] = None,
        lyrics: Optional[List[Dict]] = None
    ) -> str:
        """
        ASCII TAB 형식으로 출력 (16분음표 단위 리듬 지원)

        Args:
            tab_notes: TabNote 리스트
            beats_per_line: 한 줄당 박자 수
            beats_per_measure: 마디당 박자 수 (기본 4/4 박자)
            subdivisions: 박자당 세분화 수 (4=16분음표, 2=8분음표)
            chords: ChordEvent 리스트 (옵션)
            lyrics: 가사 리스트 [{'time': 초, 'text': '가사'}, ...] (옵션)

        Returns:
            ASCII TAB 문자열
        """
        if not tab_notes:
            return "No notes to display"

        # 시간 단위 계산
        beat_duration = 60.0 / self.tempo
        sub_duration = beat_duration / subdivisions  # 16분음표 길이

        # 최대 박자 계산
        max_beat = max(int(n.start_time / beat_duration) for n in tab_notes) + 1

        # 가사를 마디별로 그룹화
        lyrics_by_measure = {}
        if lyrics:
            for lyric in lyrics:
                if 'time' in lyric:
                    measure_num = int(lyric['time'] / beat_duration) // beats_per_measure
                elif 'measure' in lyric:
                    measure_num = lyric['measure']
                else:
                    continue
                if measure_num not in lyrics_by_measure:
                    lyrics_by_measure[measure_num] = []
                lyrics_by_measure[measure_num].append(lyric.get('text', ''))

        # TAB 그리드 초기화
        num_lines = (max_beat + beats_per_line - 1) // beats_per_line

        result = []

        for line_idx in range(num_lines):
            start_beat = line_idx * beats_per_line
            end_beat = min(start_beat + beats_per_line, max_beat)

            # 코드 라인 생성
            chord_line = []
            # 각 줄별 TAB 라인
            lines = {i: [] for i in range(6)}

            for beat in range(start_beat, end_beat):
                beat_start = beat * beat_duration

                # 마디 구분선 추가
                is_measure_start = (beat % beats_per_measure == 0)

                # 코드 표시 (마디 시작 시)
                if chords:
                    chord_at_beat = None
                    for c in chords:
                        if c.start_time <= beat_start < c.end_time:
                            chord_at_beat = c
                            break

                    if is_measure_start and chord_at_beat:
                        chord_name = chord_at_beat.display_name
                        # 코드명을 subdivisions 칸에 맞춤
                        chord_line.append(f"{chord_name:<{subdivisions}s}")
                    elif is_measure_start:
                        chord_line.append(" " * subdivisions)
                    else:
                        chord_line.append(" " * subdivisions)

                # 16분음표 단위로 노트 배치
                for sub in range(subdivisions):
                    sub_start = beat_start + sub * sub_duration
                    sub_end = sub_start + sub_duration

                    # 마디 구분선 (첫 subdivision에만)
                    is_first_sub = (sub == 0)

                    for string_idx in range(6):
                        # 이 시간 구간에 해당하는 노트 찾기
                        sub_notes = [n for n in tab_notes
                                    if n.string == string_idx and
                                    sub_start <= n.start_time < sub_end]

                        if is_first_sub and is_measure_start:
                            bar = "|"
                        else:
                            bar = ""

                        if sub_notes:
                            fret = sub_notes[0].fret
                            if fret >= 10:
                                # 2자리 프렛은 다음 칸 침범
                                lines[string_idx].append(f"{bar}{fret}")
                            else:
                                lines[string_idx].append(f"{bar}{fret}")
                        else:
                            lines[string_idx].append(f"{bar}-")

            # 마디 번호 계산
            start_measure = (start_beat // beats_per_measure) + 1
            end_measure = ((end_beat - 1) // beats_per_measure) + 1

            # 리듬 가이드 생성 (박자 위치 표시)
            rhythm_guide = []
            for beat in range(start_beat, end_beat):
                is_measure_start = (beat % beats_per_measure == 0)
                beat_in_measure = (beat % beats_per_measure) + 1
                if is_measure_start:
                    rhythm_guide.append(f"|{beat_in_measure}  ")
                else:
                    rhythm_guide.append(f" {beat_in_measure}  ")

            # 마디 번호 라인
            result.append(f"    [Measure {start_measure}-{end_measure}]")

            # 코드 라인 출력
            if chords and chord_line:
                result.append("    " + ''.join(chord_line))

            # 리듬 가이드 출력
            result.append("   " + ''.join(rhythm_guide))

            # 줄 출력 (높은 음부터)
            for string_idx in range(5, -1, -1):
                string_name = STRING_NAMES[string_idx]
                tab_line = ''.join(lines[string_idx])
                result.append(f"{string_name}|{tab_line}|")

            # 가사 라인 출력
            if lyrics_by_measure:
                lyric_texts = []
                for m in range(start_measure - 1, end_measure):
                    if m in lyrics_by_measure:
                        lyric_texts.append(' '.join(lyrics_by_measure[m]))
                if lyric_texts:
                    lyric_line = ' | '.join(lyric_texts)
                    result.append(f"    ♪ {lyric_line}")

            result.append("")  # 빈 줄

        return '\n'.join(result)
        
    def to_guitar_pro(self, tab_notes: List[TabNote], output_path: Path):
        """
        Guitar Pro 5 형식 (.gp5)으로 저장

        Args:
            tab_notes: TabNote 리스트
            output_path: 출력 파일 경로
        """
        try:
            import guitarpro
        except ImportError:
            logger.error("pyguitarpro not installed. Run: pip install pyguitarpro")
            raise

        # Guitar Pro 파일 생성
        song = guitarpro.models.Song()
        song.title = output_path.stem
        song.tempo = self.tempo

        # 트랙 추가 (새 API: song 필수)
        track = guitarpro.models.Track(song)
        track.name = "Guitar"
        track.channel.instrument = 25  # Acoustic Guitar (steel)
        track.isPercussionTrack = False

        # 튜닝 설정
        track.strings = [guitarpro.models.GuitarString(i+1, p)
                        for i, p in enumerate(self.tuning)]

        # 마디 추가
        beat_duration = 60.0 / self.tempo

        # 노트를 박자별로 그룹화
        notes_by_beat = {}
        for tab_note in tab_notes:
            note_beat = int(tab_note.start_time / beat_duration)
            if note_beat not in notes_by_beat:
                notes_by_beat[note_beat] = []
            notes_by_beat[note_beat].append(tab_note)

        if not notes_by_beat:
            logger.warning("No notes to write to Guitar Pro file")
            return

        max_beat = max(notes_by_beat.keys())
        num_measures = (max_beat // 4) + 1

        # 마디 생성
        for measure_idx in range(num_measures):
            # MeasureHeader 추가 (song에 한 번만)
            if measure_idx >= len(song.measureHeaders):
                header = guitarpro.models.MeasureHeader()
                header.number = measure_idx + 1
                header.start = measure_idx * 960 * 4  # 틱 기반
                song.measureHeaders.append(header)

            measure = guitarpro.models.Measure(track, song.measureHeaders[measure_idx])
            voice = measure.voices[0]  # 기본 보이스 사용

            # 이 마디의 박자들
            for beat_offset in range(4):
                beat_num = measure_idx * 4 + beat_offset

                beat = guitarpro.models.Beat(voice)
                beat.start = beat_offset * 960  # 4분음표 = 960 틱

                if beat_num in notes_by_beat:
                    for tab_note in notes_by_beat[beat_num]:
                        note = guitarpro.models.Note(beat)
                        note.string = tab_note.string + 1  # 1-based
                        note.fret = tab_note.fret
                        note.velocity = tab_note.velocity
                        beat.notes.append(note)

                voice.beats.append(beat)

            track.measures.append(measure)

        song.tracks.append(track)

        # 저장
        guitarpro.write(song, str(output_path))
        logger.info(f"Guitar Pro file saved: {output_path}")
        
    def to_musicxml(self, tab_notes: List[TabNote], output_path: Path):
        """
        MusicXML 형식으로 저장 (music21 사용)
        
        Args:
            tab_notes: TabNote 리스트
            output_path: 출력 파일 경로
        """
        from music21 import stream, note as m21note, instrument, tempo, tablature
        
        # 스코어 생성
        score = stream.Score()
        part = stream.Part()
        part.insert(0, instrument.AcousticGuitar())
        part.insert(0, tempo.MetronomeMark(number=self.tempo))
        
        for tab_note in tab_notes:
            # MIDI 피치 계산
            midi_pitch = self.tuning[tab_note.string] + tab_note.fret
            
            # 노트 생성
            n = m21note.Note(midi_pitch)
            n.duration.quarterLength = (tab_note.end_time - tab_note.start_time) * (self.tempo / 60)
            
            # TAB 정보 추가
            # n.editorial.misc['string'] = tab_note.string + 1
            # n.editorial.misc['fret'] = tab_note.fret
            
            part.append(n)
            
        score.append(part)
        score.write('musicxml', fp=str(output_path))
        logger.info(f"MusicXML file saved: {output_path}")

    def to_html(
        self,
        tab_notes: List[TabNote],
        output_path: Path,
        title: str = "Guitar TAB",
        chords: Optional[List] = None,
        lyrics: Optional[List[Dict]] = None,
        sections: Optional[List] = None,
        audio_paths: Optional[Dict[str, Path]] = None,
        pod_go_preset: Optional[Any] = None
    ):
        """
        세련된 HTML 형식으로 저장

        Args:
            tab_notes: TabNote 리스트
            output_path: 출력 파일 경로
            title: 문서 제목
            chords: ChordEvent 리스트 (옵션)
            lyrics: 가사 리스트 [{'time': 초, 'text': '가사'}, ...] (옵션)
            sections: Section 리스트 (옵션, 섹션 마커 표시)
            audio_paths: 오디오 파일 경로 딕셔너리 {'original': Path, 'guitar': Path}
            pod_go_preset: PodGoPreset 객체 (옵션, 톤 추천)
        """
        # 구조화된 TAB 데이터 생성
        tab_data = self._generate_structured_tab_data(tab_notes, chords, lyrics, sections=sections)

        html_content = f'''<!DOCTYPE html>
<html lang="ko">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Noto+Sans+KR:wght@400;500;700&display=swap" rel="stylesheet">
    <style>
        :root {{
            --bg-primary: #0d1117;
            --bg-secondary: #161b22;
            --bg-tertiary: #21262d;
            --text-primary: #e6edf3;
            --text-secondary: #8b949e;
            --text-muted: #6e7681;
            --accent-blue: #58a6ff;
            --accent-green: #3fb950;
            --accent-orange: #d29922;
            --accent-purple: #bc8cff;
            --accent-red: #f85149;
            --border-color: #30363d;
            --string-color: #58a6ff;
            --fret-color: #3fb950;
            --chord-color: #d29922;
            --lyrics-color: #bc8cff;
        }}

        * {{
            box-sizing: border-box;
        }}

        body {{
            font-family: 'Noto Sans KR', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            background: linear-gradient(135deg, var(--bg-primary) 0%, #1a1f2e 100%);
            color: var(--text-primary);
            min-height: 100vh;
            margin: 0;
            padding: 0;
        }}

        .container {{
            max-width: 1400px;
            margin: 0 auto;
            padding: 40px 20px;
        }}

        /* 헤더 */
        .header {{
            text-align: center;
            margin-bottom: 40px;
            padding-bottom: 30px;
            border-bottom: 1px solid var(--border-color);
        }}

        .header h1 {{
            font-size: 2.5rem;
            font-weight: 700;
            margin: 0 0 15px 0;
            background: linear-gradient(135deg, var(--accent-blue), var(--accent-purple));
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        }}

        .header .subtitle {{
            color: var(--text-secondary);
            font-size: 1rem;
            margin: 0;
        }}

        /* 메타 정보 */
        .meta-info {{
            display: flex;
            justify-content: center;
            gap: 30px;
            flex-wrap: wrap;
            margin-bottom: 30px;
        }}

        .meta-item {{
            background: var(--bg-secondary);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 15px 25px;
            text-align: center;
        }}

        .meta-item .label {{
            font-size: 0.75rem;
            color: var(--text-muted);
            text-transform: uppercase;
            letter-spacing: 1px;
            margin-bottom: 5px;
        }}

        .meta-item .value {{
            font-size: 1.25rem;
            font-weight: 600;
            color: var(--accent-blue);
        }}

        /* TAB 컨테이너 */
        .tab-container {{
            background: var(--bg-secondary);
            border: 1px solid var(--border-color);
            border-radius: 16px;
            padding: 30px;
            overflow-x: auto;
        }}

        /* 마디 그룹 */
        .measure-group {{
            margin-bottom: 35px;
            padding-bottom: 25px;
            border-bottom: 1px solid var(--border-color);
        }}

        .measure-group:last-child {{
            border-bottom: none;
            margin-bottom: 0;
            padding-bottom: 0;
        }}

        /* 마디 헤더 */
        .measure-header {{
            display: flex;
            align-items: center;
            gap: 15px;
            margin-bottom: 15px;
        }}

        .measure-number {{
            background: var(--bg-tertiary);
            color: var(--text-muted);
            font-size: 0.8rem;
            font-weight: 500;
            padding: 4px 12px;
            border-radius: 20px;
            font-family: 'JetBrains Mono', monospace;
        }}

        /* 코드 라인 */
        .chord-line {{
            font-family: 'Noto Sans KR', sans-serif;
            font-size: 1.1rem;
            font-weight: 700;
            color: var(--chord-color);
            margin-bottom: 10px;
            letter-spacing: 0.5px;
            display: flex;
            gap: 2px;
        }}

        .chord-item {{
            min-width: 60px;
            text-align: center;
        }}

        .chord-item.highlight {{
            background: rgba(210, 153, 34, 0.15);
            border-radius: 4px;
            padding: 2px 8px;
        }}

        /* TAB 라인 */
        .tab-lines {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 15px;
            line-height: 1.6;
            background: var(--bg-tertiary);
            border-radius: 8px;
            padding: 15px 20px;
            overflow-x: auto;
        }}

        .tab-line {{
            display: flex;
            align-items: center;
            white-space: nowrap;
        }}

        .string-name {{
            color: var(--string-color);
            font-weight: 600;
            width: 25px;
            flex-shrink: 0;
        }}

        .tab-content {{
            color: var(--text-primary);
            letter-spacing: 1px;
        }}

        .tab-content .fret {{
            color: var(--fret-color);
            font-weight: 500;
        }}

        .tab-content .bar {{
            color: var(--text-muted);
        }}

        .tab-content .dash {{
            color: var(--text-muted);
            opacity: 0.4;
        }}

        /* 리듬 가이드 라인 */
        .rhythm-line {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            color: var(--text-muted);
            margin-bottom: 5px;
            padding-left: 25px;
            letter-spacing: 0;
        }}

        .rhythm-beat {{
            display: inline-block;
            width: 12px;
            text-align: center;
            color: var(--accent-blue);
            font-weight: 600;
        }}

        .rhythm-beat.beat-start {{
            color: var(--accent-orange);
        }}

        .rhythm-sub {{
            display: inline-block;
            width: 12px;
            text-align: center;
            opacity: 0.4;
        }}

        .rhythm-sub.eighth {{
            opacity: 0.6;
            color: var(--text-secondary);
        }}

        /* 가사 라인 */
        .lyrics-line {{
            font-family: 'Noto Sans KR', sans-serif;
            font-size: 1rem;
            color: var(--lyrics-color);
            margin-top: 12px;
            padding: 10px 15px;
            background: rgba(188, 140, 255, 0.1);
            border-left: 3px solid var(--lyrics-color);
            border-radius: 0 8px 8px 0;
        }}

        .lyrics-line::before {{
            content: '♪ ';
            opacity: 0.7;
        }}

        /* 범례 */
        .legend {{
            margin-top: 30px;
            padding: 20px;
            background: var(--bg-tertiary);
            border-radius: 12px;
            display: flex;
            justify-content: center;
            gap: 40px;
            flex-wrap: wrap;
        }}

        .legend-item {{
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 0.9rem;
        }}

        .legend-color {{
            width: 12px;
            height: 12px;
            border-radius: 3px;
        }}

        .legend-color.string {{ background: var(--string-color); }}
        .legend-color.fret {{ background: var(--fret-color); }}
        .legend-color.chord {{ background: var(--chord-color); }}
        .legend-color.lyrics {{ background: var(--lyrics-color); }}

        /* 푸터 */
        .footer {{
            text-align: center;
            margin-top: 40px;
            padding-top: 20px;
            border-top: 1px solid var(--border-color);
            color: var(--text-muted);
            font-size: 0.85rem;
        }}

        /* 인쇄 스타일 */
        @media print {{
            :root {{
                --bg-primary: #fff;
                --bg-secondary: #fff;
                --bg-tertiary: #f5f5f5;
                --text-primary: #000;
                --text-secondary: #333;
                --text-muted: #666;
                --border-color: #ddd;
                --string-color: #0066cc;
                --fret-color: #006600;
                --chord-color: #cc6600;
                --lyrics-color: #6600cc;
            }}

            body {{
                background: #fff;
            }}

            .container {{
                padding: 0;
            }}

            .tab-container {{
                border: 1px solid #ccc;
            }}

            .header h1 {{
                background: none;
                -webkit-text-fill-color: var(--accent-blue);
                color: var(--accent-blue);
            }}
        }}

        /* 반응형 */
        @media (max-width: 768px) {{
            .container {{
                padding: 20px 15px;
            }}

            .header h1 {{
                font-size: 1.8rem;
            }}

            .meta-info {{
                gap: 15px;
            }}

            .meta-item {{
                padding: 10px 15px;
            }}

            .tab-lines {{
                font-size: 13px;
                padding: 10px 15px;
            }}

            .chord-line {{
                font-size: 1rem;
            }}

            .legend {{
                gap: 20px;
            }}
        }}

        /* 코드 다이어그램 스타일 */
        .chord-diagrams {{
            background: var(--bg-tertiary);
            border-radius: 12px;
            padding: 20px;
            margin: 20px 0;
        }}
        .chord-diagrams h3 {{
            color: var(--text-primary);
            margin: 0 0 15px 0;
            font-size: 1.1rem;
        }}
        .diagram-grid {{
            display: flex;
            flex-wrap: wrap;
            gap: 15px;
            justify-content: flex-start;
        }}
        .chord-card {{
            background: var(--bg-secondary);
            border: 1px solid var(--border-color);
            border-radius: 8px;
            padding: 10px;
            text-align: center;
            position: relative;
            min-width: 90px;
        }}
        .chord-card svg {{
            display: block;
            margin: 0 auto;
        }}
        .chord-card svg text {{
            fill: var(--text-primary);
        }}
        .chord-card svg line {{
            stroke: var(--text-muted);
        }}
        .chord-card svg circle[fill="#333"] {{
            fill: var(--accent-blue);
        }}
        .chord-count {{
            position: absolute;
            top: 5px;
            right: 5px;
            background: var(--accent-blue);
            color: white;
            font-size: 10px;
            padding: 2px 5px;
            border-radius: 10px;
        }}
        .chord-card.unknown {{
            opacity: 0.6;
        }}
        .chord-card .chord-name {{
            font-weight: bold;
            font-size: 14px;
            color: var(--text-primary);
            margin-bottom: 10px;
        }}
        .chord-card .chord-unknown {{
            font-size: 40px;
            color: var(--text-muted);
            height: 70px;
            display: flex;
            align-items: center;
            justify-content: center;
        }}
        @media print {{
            .chord-diagrams {{
                background: #f5f5f5;
                border: 1px solid #ddd;
            }}
            .chord-card {{
                background: white;
                border: 1px solid #ccc;
            }}
            .chord-card svg text {{
                fill: #333;
            }}
        }}
        @media (max-width: 768px) {{
            .chord-diagrams {{
                padding: 15px;
            }}
            .diagram-grid {{
                gap: 10px;
                justify-content: center;
            }}
            .chord-card {{
                min-width: 80px;
                padding: 8px;
            }}
        }}

        /* 섹션 마커 스타일 */
        .section-marker {{
            display: flex;
            align-items: center;
            gap: 10px;
            padding: 8px 15px;
            margin-bottom: 10px;
            border-radius: 8px;
            font-weight: 600;
            font-size: 0.95rem;
        }}
        .section-icon {{
            font-size: 1.2rem;
        }}
        .section-label {{
            text-transform: uppercase;
            letter-spacing: 1px;
        }}
        .section-intro {{
            background: linear-gradient(135deg, rgba(76, 175, 80, 0.2), rgba(76, 175, 80, 0.1));
            border-left: 4px solid #4CAF50;
            color: #4CAF50;
        }}
        .section-verse {{
            background: linear-gradient(135deg, rgba(33, 150, 243, 0.2), rgba(33, 150, 243, 0.1));
            border-left: 4px solid #2196F3;
            color: #2196F3;
        }}
        .section-chorus {{
            background: linear-gradient(135deg, rgba(255, 152, 0, 0.2), rgba(255, 152, 0, 0.1));
            border-left: 4px solid #FF9800;
            color: #FF9800;
        }}
        .section-bridge {{
            background: linear-gradient(135deg, rgba(156, 39, 176, 0.2), rgba(156, 39, 176, 0.1));
            border-left: 4px solid #9C27B0;
            color: #9C27B0;
        }}
        .section-outro {{
            background: linear-gradient(135deg, rgba(96, 125, 139, 0.2), rgba(96, 125, 139, 0.1));
            border-left: 4px solid #607D8B;
            color: #607D8B;
        }}
        .section-section {{
            background: linear-gradient(135deg, rgba(121, 85, 72, 0.2), rgba(121, 85, 72, 0.1));
            border-left: 4px solid #795548;
            color: #795548;
        }}
        @media print {{
            .section-marker {{
                background: #f5f5f5 !important;
                border-left-width: 3px;
            }}
        }}

        /* 오디오 플레이어 스타일 */
        .audio-player-section {{
            background: var(--bg-secondary);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 20px;
            margin-bottom: 30px;
        }}
        .audio-player-section h3 {{
            color: var(--text-primary);
            margin: 0 0 15px 0;
            font-size: 1rem;
            display: flex;
            align-items: center;
            gap: 8px;
        }}
        .audio-players {{
            display: flex;
            flex-wrap: wrap;
            gap: 20px;
        }}
        .audio-player-card {{
            flex: 1;
            min-width: 280px;
            background: var(--bg-tertiary);
            border-radius: 8px;
            padding: 15px;
        }}
        .audio-player-card .player-label {{
            color: var(--text-secondary);
            font-size: 0.85rem;
            margin-bottom: 10px;
            display: flex;
            align-items: center;
            gap: 6px;
        }}
        .audio-player-card .player-label .icon {{
            font-size: 1.1rem;
        }}
        .audio-player-card audio {{
            width: 100%;
            height: 40px;
            border-radius: 6px;
        }}
        .audio-player-card audio::-webkit-media-controls-panel {{
            background: var(--bg-secondary);
        }}
        .sync-controls {{
            margin-top: 15px;
            padding-top: 15px;
            border-top: 1px solid var(--border-color);
            display: flex;
            align-items: center;
            gap: 15px;
            flex-wrap: wrap;
        }}
        .sync-btn {{
            background: var(--accent-blue);
            color: white;
            border: none;
            border-radius: 6px;
            padding: 8px 16px;
            cursor: pointer;
            font-size: 0.85rem;
            display: flex;
            align-items: center;
            gap: 6px;
            transition: background 0.2s;
        }}
        .sync-btn:hover {{
            background: #4090e0;
        }}
        .sync-btn.active {{
            background: var(--accent-green);
        }}
        .volume-control {{
            display: flex;
            align-items: center;
            gap: 8px;
            color: var(--text-secondary);
            font-size: 0.85rem;
        }}
        .volume-control input[type="range"] {{
            width: 80px;
            height: 4px;
            background: var(--bg-tertiary);
            border-radius: 2px;
            cursor: pointer;
        }}
        @media print {{
            .audio-player-section {{
                display: none;
            }}
        }}
        @media (max-width: 768px) {{
            .audio-players {{
                flex-direction: column;
            }}
            .audio-player-card {{
                min-width: auto;
            }}
        }}

        /* 리허설 모드 스타일 */
        .rehearsal-section {{
            background: var(--bg-secondary);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 20px;
            margin-bottom: 30px;
        }}
        .rehearsal-section h3 {{
            color: var(--text-primary);
            margin: 0 0 15px 0;
            font-size: 1rem;
            display: flex;
            align-items: center;
            gap: 8px;
        }}
        .rehearsal-controls {{
            display: flex;
            flex-wrap: wrap;
            gap: 15px;
            align-items: center;
        }}
        .section-selector {{
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
        }}
        .section-btn {{
            background: var(--bg-tertiary);
            border: 1px solid var(--border-color);
            border-radius: 6px;
            padding: 8px 14px;
            color: var(--text-secondary);
            cursor: pointer;
            font-size: 0.85rem;
            transition: all 0.2s;
        }}
        .section-btn:hover {{
            background: var(--bg-primary);
            border-color: var(--accent-blue);
        }}
        .section-btn.active {{
            background: var(--accent-blue);
            color: white;
            border-color: var(--accent-blue);
        }}
        .section-btn.looping {{
            animation: pulse 1s infinite;
        }}
        @keyframes pulse {{
            0%, 100% {{ box-shadow: 0 0 0 0 rgba(88, 166, 255, 0.4); }}
            50% {{ box-shadow: 0 0 0 8px rgba(88, 166, 255, 0); }}
        }}
        .loop-controls {{
            display: flex;
            align-items: center;
            gap: 12px;
            padding: 10px 15px;
            background: var(--bg-tertiary);
            border-radius: 8px;
        }}
        .loop-btn {{
            background: var(--accent-orange);
            color: white;
            border: none;
            border-radius: 6px;
            padding: 8px 16px;
            cursor: pointer;
            font-size: 0.85rem;
            display: flex;
            align-items: center;
            gap: 6px;
            transition: background 0.2s;
        }}
        .loop-btn:hover {{
            background: #c08820;
        }}
        .loop-btn.active {{
            background: var(--accent-green);
        }}
        .loop-btn:disabled {{
            background: var(--text-muted);
            cursor: not-allowed;
        }}
        .speed-control {{
            display: flex;
            align-items: center;
            gap: 8px;
            color: var(--text-secondary);
            font-size: 0.85rem;
        }}
        .speed-control select {{
            background: var(--bg-secondary);
            border: 1px solid var(--border-color);
            border-radius: 4px;
            padding: 4px 8px;
            color: var(--text-primary);
            cursor: pointer;
        }}
        .loop-info {{
            color: var(--text-muted);
            font-size: 0.8rem;
            margin-top: 10px;
            display: flex;
            align-items: center;
            gap: 8px;
        }}
        .loop-info .time-display {{
            font-family: 'JetBrains Mono', monospace;
            color: var(--accent-green);
        }}
        @media print {{
            .rehearsal-section {{
                display: none;
            }}
        }}
        @media (max-width: 768px) {{
            .rehearsal-controls {{
                flex-direction: column;
                align-items: stretch;
            }}
            .section-selector {{
                justify-content: center;
            }}
            .loop-controls {{
                justify-content: center;
            }}
        }}

        /* POD Go 프리셋 스타일 */
        .podgo-section {{
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 20px;
            margin-bottom: 30px;
        }}
        .podgo-section h3 {{
            color: #ff6b35;
            margin: 0 0 15px 0;
            font-size: 1rem;
            display: flex;
            align-items: center;
            gap: 8px;
        }}
        .podgo-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
        }}
        .podgo-card {{
            background: rgba(255, 255, 255, 0.05);
            border-radius: 8px;
            padding: 15px;
        }}
        .podgo-card h4 {{
            color: var(--accent-orange);
            margin: 0 0 10px 0;
            font-size: 0.85rem;
            text-transform: uppercase;
            letter-spacing: 1px;
            display: flex;
            align-items: center;
            gap: 6px;
        }}
        .podgo-card .setting-row {{
            display: flex;
            justify-content: space-between;
            padding: 4px 0;
            border-bottom: 1px solid rgba(255, 255, 255, 0.05);
        }}
        .podgo-card .setting-row:last-child {{
            border-bottom: none;
        }}
        .podgo-card .setting-label {{
            color: var(--text-muted);
            font-size: 0.85rem;
        }}
        .podgo-card .setting-value {{
            color: var(--text-primary);
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.85rem;
        }}
        .podgo-card .model-name {{
            font-size: 1rem;
            font-weight: 600;
            color: var(--accent-green);
            margin-bottom: 10px;
        }}
        .podgo-knob {{
            display: inline-flex;
            flex-direction: column;
            align-items: center;
            gap: 4px;
            padding: 8px;
        }}
        .podgo-knob .knob-value {{
            width: 36px;
            height: 36px;
            border-radius: 50%;
            background: linear-gradient(135deg, #333 0%, #1a1a1a 100%);
            border: 2px solid var(--accent-orange);
            display: flex;
            align-items: center;
            justify-content: center;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.75rem;
            color: var(--accent-orange);
        }}
        .podgo-knob .knob-label {{
            font-size: 0.7rem;
            color: var(--text-muted);
            text-transform: uppercase;
        }}
        .podgo-knobs {{
            display: flex;
            flex-wrap: wrap;
            gap: 5px;
            justify-content: center;
        }}
        @media print {{
            .podgo-section {{
                background: #f5f5f5;
                border: 1px solid #ddd;
            }}
        }}
    </style>
</head>
<body>
    <div class="container">
        <header class="header">
            <h1>🎸 {title}</h1>
            <p class="subtitle">Guitar TAB with Chords & Lyrics</p>
        </header>

        <div class="meta-info">
            <div class="meta-item">
                <div class="label">Tempo</div>
                <div class="value">{self.tempo} BPM</div>
            </div>
            <div class="meta-item">
                <div class="label">Notes</div>
                <div class="value">{len(tab_notes)}</div>
            </div>
            <div class="meta-item">
                <div class="label">Tuning</div>
                <div class="value">Standard</div>
            </div>
            <div class="meta-item">
                <div class="label">Time</div>
                <div class="value">4/4</div>
            </div>
        </div>

{self._generate_audio_player_html(audio_paths, output_path)}

{self._generate_rehearsal_panel_html(sections)}

{self._generate_podgo_preset_html(pod_go_preset)}

{self._generate_chord_diagrams_html(chords)}

        <div class="tab-container">
{tab_data}
        </div>

        <div class="legend">
            <div class="legend-item">
                <span class="legend-color string"></span>
                <span>String Names</span>
            </div>
            <div class="legend-item">
                <span class="legend-color fret"></span>
                <span>Fret Numbers</span>
            </div>
            <div class="legend-item">
                <span class="legend-color chord"></span>
                <span>Chord Symbols</span>
            </div>
            <div class="legend-item">
                <span class="legend-color lyrics"></span>
                <span>Lyrics</span>
            </div>
        </div>

        <footer class="footer">
            Generated by Guitar Worship Assistant
        </footer>
    </div>
</body>
</html>'''

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        logger.info(f"HTML file saved: {output_path}")

    def _generate_structured_tab_data(
        self,
        tab_notes: List[TabNote],
        chords: Optional[List] = None,
        lyrics: Optional[List[Dict]] = None,
        beats_per_line: int = 8,
        beats_per_measure: int = 4,
        subdivisions: int = 4,  # 16분음표 단위
        sections: Optional[List] = None
    ) -> str:
        """구조화된 TAB HTML 데이터 생성 (16분음표 리듬 지원)"""
        import html as html_module

        if not tab_notes:
            return '<p style="color: var(--text-muted);">No notes to display</p>'

        beat_duration = 60.0 / self.tempo
        sub_duration = beat_duration / subdivisions
        max_beat = max(int(n.start_time / beat_duration) for n in tab_notes) + 1

        # 가사를 마디별로 그룹화
        lyrics_by_measure = {}
        if lyrics:
            for lyric in lyrics:
                if 'time' in lyric:
                    measure_num = int(lyric['time'] / beat_duration) // beats_per_measure
                elif 'measure' in lyric:
                    measure_num = lyric['measure']
                else:
                    continue
                if measure_num not in lyrics_by_measure:
                    lyrics_by_measure[measure_num] = []
                lyrics_by_measure[measure_num].append(lyric.get('text', ''))

        # 섹션을 마디별로 매핑
        section_at_measure = {}
        if sections:
            for section in sections:
                # 섹션 시작 마디 계산
                start_measure = int(section.start_time / beat_duration) // beats_per_measure
                section_at_measure[start_measure] = section

        num_lines = (max_beat + beats_per_line - 1) // beats_per_line
        result_html = []

        for line_idx in range(num_lines):
            start_beat = line_idx * beats_per_line
            end_beat = min(start_beat + beats_per_line, max_beat)

            start_measure = (start_beat // beats_per_measure) + 1
            end_measure = ((end_beat - 1) // beats_per_measure) + 1

            # 코드 라인 생성
            chord_items = []
            for beat in range(start_beat, end_beat):
                beat_start = beat * beat_duration
                is_measure_start = (beat % beats_per_measure == 0)

                if is_measure_start and chords:
                    chord_at_beat = None
                    for c in chords:
                        if c.start_time <= beat_start < c.end_time:
                            chord_at_beat = c
                            break
                    if chord_at_beat and chord_at_beat.chord_name != 'N':
                        chord_items.append(f'<span class="chord-item highlight">{html_module.escape(chord_at_beat.display_name)}</span>')
                    else:
                        chord_items.append('<span class="chord-item"></span>')

            # 리듬 가이드 생성
            rhythm_items = []
            for beat in range(start_beat, end_beat):
                is_measure_start = (beat % beats_per_measure == 0)
                beat_in_measure = (beat % beats_per_measure) + 1
                if is_measure_start:
                    rhythm_items.append(f'<span class="rhythm-beat beat-start">{beat_in_measure}</span>')
                else:
                    rhythm_items.append(f'<span class="rhythm-beat">{beat_in_measure}</span>')
                # 나머지 subdivision 표시
                for sub in range(1, subdivisions):
                    if sub == 2:  # 8분음표 위치
                        rhythm_items.append('<span class="rhythm-sub eighth">+</span>')
                    else:
                        rhythm_items.append('<span class="rhythm-sub">·</span>')

            # TAB 라인 생성 (16분음표 단위)
            lines = {i: [] for i in range(6)}
            for beat in range(start_beat, end_beat):
                beat_start = beat * beat_duration
                is_measure_start = (beat % beats_per_measure == 0)

                for sub in range(subdivisions):
                    sub_start = beat_start + sub * sub_duration
                    sub_end = sub_start + sub_duration
                    is_first_sub = (sub == 0)

                    for string_idx in range(6):
                        sub_notes = [n for n in tab_notes
                                    if n.string == string_idx and
                                    sub_start <= n.start_time < sub_end]

                        if is_first_sub and is_measure_start:
                            bar = '<span class="bar">|</span>'
                        else:
                            bar = ''

                        if sub_notes:
                            fret = sub_notes[0].fret
                            lines[string_idx].append(f'{bar}<span class="fret">{fret}</span>')
                        else:
                            lines[string_idx].append(f'{bar}<span class="dash">-</span>')

            # 가사 수집
            lyric_texts = []
            for m in range(start_measure - 1, end_measure):
                if m in lyrics_by_measure:
                    lyric_texts.extend(lyrics_by_measure[m])

            # 섹션 마커 생성
            section_marker = ""
            for m in range(start_measure - 1, end_measure):
                if m in section_at_measure:
                    section = section_at_measure[m]
                    section_type = section.name if hasattr(section, 'name') else 'section'
                    section_label = section.label if hasattr(section, 'label') else f'Section {m+1}'
                    section_marker = f'''
                <div class="section-marker section-{section_type}">
                    <span class="section-icon">{self._get_section_icon(section_type)}</span>
                    <span class="section-label">{html_module.escape(section_label)}</span>
                </div>'''
                    break  # 첫 번째 섹션만 표시

            # HTML 조립
            result_html.append(f'''
            <div class="measure-group">{section_marker}
                <div class="measure-header">
                    <span class="measure-number">Measure {start_measure}-{end_measure}</span>
                </div>
                <div class="chord-line">{''.join(chord_items)}</div>
                <div class="rhythm-line">{''.join(rhythm_items)}</div>
                <div class="tab-lines">''')

            for string_idx in range(5, -1, -1):
                string_name = STRING_NAMES[string_idx]
                tab_content = ''.join(lines[string_idx])
                result_html.append(f'''
                    <div class="tab-line">
                        <span class="string-name">{string_name}</span>
                        <span class="tab-content">|{tab_content}|</span>
                    </div>''')

            result_html.append('</div>')

            if lyric_texts:
                lyric_line = ' '.join(lyric_texts)
                result_html.append(f'<div class="lyrics-line">{html_module.escape(lyric_line)}</div>')

            result_html.append('</div>')

        return '\n'.join(result_html)

    def _generate_audio_player_html(
        self,
        audio_paths: Optional[Dict[str, Path]] = None,
        html_output_path: Optional[Path] = None
    ) -> str:
        """
        오디오 비교 플레이어 HTML 생성

        Args:
            audio_paths: {'original': Path, 'guitar': Path} 딕셔너리
            html_output_path: HTML 파일 출력 경로 (상대 경로 계산용)

        Returns:
            오디오 플레이어 HTML 문자열
        """
        if not audio_paths:
            return ""

        # 상대 경로 계산
        def get_relative_path(audio_path: Path) -> str:
            if html_output_path:
                try:
                    return str(audio_path.relative_to(html_output_path.parent))
                except ValueError:
                    pass
            return str(audio_path)

        players_html = []

        if 'original' in audio_paths and audio_paths['original']:
            original_path = get_relative_path(Path(audio_paths['original']))
            players_html.append(f'''
            <div class="audio-player-card">
                <div class="player-label">
                    <span class="icon">🎵</span>
                    <span>원본 오디오</span>
                </div>
                <audio id="audio-original" controls preload="metadata">
                    <source src="{original_path}" type="audio/wav">
                    브라우저가 오디오를 지원하지 않습니다.
                </audio>
            </div>''')

        if 'guitar' in audio_paths and audio_paths['guitar']:
            guitar_path = get_relative_path(Path(audio_paths['guitar']))
            players_html.append(f'''
            <div class="audio-player-card">
                <div class="player-label">
                    <span class="icon">🎸</span>
                    <span>분리된 기타</span>
                </div>
                <audio id="audio-guitar" controls preload="metadata">
                    <source src="{guitar_path}" type="audio/wav">
                    브라우저가 오디오를 지원하지 않습니다.
                </audio>
            </div>''')

        if not players_html:
            return ""

        # 동기화 컨트롤 (두 개의 오디오가 있을 때만)
        sync_controls = ""
        if len(players_html) >= 2:
            sync_controls = '''
            <div class="sync-controls">
                <button class="sync-btn" id="sync-btn" onclick="toggleSync()">
                    <span>🔗</span>
                    <span id="sync-text">동기화 재생</span>
                </button>
                <div class="volume-control">
                    <label>원본:</label>
                    <input type="range" id="vol-original" min="0" max="100" value="50"
                           onchange="updateVolume('original', this.value)">
                </div>
                <div class="volume-control">
                    <label>기타:</label>
                    <input type="range" id="vol-guitar" min="0" max="100" value="100"
                           onchange="updateVolume('guitar', this.value)">
                </div>
            </div>
            <script>
            let isSynced = false;
            const originalAudio = document.getElementById('audio-original');
            const guitarAudio = document.getElementById('audio-guitar');

            function toggleSync() {
                isSynced = !isSynced;
                const btn = document.getElementById('sync-btn');
                const text = document.getElementById('sync-text');
                if (isSynced) {
                    btn.classList.add('active');
                    text.textContent = '동기화 중';
                    // 기타 위치를 원본에 맞춤
                    if (originalAudio && guitarAudio) {
                        guitarAudio.currentTime = originalAudio.currentTime;
                    }
                } else {
                    btn.classList.remove('active');
                    text.textContent = '동기화 재생';
                }
            }

            // 재생 동기화
            if (originalAudio) {
                originalAudio.addEventListener('play', () => {
                    if (isSynced && guitarAudio) {
                        guitarAudio.currentTime = originalAudio.currentTime;
                        guitarAudio.play();
                    }
                });
                originalAudio.addEventListener('pause', () => {
                    if (isSynced && guitarAudio) guitarAudio.pause();
                });
                originalAudio.addEventListener('seeked', () => {
                    if (isSynced && guitarAudio) {
                        guitarAudio.currentTime = originalAudio.currentTime;
                    }
                });
            }

            if (guitarAudio) {
                guitarAudio.addEventListener('play', () => {
                    if (isSynced && originalAudio) {
                        originalAudio.currentTime = guitarAudio.currentTime;
                        originalAudio.play();
                    }
                });
                guitarAudio.addEventListener('pause', () => {
                    if (isSynced && originalAudio) originalAudio.pause();
                });
                guitarAudio.addEventListener('seeked', () => {
                    if (isSynced && originalAudio) {
                        originalAudio.currentTime = guitarAudio.currentTime;
                    }
                });
            }

            function updateVolume(track, value) {
                const audio = document.getElementById('audio-' + track);
                if (audio) audio.volume = value / 100;
            }

            // 초기 볼륨 설정
            if (originalAudio) originalAudio.volume = 0.5;
            if (guitarAudio) guitarAudio.volume = 1.0;
            </script>'''

        return f'''
        <div class="audio-player-section">
            <h3>🎧 오디오 비교 플레이어</h3>
            <div class="audio-players">
                {''.join(players_html)}
            </div>
            {sync_controls}
        </div>'''

    def _generate_rehearsal_panel_html(self, sections: Optional[List] = None) -> str:
        """
        리허설 모드 패널 HTML 생성

        Args:
            sections: Section 리스트

        Returns:
            리허설 패널 HTML 문자열
        """
        if not sections:
            return ""

        # 섹션 버튼 생성
        section_buttons = []
        sections_data = []

        for i, section in enumerate(sections):
            icon = self._get_section_icon(section.name)
            duration = section.end_time - section.start_time
            section_buttons.append(
                f'<button class="section-btn" data-section="{i}" '
                f'data-start="{section.start_time}" data-end="{section.end_time}">'
                f'{icon} {section.label} ({duration:.0f}s)</button>'
            )
            sections_data.append({
                'label': section.label,
                'start': section.start_time,
                'end': section.end_time,
                'name': section.name
            })

        import json
        sections_json = json.dumps(sections_data)

        return f'''
        <div class="rehearsal-section">
            <h3>🔁 리허설 모드 (섹션 반복 연습)</h3>
            <div class="rehearsal-controls">
                <div class="section-selector">
                    {' '.join(section_buttons)}
                </div>
                <div class="loop-controls">
                    <button class="loop-btn" id="loop-btn" disabled onclick="toggleLoop()">
                        <span>🔄</span>
                        <span id="loop-text">구간 반복</span>
                    </button>
                    <div class="speed-control">
                        <label>속도:</label>
                        <select id="playback-speed" onchange="updatePlaybackSpeed(this.value)">
                            <option value="0.5">0.5x (느리게)</option>
                            <option value="0.75">0.75x</option>
                            <option value="1" selected>1x (정상)</option>
                            <option value="1.25">1.25x</option>
                            <option value="1.5">1.5x (빠르게)</option>
                        </select>
                    </div>
                </div>
            </div>
            <div class="loop-info" id="loop-info" style="display: none;">
                <span>🎯 선택된 구간:</span>
                <span id="selected-section">-</span>
                <span class="time-display">(<span id="loop-start">0:00</span> - <span id="loop-end">0:00</span>)</span>
            </div>
        </div>
        <script>
        const sectionsData = {sections_json};
        let selectedSection = null;
        let isLooping = false;
        let loopInterval = null;

        // 섹션 버튼 클릭 이벤트
        document.querySelectorAll('.section-btn').forEach(btn => {{
            btn.addEventListener('click', function() {{
                // 이전 선택 해제
                document.querySelectorAll('.section-btn').forEach(b => b.classList.remove('active'));

                // 현재 선택
                this.classList.add('active');
                const sectionIdx = parseInt(this.dataset.section);
                selectedSection = sectionsData[sectionIdx];

                // 정보 업데이트
                document.getElementById('loop-info').style.display = 'flex';
                document.getElementById('selected-section').textContent = selectedSection.label;
                document.getElementById('loop-start').textContent = formatTime(selectedSection.start);
                document.getElementById('loop-end').textContent = formatTime(selectedSection.end);

                // 루프 버튼 활성화
                document.getElementById('loop-btn').disabled = false;

                // 오디오 위치 이동
                const guitarAudio = document.getElementById('audio-guitar');
                if (guitarAudio) {{
                    guitarAudio.currentTime = selectedSection.start;
                }}
            }});
        }});

        function toggleLoop() {{
            isLooping = !isLooping;
            const btn = document.getElementById('loop-btn');
            const text = document.getElementById('loop-text');

            if (isLooping && selectedSection) {{
                btn.classList.add('active');
                text.textContent = '반복 중지';

                // 선택된 섹션 버튼에 애니메이션
                const activeBtn = document.querySelector('.section-btn.active');
                if (activeBtn) activeBtn.classList.add('looping');

                // 오디오 재생 및 루프 설정
                const guitarAudio = document.getElementById('audio-guitar');
                if (guitarAudio) {{
                    guitarAudio.currentTime = selectedSection.start;
                    guitarAudio.play();

                    // 구간 종료 체크
                    if (loopInterval) clearInterval(loopInterval);
                    loopInterval = setInterval(() => {{
                        if (guitarAudio.currentTime >= selectedSection.end) {{
                            guitarAudio.currentTime = selectedSection.start;
                        }}
                    }}, 100);
                }}
            }} else {{
                btn.classList.remove('active');
                text.textContent = '구간 반복';

                document.querySelectorAll('.section-btn').forEach(b => b.classList.remove('looping'));

                if (loopInterval) {{
                    clearInterval(loopInterval);
                    loopInterval = null;
                }}
            }}
        }}

        function updatePlaybackSpeed(speed) {{
            const guitarAudio = document.getElementById('audio-guitar');
            const originalAudio = document.getElementById('audio-original');

            if (guitarAudio) guitarAudio.playbackRate = parseFloat(speed);
            if (originalAudio) originalAudio.playbackRate = parseFloat(speed);
        }}

        function formatTime(seconds) {{
            const mins = Math.floor(seconds / 60);
            const secs = Math.floor(seconds % 60);
            return mins + ':' + secs.toString().padStart(2, '0');
        }}
        </script>'''

    def _generate_podgo_preset_html(self, preset: Optional[Any] = None) -> str:
        """
        POD Go 프리셋 추천 HTML 생성

        Args:
            preset: PodGoPreset 객체

        Returns:
            POD Go 프리셋 HTML 문자열
        """
        if not preset:
            return ""

        # 앰프 정보
        amp_card = f'''
        <div class="podgo-card">
            <h4>🎸 앰프</h4>
            <div class="model-name">{preset.amp_model}</div>
            <div class="podgo-knobs">
                <div class="podgo-knob">
                    <div class="knob-value">{preset.drive:.1f}</div>
                    <div class="knob-label">Drive</div>
                </div>
                <div class="podgo-knob">
                    <div class="knob-value">{preset.bass:.1f}</div>
                    <div class="knob-label">Bass</div>
                </div>
                <div class="podgo-knob">
                    <div class="knob-value">{preset.mid:.1f}</div>
                    <div class="knob-label">Mid</div>
                </div>
                <div class="podgo-knob">
                    <div class="knob-value">{preset.treble:.1f}</div>
                    <div class="knob-label">Treble</div>
                </div>
                <div class="podgo-knob">
                    <div class="knob-value">{preset.presence:.1f}</div>
                    <div class="knob-label">Pres</div>
                </div>
            </div>
        </div>'''

        # 캐비닛 정보
        cab_card = f'''
        <div class="podgo-card">
            <h4>📦 캐비닛</h4>
            <div class="model-name">{preset.cab_model}</div>
            <div class="setting-row">
                <span class="setting-label">Mic</span>
                <span class="setting-value">SM57 (Default)</span>
            </div>
            <div class="setting-row">
                <span class="setting-label">Distance</span>
                <span class="setting-value">2.5"</span>
            </div>
        </div>'''

        # 리버브 정보
        reverb_card = ""
        if preset.reverb_type:
            reverb_card = f'''
        <div class="podgo-card">
            <h4>🌊 리버브</h4>
            <div class="model-name">{preset.reverb_type}</div>
            <div class="setting-row">
                <span class="setting-label">Mix</span>
                <span class="setting-value">{preset.reverb_mix:.0f}%</span>
            </div>
            <div class="setting-row">
                <span class="setting-label">Decay</span>
                <span class="setting-value">{preset.reverb_decay:.1f}</span>
            </div>
        </div>'''

        # 딜레이 정보
        delay_card = ""
        if preset.delay_type:
            delay_card = f'''
        <div class="podgo-card">
            <h4>⏱️ 딜레이</h4>
            <div class="model-name">{preset.delay_type}</div>
            <div class="setting-row">
                <span class="setting-label">Time</span>
                <span class="setting-value">{preset.delay_time_ms:.0f}ms</span>
            </div>
            <div class="setting-row">
                <span class="setting-label">Mix</span>
                <span class="setting-value">{preset.delay_mix:.0f}%</span>
            </div>
            <div class="setting-row">
                <span class="setting-label">Feedback</span>
                <span class="setting-value">{preset.delay_feedback:.0f}%</span>
            </div>
        </div>'''

        return f'''
        <div class="podgo-section">
            <h3>🎛️ POD Go 추천 세팅</h3>
            <div class="podgo-grid">
                {amp_card}
                {cab_card}
                {reverb_card}
                {delay_card}
            </div>
        </div>'''

    def _generate_chord_diagrams_html(self, chords: Optional[List] = None) -> str:
        """코드 다이어그램 HTML 생성"""
        if not chords:
            return ""

        try:
            from src.chord_diagram import ChordDiagramGenerator
        except ImportError:
            logger.warning("ChordDiagramGenerator not available")
            return ""

        generator = ChordDiagramGenerator()
        return generator.generate_chord_chart(chords)

    def _get_section_icon(self, section_type: str) -> str:
        """섹션 타입에 따른 아이콘 반환"""
        icons = {
            'intro': '🎬',
            'verse': '📖',
            'chorus': '🎵',
            'bridge': '🌉',
            'outro': '🏁',
            'pre-chorus': '⬆️',
            'interlude': '🎸',
            'solo': '🎸',
            'section': '📍'
        }
        return icons.get(section_type.lower(), '📍')

    def to_pdf(
        self,
        tab_notes: List[TabNote],
        output_path: Path,
        title: str = "Guitar TAB",
        chords: Optional[List] = None,
        lyrics: Optional[List[Dict]] = None
    ):
        """
        PDF 형식으로 저장

        Args:
            tab_notes: TabNote 리스트
            output_path: 출력 파일 경로
            title: 문서 제목
            chords: ChordEvent 리스트 (옵션)
            lyrics: 가사 리스트 [{'time': 초, 'text': '가사'}, ...] (옵션)
        """
        try:
            from reportlab.lib.pagesizes import A4
            from reportlab.lib.units import mm
            from reportlab.pdfgen import canvas
            from reportlab.pdfbase import pdfmetrics
            from reportlab.pdfbase.ttfonts import TTFont

            ascii_tab = self.to_ascii(tab_notes, chords=chords, lyrics=lyrics)
            lines = ascii_tab.split('\n')

            c = canvas.Canvas(str(output_path), pagesize=A4)
            width, height = A4

            # 폰트 설정 (모노스페이스)
            c.setFont("Courier", 10)

            # 제목
            c.setFont("Helvetica-Bold", 18)
            c.drawString(20*mm, height - 20*mm, f"🎸 {title}")

            # 정보
            c.setFont("Helvetica", 10)
            c.drawString(20*mm, height - 30*mm, f"Tempo: {self.tempo} BPM | Notes: {len(tab_notes)} | Tuning: Standard (EADGBE)")

            # TAB 내용
            c.setFont("Courier", 9)
            y = height - 45*mm
            line_height = 4*mm

            for line in lines:
                if y < 20*mm:  # 새 페이지
                    c.showPage()
                    c.setFont("Courier", 9)
                    y = height - 20*mm

                c.drawString(15*mm, y, line)
                y -= line_height

            # 푸터
            c.setFont("Helvetica", 8)
            c.drawString(20*mm, 10*mm, "Generated by Guitar Worship Assistant")

            c.save()
            logger.info(f"PDF file saved: {output_path}")

        except ImportError:
            logger.warning("reportlab not installed, trying weasyprint...")
            self._to_pdf_via_html(tab_notes, output_path, title, chords=chords, lyrics=lyrics)

    def _to_pdf_via_html(self, tab_notes: List[TabNote], output_path: Path, title: str,
                         chords: Optional[List] = None, lyrics: Optional[List[Dict]] = None):
        """HTML을 통한 PDF 생성 (weasyprint 사용)"""
        try:
            from weasyprint import HTML
            import tempfile

            # 임시 HTML 생성
            with tempfile.NamedTemporaryFile(mode='w', suffix='.html', delete=False, encoding='utf-8') as f:
                temp_html = Path(f.name)
                self.to_html(tab_notes, temp_html, title, chords=chords, lyrics=lyrics)

            # PDF 변환
            HTML(filename=str(temp_html)).write_pdf(str(output_path))
            temp_html.unlink()
            logger.info(f"PDF file saved: {output_path}")

        except ImportError:
            logger.error("Neither reportlab nor weasyprint installed. Run: pip install reportlab")
            raise RuntimeError("PDF generation requires reportlab or weasyprint. Run: pip install reportlab")

    def to_sheet_music(
        self,
        tab_notes: List[TabNote],
        output_path: Path,
        title: str = "Guitar Sheet Music",
        chords: Optional[List] = None,
        format: str = "musicxml"
    ):
        """
        표준 음표 악보 생성 (music21 사용)

        Args:
            tab_notes: TabNote 리스트
            output_path: 출력 파일 경로 (.musicxml)
            title: 악보 제목
            chords: ChordEvent 리스트 (옵션)
            format: 출력 형식 (musicxml, midi)
        """
        from music21 import stream, note as m21note, chord as m21chord
        from music21 import instrument, tempo, meter, metadata

        logger.info(f"Generating sheet music: {output_path}")

        # 스코어 생성
        score = stream.Score()
        score.metadata = metadata.Metadata()
        score.metadata.title = title
        score.metadata.composer = "Guitar Worship Assistant"

        # 기타 파트
        guitar_part = stream.Part()
        guitar_part.id = "Guitar"
        guitar_part.insert(0, instrument.AcousticGuitar())
        guitar_part.insert(0, tempo.MetronomeMark(number=self.tempo))
        guitar_part.insert(0, meter.TimeSignature('4/4'))

        # 박자 단위
        beat_duration = 60.0 / self.tempo

        # 노트를 마디 단위로 그룹화 (4박자 = 1마디)
        notes_by_measure = {}
        for tab_note in tab_notes:
            measure_num = int(tab_note.start_time / beat_duration) // 4
            beat_in_measure = int(tab_note.start_time / beat_duration) % 4
            key = (measure_num, beat_in_measure)
            if key not in notes_by_measure:
                notes_by_measure[key] = []
            notes_by_measure[key].append(tab_note)

        if not notes_by_measure:
            logger.warning("No notes to generate sheet music")
            return

        max_measure = max(k[0] for k in notes_by_measure.keys())

        # 마디별로 노트 추가
        for measure_num in range(max_measure + 1):
            measure = stream.Measure(number=measure_num + 1)

            for beat in range(4):
                key = (measure_num, beat)
                if key in notes_by_measure:
                    beat_notes = notes_by_measure[key]

                    # 동시 노트 → 코드
                    if len(beat_notes) > 1:
                        pitches = [self.tuning[tn.string] + tn.fret for tn in beat_notes]
                        c = m21chord.Chord(pitches)
                        c.quarterLength = 1.0
                        measure.append(c)
                    else:
                        # 단일 노트
                        tn = beat_notes[0]
                        pitch = self.tuning[tn.string] + tn.fret
                        n = m21note.Note(pitch)
                        n.quarterLength = 1.0
                        measure.append(n)
                else:
                    # 쉼표
                    r = m21note.Rest()
                    r.quarterLength = 1.0
                    measure.append(r)

            guitar_part.append(measure)

        score.append(guitar_part)

        # 코드 기호 추가 (선택적)
        if chords:
            self._add_chord_symbols(score, chords, beat_duration)

        # 출력 형식에 따라 저장
        output_path = Path(output_path)

        try:
            score.write('musicxml', fp=str(output_path))
            logger.info(f"Sheet music saved: {output_path}")
        except Exception as e:
            logger.error(f"Sheet music generation failed: {e}")
            raise

    def _add_chord_symbols(self, score, chords: List, beat_duration: float):
        """악보에 코드 기호 추가"""
        from music21 import harmony

        part = score.parts[0]

        for chord_event in chords:
            # 코드 위치 계산
            offset = chord_event.start_time / beat_duration

            # 코드 기호 생성
            chord_name = chord_event.chord_name
            if chord_name != 'N':
                try:
                    cs = harmony.ChordSymbol(chord_event.display_name)
                    part.insert(offset, cs)
                except Exception:
                    pass  # 인식 못하는 코드 무시

    def to_sheet_music_html(
        self,
        tab_notes: List[TabNote],
        output_path: Path,
        title: str = "Guitar Sheet Music",
        chords: Optional[List] = None,
        lyrics: Optional[List[Dict]] = None
    ):
        """
        음표 악보를 HTML 형식으로 생성 (VexFlow 사용)

        Args:
            tab_notes: TabNote 리스트
            output_path: 출력 파일 경로 (.html)
            title: 악보 제목
            chords: ChordEvent 리스트 (옵션)
            lyrics: 가사 리스트 [{'time': 초, 'text': '가사'}, ...] 또는
                   [{'measure': 마디번호, 'text': '가사'}, ...]
        """
        logger.info(f"Generating sheet music HTML: {output_path}")

        # MIDI 피치 → 음이름 변환
        NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

        def midi_to_note_name(midi_pitch):
            note = NOTE_NAMES[midi_pitch % 12]
            octave = (midi_pitch // 12) - 1
            return f"{note}{octave}"

        def midi_to_vexflow(midi_pitch):
            """MIDI 피치를 VexFlow 형식으로 변환 (예: 'C/4')"""
            note = NOTE_NAMES[midi_pitch % 12].lower().replace('#', '#')
            octave = (midi_pitch // 12) - 1
            # VexFlow는 C#을 c#로 표기
            if '#' in note:
                return f"{note[0]}#/{octave}"
            return f"{note}/{octave}"

        beat_duration = 60.0 / self.tempo

        # 노트를 마디별로 그룹화
        notes_by_measure = {}
        for tab_note in tab_notes:
            measure_num = int(tab_note.start_time / beat_duration) // 4
            beat_in_measure = int(tab_note.start_time / beat_duration) % 4
            key = (measure_num, beat_in_measure)
            if key not in notes_by_measure:
                notes_by_measure[key] = []
            # MIDI 피치로 변환
            pitch = self.tuning[tab_note.string] + tab_note.fret
            notes_by_measure[key].append({
                'pitch': pitch,
                'note_name': midi_to_note_name(pitch),
                'vexflow': midi_to_vexflow(pitch),
                'string': tab_note.string,
                'fret': tab_note.fret
            })

        if not notes_by_measure:
            logger.warning("No notes to generate sheet music")
            return

        max_measure = max(k[0] for k in notes_by_measure.keys())

        # VexFlow 데이터 생성
        measures_data = []
        for measure_num in range(min(max_measure + 1, 100)):  # 최대 100마디
            measure_notes = []
            for beat in range(4):
                key = (measure_num, beat)
                if key in notes_by_measure:
                    beat_notes = notes_by_measure[key]
                    if len(beat_notes) > 1:
                        # 코드: 여러 음 동시
                        keys = [n['vexflow'] for n in beat_notes]
                        measure_notes.append({'keys': keys, 'duration': 'q'})
                    else:
                        measure_notes.append({'keys': [beat_notes[0]['vexflow']], 'duration': 'q'})
                else:
                    # 쉼표
                    measure_notes.append({'keys': ['b/4'], 'duration': 'qr'})
            measures_data.append(measure_notes)

        # 코드 정보 처리
        chord_data = []
        if chords:
            for chord in chords:
                measure_num = int(chord.start_time / beat_duration) // 4
                beat_in_measure = int(chord.start_time / beat_duration) % 4
                if chord.chord_name != 'N':
                    chord_data.append({
                        'measure': measure_num,
                        'beat': beat_in_measure,
                        'name': chord.display_name
                    })

        # 가사 처리
        lyrics_by_measure = {}
        if lyrics:
            beat_duration = 60.0 / self.tempo
            for lyric in lyrics:
                if 'measure' in lyric:
                    measure_num = lyric['measure']
                elif 'time' in lyric:
                    measure_num = int(lyric['time'] / beat_duration) // 4
                else:
                    continue
                if measure_num not in lyrics_by_measure:
                    lyrics_by_measure[measure_num] = []
                lyrics_by_measure[measure_num].append(lyric.get('text', ''))

        import json
        measures_json = json.dumps(measures_data[:100])  # 처음 100마디만
        chords_json = json.dumps(chord_data)
        lyrics_json = json.dumps(lyrics_by_measure)

        html_content = f'''<!DOCTYPE html>
<html lang="ko">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <script src="https://cdn.jsdelivr.net/npm/vexflow@4.2.2/build/cjs/vexflow.js"></script>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background-color: #f8f9fa;
            padding: 20px;
            max-width: 1400px;
            margin: 0 auto;
        }}
        h1 {{
            color: #333;
            border-bottom: 2px solid #333;
            padding-bottom: 10px;
        }}
        .info {{
            color: #666;
            margin-bottom: 20px;
        }}
        .sheet-container {{
            background-color: #fff;
            border: 1px solid #ddd;
            border-radius: 8px;
            padding: 20px;
            overflow-x: auto;
        }}
        #notation {{
            min-height: 200px;
        }}
        .measure-group {{
            margin-bottom: 30px;
        }}
        .legend {{
            background: #f0f0f0;
            padding: 15px;
            border-radius: 8px;
            margin-top: 20px;
        }}
        .legend h3 {{
            margin-top: 0;
        }}
        .note-table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 20px;
            font-family: 'Courier New', monospace;
        }}
        .note-table th, .note-table td {{
            border: 1px solid #ddd;
            padding: 8px;
            text-align: center;
        }}
        .note-table th {{
            background: #f5f5f5;
        }}
        .note-table tr:nth-child(even) {{
            background: #fafafa;
        }}
        .lyrics-cell {{
            color: #2196F3;
            font-weight: bold;
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            font-size: 13px;
        }}
        .lyrics-section {{
            background: #e3f2fd;
            padding: 15px;
            border-radius: 8px;
            margin-top: 20px;
        }}
        .lyrics-section h3 {{
            margin-top: 0;
            color: #1976D2;
        }}
        .lyrics-line {{
            display: flex;
            margin-bottom: 8px;
            align-items: baseline;
        }}
        .lyrics-measure {{
            width: 50px;
            font-weight: bold;
            color: #666;
        }}
        .lyrics-text {{
            font-size: 15px;
            color: #333;
        }}
        .footer {{
            color: #999;
            font-size: 12px;
            margin-top: 20px;
            text-align: center;
        }}
    </style>
</head>
<body>
    <h1>🎼 {title}</h1>
    <div class="info">
        <p><strong>Tempo:</strong> {self.tempo} BPM | <strong>Notes:</strong> {len(tab_notes)} | <strong>Measures:</strong> {max_measure + 1} | <strong>Time Signature:</strong> 4/4</p>
    </div>

    <div class="sheet-container">
        <div id="notation"></div>
    </div>

    <div class="legend">
        <h3>📋 마디별 음표 정보 (처음 30마디)</h3>
        <table class="note-table">
            <tr>
                <th>마디</th>
                <th>가사</th>
                <th>Beat 1</th>
                <th>Beat 2</th>
                <th>Beat 3</th>
                <th>Beat 4</th>
            </tr>
'''
        # 텍스트 테이블 추가 (처음 30마디)
        for measure_num in range(min(max_measure + 1, 30)):
            html_content += f"            <tr><td><strong>{measure_num + 1}</strong></td>"
            # 가사
            if measure_num in lyrics_by_measure:
                lyric_text = ' '.join(lyrics_by_measure[measure_num])
                html_content += f'<td class="lyrics-cell">{lyric_text}</td>'
            else:
                html_content += '<td>-</td>'
            # 음표
            for beat in range(4):
                key = (measure_num, beat)
                if key in notes_by_measure:
                    notes = notes_by_measure[key]
                    note_names = ', '.join([n['note_name'] for n in notes])
                    html_content += f"<td>{note_names}</td>"
                else:
                    html_content += "<td>-</td>"
            html_content += "</tr>\n"

        html_content += '''        </table>
    </div>'''

        # 가사 섹션 (가사가 있는 경우)
        if lyrics_by_measure:
            html_content += '''
    <div class="lyrics-section">
        <h3>🎤 가사</h3>
'''
            for measure_num in sorted(lyrics_by_measure.keys()):
                lyric_text = ' '.join(lyrics_by_measure[measure_num])
                html_content += f'''        <div class="lyrics-line">
            <span class="lyrics-measure">[{measure_num + 1}]</span>
            <span class="lyrics-text">{lyric_text}</span>
        </div>
'''
            html_content += '''    </div>'''

        html_content += f'''

    <div class="footer">
        Generated by Guitar Worship Assistant | Total: {len(tab_notes)} notes, {max_measure + 1} measures
    </div>

    <script>
        const {{ Renderer, Stave, StaveNote, Voice, Formatter, Accidental }} = Vex.Flow;

        const measuresData = {measures_json};
        const chordsData = {chords_json};

        const container = document.getElementById('notation');
        const renderer = new Renderer(container, Renderer.Backends.SVG);

        // 악보 크기 설정
        const measureWidth = 250;
        const measuresPerLine = 4;
        const lineHeight = 120;
        const numLines = Math.ceil(Math.min(measuresData.length, 40) / measuresPerLine);

        renderer.resize(measuresPerLine * measureWidth + 50, numLines * lineHeight + 50);
        const context = renderer.getContext();
        context.setFont('Arial', 10);

        // 마디 렌더링 (최대 40마디)
        const maxMeasures = Math.min(measuresData.length, 40);

        for (let i = 0; i < maxMeasures; i++) {{
            const lineNum = Math.floor(i / measuresPerLine);
            const posInLine = i % measuresPerLine;

            const x = 10 + posInLine * measureWidth;
            const y = 30 + lineNum * lineHeight;

            // 보표 생성
            const stave = new Stave(x, y, measureWidth - 10);
            if (posInLine === 0) {{
                stave.addClef('treble');
            }}
            stave.setContext(context).draw();

            // 노트 생성
            const measureNotes = measuresData[i];
            const notes = measureNotes.map(noteData => {{
                try {{
                    const note = new StaveNote({{
                        keys: noteData.keys,
                        duration: noteData.duration
                    }});

                    // 샵 처리
                    noteData.keys.forEach((key, idx) => {{
                        if (key.includes('#')) {{
                            note.addModifier(new Accidental('#'), idx);
                        }}
                    }});

                    return note;
                }} catch(e) {{
                    // 오류 시 쉼표로 대체
                    return new StaveNote({{ keys: ['b/4'], duration: 'qr' }});
                }}
            }});

            try {{
                const voice = new Voice({{ num_beats: 4, beat_value: 4 }});
                voice.addTickables(notes);
                new Formatter().joinVoices([voice]).format([voice], measureWidth - 50);
                voice.draw(context, stave);
            }} catch(e) {{
                console.log('Measure ' + i + ' render error:', e);
            }}
        }}
    </script>
</body>
</html>'''

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        logger.info(f"Sheet music HTML saved: {output_path}")

    def to_sheet_music_pdf(
        self,
        tab_notes: List[TabNote],
        output_path: Path,
        title: str = "Guitar Sheet Music",
        chords: Optional[List] = None,
        lyrics: Optional[List[Dict]] = None
    ):
        """
        음표 악보를 PDF 형식으로 생성

        Args:
            tab_notes: TabNote 리스트
            output_path: 출력 파일 경로 (.pdf)
            title: 악보 제목
            chords: ChordEvent 리스트 (옵션)
            lyrics: 가사 리스트 [{'time': 초, 'text': '가사'}, ...]
        """
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.units import mm
        from reportlab.pdfgen import canvas

        logger.info(f"Generating sheet music PDF: {output_path}")

        # MIDI 피치 → 음이름 변환
        NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

        def midi_to_note_name(midi_pitch):
            note = NOTE_NAMES[midi_pitch % 12]
            octave = (midi_pitch // 12) - 1
            return f"{note}{octave}"

        beat_duration = 60.0 / self.tempo

        # 노트를 마디별로 그룹화
        notes_by_measure = {}
        for tab_note in tab_notes:
            measure_num = int(tab_note.start_time / beat_duration) // 4
            beat_in_measure = int(tab_note.start_time / beat_duration) % 4
            key = (measure_num, beat_in_measure)
            if key not in notes_by_measure:
                notes_by_measure[key] = []
            pitch = self.tuning[tab_note.string] + tab_note.fret
            notes_by_measure[key].append({
                'pitch': pitch,
                'note_name': midi_to_note_name(pitch),
                'string': tab_note.string,
                'fret': tab_note.fret
            })

        if not notes_by_measure:
            logger.warning("No notes to generate sheet music")
            return

        max_measure = max(k[0] for k in notes_by_measure.keys())

        # 가사 처리
        lyrics_by_measure = {}
        if lyrics:
            for lyric in lyrics:
                if 'measure' in lyric:
                    measure_num = lyric['measure']
                elif 'time' in lyric:
                    measure_num = int(lyric['time'] / beat_duration) // 4
                else:
                    continue
                if measure_num not in lyrics_by_measure:
                    lyrics_by_measure[measure_num] = []
                lyrics_by_measure[measure_num].append(lyric.get('text', ''))

        # PDF 생성
        c = canvas.Canvas(str(output_path), pagesize=A4)
        width, height = A4

        # 제목
        c.setFont("Helvetica-Bold", 20)
        c.drawString(20*mm, height - 20*mm, f"🎼 {title}")

        # 정보
        c.setFont("Helvetica", 11)
        c.drawString(20*mm, height - 30*mm,
                    f"Tempo: {self.tempo} BPM | Notes: {len(tab_notes)} | Measures: {max_measure + 1} | Time: 4/4")

        # 마디별 음표 테이블
        c.setFont("Helvetica-Bold", 12)
        c.drawString(20*mm, height - 45*mm, "마디별 음표 정보")

        y = height - 55*mm
        c.setFont("Courier", 9)

        # 헤더
        c.setFont("Courier-Bold", 9)
        header = f"{'마디':^6} {'가사':^16} {'Beat 1':^10} {'Beat 2':^10} {'Beat 3':^10} {'Beat 4':^10}"
        c.drawString(15*mm, y, header)
        y -= 5*mm
        c.drawString(15*mm, y, "-" * 75)
        y -= 4*mm

        c.setFont("Courier", 9)
        page_num = 1

        for measure_num in range(max_measure + 1):
            if y < 25*mm:
                # 새 페이지
                c.setFont("Helvetica", 8)
                c.drawString(width - 30*mm, 10*mm, f"Page {page_num}")
                c.showPage()
                page_num += 1
                y = height - 20*mm
                c.setFont("Courier-Bold", 9)
                header = f"{'마디':^6} {'가사':^16} {'Beat 1':^10} {'Beat 2':^10} {'Beat 3':^10} {'Beat 4':^10}"
                c.drawString(15*mm, y, header)
                y -= 5*mm
                c.drawString(15*mm, y, "-" * 75)
                y -= 4*mm
                c.setFont("Courier", 9)

            # 가사
            lyric_str = ""
            if measure_num in lyrics_by_measure:
                lyric_str = ' '.join(lyrics_by_measure[measure_num])[:15]  # 최대 15자

            line = f"{measure_num + 1:^6} {lyric_str:^16}"
            for beat in range(4):
                key = (measure_num, beat)
                if key in notes_by_measure:
                    notes = notes_by_measure[key]
                    note_str = ','.join([n['note_name'] for n in notes[:2]])  # 최대 2개
                    if len(notes) > 2:
                        note_str += ".."
                    line += f" {note_str:^9}"
                else:
                    line += f" {'-':^9}"

            c.drawString(15*mm, y, line)
            y -= 4*mm

        # 푸터
        c.setFont("Helvetica", 8)
        c.drawString(20*mm, 10*mm, "Generated by Guitar Worship Assistant")
        c.drawString(width - 30*mm, 10*mm, f"Page {page_num}")

        c.save()
        logger.info(f"Sheet music PDF saved: {output_path}")

    def to_combined_tab_and_notation(
        self,
        tab_notes: List[TabNote],
        output_path: Path,
        title: str = "Guitar TAB + Notation",
        chords: Optional[List] = None
    ):
        """
        TAB과 오선보 결합 악보 생성

        Args:
            tab_notes: TabNote 리스트
            output_path: 출력 파일 경로
            title: 악보 제목
            chords: ChordEvent 리스트 (옵션)
        """
        from music21 import stream, note as m21note, chord as m21chord
        from music21 import instrument, tempo, meter, metadata, tablature

        logger.info(f"Generating combined TAB + notation: {output_path}")

        # 스코어 생성
        score = stream.Score()
        score.metadata = metadata.Metadata()
        score.metadata.title = title

        # 오선보 파트
        notation_part = stream.Part()
        notation_part.id = "Notation"
        notation_part.insert(0, instrument.AcousticGuitar())
        notation_part.insert(0, tempo.MetronomeMark(number=self.tempo))
        notation_part.insert(0, meter.TimeSignature('4/4'))

        # TAB 파트
        tab_part = stream.Part()
        tab_part.id = "TAB"
        tab_part.insert(0, tablature.GuitarFretBoard())

        beat_duration = 60.0 / self.tempo

        # 노트를 박자별로 그룹화
        notes_by_beat = {}
        for tab_note in tab_notes:
            beat_num = int(tab_note.start_time / beat_duration)
            if beat_num not in notes_by_beat:
                notes_by_beat[beat_num] = []
            notes_by_beat[beat_num].append(tab_note)

        max_beat = max(notes_by_beat.keys()) if notes_by_beat else 0

        current_offset = 0.0
        for beat_num in range(max_beat + 1):
            if beat_num in notes_by_beat:
                beat_notes = notes_by_beat[beat_num]

                if len(beat_notes) > 1:
                    # 코드
                    pitches = [self.tuning[tn.string] + tn.fret for tn in beat_notes]
                    c = m21chord.Chord(pitches)
                    c.duration.quarterLength = 1.0
                    notation_part.insert(current_offset, c)
                    tab_part.insert(current_offset, c)
                else:
                    tn = beat_notes[0]
                    pitch = self.tuning[tn.string] + tn.fret
                    n = m21note.Note(pitch)
                    n.duration.quarterLength = 1.0
                    notation_part.insert(current_offset, n)
                    tab_part.insert(current_offset, n)
            else:
                r = m21note.Rest()
                r.duration.quarterLength = 1.0
                notation_part.insert(current_offset, r)
                tab_part.insert(current_offset, r)

            current_offset += 1.0

        score.append(notation_part)
        score.append(tab_part)

        # 저장
        output_path = Path(output_path)
        score.write('musicxml', fp=str(output_path))
        logger.info(f"Combined notation saved: {output_path}")


# CLI 테스트
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python tab_generator.py <midi_file> [output.gp5]")
        sys.exit(1)
        
    logging.basicConfig(level=logging.INFO)
    
    midi_path = Path(sys.argv[1])
    output_path = Path(sys.argv[2]) if len(sys.argv) > 2 else midi_path.with_suffix(".gp5")
    
    generator = TabGenerator()
    tab_notes = generator.generate(midi_path)
    
    # ASCII TAB 출력
    print("\n=== ASCII TAB ===")
    print(generator.to_ascii(tab_notes))
    
    # Guitar Pro 저장
    try:
        generator.to_guitar_pro(tab_notes, output_path)
    except ImportError:
        print("pyguitarpro not available, skipping .gp5 output")
        
    # MusicXML 저장
    try:
        generator.to_musicxml(tab_notes, output_path.with_suffix(".xml"))
    except ImportError:
        print("music21 not available, skipping MusicXML output")
