#!/usr/bin/env python3
"""
정확도 벤치마크 테스트

현재 파이프라인의 정확도를 측정하고 개선점을 분석
"""
import sys
from pathlib import Path
import json

sys.path.insert(0, str(Path(__file__).parent.parent))

import logging
logging.basicConfig(level=logging.INFO, format='%(message)s')

import numpy as np

from src.tab_generator import TabGenerator
from src.evaluator import TabEvaluator, EvaluationResult
from src.bpm_detector import BPMDetector


def analyze_note_distribution(tab_notes, tempo):
    """노트 분포 분석"""
    beat_duration = 60.0 / tempo

    # 노트 간격 분석
    intervals = []
    for i in range(1, len(tab_notes)):
        interval = tab_notes[i].start_time - tab_notes[i-1].start_time
        intervals.append(interval)

    # 프렛 분포
    fret_counts = {}
    string_counts = {}
    for note in tab_notes:
        fret_counts[note.fret] = fret_counts.get(note.fret, 0) + 1
        string_counts[note.string] = string_counts.get(note.string, 0) + 1

    return {
        'total_notes': len(tab_notes),
        'avg_interval': np.mean(intervals) if intervals else 0,
        'min_interval': np.min(intervals) if intervals else 0,
        'max_interval': np.max(intervals) if intervals else 0,
        'fret_distribution': dict(sorted(fret_counts.items())),
        'string_distribution': dict(sorted(string_counts.items())),
        'duration_seconds': tab_notes[-1].end_time if tab_notes else 0,
        'notes_per_second': len(tab_notes) / tab_notes[-1].end_time if tab_notes else 0
    }


def identify_potential_errors(tab_notes, tempo):
    """잠재적 오류 패턴 식별"""
    issues = []
    beat_duration = 60.0 / tempo

    # 1. 너무 짧은 노트 (32분음표 미만)
    min_duration = beat_duration / 8  # 32분음표
    short_notes = [n for n in tab_notes if (n.end_time - n.start_time) < min_duration]
    if short_notes:
        issues.append({
            'type': 'short_notes',
            'count': len(short_notes),
            'description': f'{len(short_notes)}개의 매우 짧은 노트 (< 32분음표)',
            'severity': 'medium'
        })

    # 2. 비정상적으로 빠른 연속 노트
    fast_sequences = 0
    for i in range(1, len(tab_notes)):
        interval = tab_notes[i].start_time - tab_notes[i-1].start_time
        if interval < beat_duration / 16:  # 64분음표보다 빠름
            fast_sequences += 1
    if fast_sequences:
        issues.append({
            'type': 'fast_sequences',
            'count': fast_sequences,
            'description': f'{fast_sequences}개의 비정상적으로 빠른 연속 노트',
            'severity': 'high'
        })

    # 3. 높은 프렛 위치 (12프렛 이상)
    high_fret_notes = [n for n in tab_notes if n.fret > 12]
    if len(high_fret_notes) > len(tab_notes) * 0.1:  # 10% 이상
        issues.append({
            'type': 'high_frets',
            'count': len(high_fret_notes),
            'description': f'{len(high_fret_notes)}개의 높은 프렛 노트 (> 12프렛)',
            'severity': 'low'
        })

    # 4. 급격한 포지션 점프
    position_jumps = 0
    for i in range(1, len(tab_notes)):
        fret_diff = abs(tab_notes[i].fret - tab_notes[i-1].fret)
        if fret_diff > 7:  # 7프렛 이상 점프
            position_jumps += 1
    if position_jumps:
        issues.append({
            'type': 'position_jumps',
            'count': position_jumps,
            'description': f'{position_jumps}개의 급격한 포지션 점프 (> 7프렛)',
            'severity': 'medium'
        })

    # 5. 동일 시간에 같은 줄에서 여러 노트 (물리적 불가능)
    time_string_map = {}
    impossible_notes = 0
    for n in tab_notes:
        key = (round(n.start_time, 3), n.string)
        if key in time_string_map:
            impossible_notes += 1
        else:
            time_string_map[key] = n
    if impossible_notes:
        issues.append({
            'type': 'impossible_notes',
            'count': impossible_notes,
            'description': f'{impossible_notes}개의 물리적으로 불가능한 노트 (동시 같은 줄)',
            'severity': 'high'
        })

    return issues


def suggest_improvements(issues, distribution):
    """개선 제안"""
    suggestions = []

    for issue in issues:
        if issue['type'] == 'short_notes':
            suggestions.append({
                'issue': issue['description'],
                'solution': '최소 노트 길이 필터링 적용 (예: 64분음표 이상만 유지)',
                'implementation': 'tab_generator.py에서 min_duration 파라미터 추가'
            })
        elif issue['type'] == 'fast_sequences':
            suggestions.append({
                'issue': issue['description'],
                'solution': 'MIDI 노트 병합 또는 노이즈 필터링',
                'implementation': 'pitch_tracker.py에서 onset 병합 로직 추가'
            })
        elif issue['type'] == 'position_jumps':
            suggestions.append({
                'issue': issue['description'],
                'solution': '운지법 최적화 비용 함수 조정',
                'implementation': 'FingeringOptimizer의 position_jump 페널티 증가'
            })
        elif issue['type'] == 'impossible_notes':
            suggestions.append({
                'issue': issue['description'],
                'solution': '동시 노트 충돌 해결 로직 추가',
                'implementation': '같은 줄 동시 노트 중 하나만 선택하는 필터 추가'
            })

    # 노트 밀도 기반 제안
    if distribution['notes_per_second'] > 10:
        suggestions.append({
            'issue': f'높은 노트 밀도: {distribution["notes_per_second"]:.1f} notes/sec',
            'solution': '노트 필터링 또는 onset threshold 조정',
            'implementation': 'pitch_tracker에서 onset_threshold 증가'
        })

    return suggestions


def main():
    base_dir = Path(__file__).parent.parent
    midi_path = base_dir / "outputs/midi/youtube_test.mid"
    audio_path = base_dir / "outputs/audio/youtube_test.wav"

    print("=" * 70)
    print("🎯 Guitar Worship Assistant - 정확도 벤치마크")
    print("=" * 70)

    if not midi_path.exists():
        print(f"❌ MIDI 파일을 찾을 수 없습니다: {midi_path}")
        return 1

    # 1. BPM 감지
    print("\n📊 1. BPM 분석")
    print("-" * 50)
    if audio_path.exists():
        detector = BPMDetector()
        bpm_result = detector.detect(audio_path)
        tempo = round(bpm_result.bpm)
        print(f"   감지된 BPM: {bpm_result.bpm:.1f} (신뢰도: {bpm_result.confidence:.0%})")
        print(f"   박자: {bpm_result.time_signature[0]}/{bpm_result.time_signature[1]}")
    else:
        tempo = 120
        print(f"   기본 BPM 사용: {tempo}")

    # 2. TAB 생성
    print("\n📊 2. TAB 생성 분석")
    print("-" * 50)
    generator = TabGenerator(tempo=tempo)
    tab_notes = generator.generate(midi_path)
    print(f"   생성된 노트: {len(tab_notes)}개")

    # 3. 노트 분포 분석
    print("\n📊 3. 노트 분포 분석")
    print("-" * 50)
    distribution = analyze_note_distribution(tab_notes, tempo)
    print(f"   총 노트 수: {distribution['total_notes']}")
    print(f"   곡 길이: {distribution['duration_seconds']:.1f}초")
    print(f"   노트 밀도: {distribution['notes_per_second']:.2f} notes/sec")
    print(f"   평균 노트 간격: {distribution['avg_interval']*1000:.1f}ms")
    print(f"   최소 노트 간격: {distribution['min_interval']*1000:.1f}ms")

    print("\n   프렛 분포:")
    for fret, count in list(distribution['fret_distribution'].items())[:10]:
        bar = "█" * (count // 50)
        print(f"     프렛 {fret:2d}: {count:4d} {bar}")

    print("\n   줄 분포:")
    string_names = ['E(6)', 'A(5)', 'D(4)', 'G(3)', 'B(2)', 'e(1)']
    for string, count in distribution['string_distribution'].items():
        bar = "█" * (count // 50)
        print(f"     {string_names[string]}: {count:4d} {bar}")

    # 4. 잠재적 오류 식별
    print("\n📊 4. 잠재적 오류 패턴 분석")
    print("-" * 50)
    issues = identify_potential_errors(tab_notes, tempo)

    if issues:
        for issue in issues:
            severity_emoji = {"high": "🔴", "medium": "🟡", "low": "🟢"}[issue['severity']]
            print(f"   {severity_emoji} {issue['description']}")
    else:
        print("   ✅ 심각한 오류 패턴이 발견되지 않았습니다")

    # 5. 개선 제안
    print("\n📊 5. 개선 제안")
    print("-" * 50)
    suggestions = suggest_improvements(issues, distribution)

    if suggestions:
        for i, suggestion in enumerate(suggestions, 1):
            print(f"\n   [{i}] {suggestion['issue']}")
            print(f"       💡 해결책: {suggestion['solution']}")
            print(f"       🔧 구현: {suggestion['implementation']}")
    else:
        print("   ✅ 현재 설정이 최적화되어 있습니다")

    # 6. 정확도 예측
    print("\n📊 6. 정확도 예측 (추정)")
    print("-" * 50)

    # 오류 기반 정확도 추정
    total_issues = sum(issue['count'] for issue in issues)
    issue_rate = total_issues / len(tab_notes) if tab_notes else 0
    estimated_accuracy = max(0, 1 - issue_rate * 0.5)  # 오류 비율의 절반을 정확도 감소로 추정

    print(f"   발견된 잠재적 오류: {total_issues}개 ({issue_rate:.1%})")
    print(f"   추정 정확도: {estimated_accuracy:.1%}")

    # 정확도 등급
    if estimated_accuracy >= 0.85:
        grade = "A (우수)"
    elif estimated_accuracy >= 0.75:
        grade = "B (양호)"
    elif estimated_accuracy >= 0.65:
        grade = "C (보통)"
    else:
        grade = "D (개선 필요)"
    print(f"   등급: {grade}")

    # 결과 저장
    result = {
        'tempo': tempo,
        'total_notes': len(tab_notes),
        'distribution': distribution,
        'issues': issues,
        'suggestions': [s['issue'] for s in suggestions],
        'estimated_accuracy': estimated_accuracy
    }

    result_path = base_dir / "outputs/analysis/benchmark_result.json"
    with open(result_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n📁 결과 저장됨: {result_path}")

    print("\n" + "=" * 70)
    print("✅ 벤치마크 완료")
    print("=" * 70)

    return 0


if __name__ == "__main__":
    sys.exit(main())
