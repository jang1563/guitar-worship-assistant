#!/usr/bin/env python3
"""
음표 악보 생성 테스트
"""
import sys
from pathlib import Path

# 프로젝트 루트 추가
sys.path.insert(0, str(Path(__file__).parent.parent))

import logging
logging.basicConfig(level=logging.INFO)

from src.tab_generator import TabGenerator
from src.chord_detector import ChordDetector

def main():
    # 경로 설정 (절대 경로)
    base_dir = Path(__file__).parent.parent
    midi_path = base_dir / "outputs/youtube_test.mid"
    audio_path = base_dir / "outputs/youtube_test.wav"
    sheet_path = base_dir / "outputs/youtube_test_sheet.musicxml"

    if not midi_path.exists():
        print(f"MIDI file not found: {midi_path}")
        return 1

    print("=" * 50)
    print("음표 악보 생성 테스트")
    print("=" * 50)

    # TAB Generator 로드
    generator = TabGenerator(tempo=144)  # BPM 144 (감지된 143.6에 가까운 값)

    # MIDI 로드 및 TAB 생성
    print(f"\n1. Loading MIDI: {midi_path}")
    tab_notes = generator.generate(midi_path)
    print(f"   Generated {len(tab_notes)} tab notes")

    # 코드 감지 (오디오 파일이 있으면)
    chords = None
    if audio_path.exists():
        print(f"\n2. Detecting chords from: {audio_path}")
        try:
            detector = ChordDetector(large_voca=False)
            chords = detector.detect(audio_path)
            print(f"   Detected {len(chords)} chord events")
        except Exception as e:
            print(f"   Chord detection skipped: {e}")

    # 음표 악보 생성
    print(f"\n3. Generating sheet music: {sheet_path}")
    try:
        generator.to_sheet_music(
            tab_notes,
            sheet_path,
            title="YouTube Test - Guitar",
            chords=chords
        )
        print(f"   SUCCESS! File saved: {sheet_path}")
        print(f"   File size: {sheet_path.stat().st_size:,} bytes")
    except Exception as e:
        print(f"   FAILED: {e}")
        import traceback
        traceback.print_exc()
        return 1

    print("\n" + "=" * 50)
    print("테스트 완료!")
    print("=" * 50)
    return 0

if __name__ == "__main__":
    sys.exit(main())
