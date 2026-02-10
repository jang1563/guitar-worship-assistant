#!/usr/bin/env python3
"""
개선된 악보 렌더링 테스트 - 코드 + 가사 통합
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import logging
logging.basicConfig(level=logging.INFO)

from src.tab_generator import TabGenerator
from src.chord_detector import ChordDetector
from src.sheet_renderer import render_sheet_music
from src.lyrics_loader import load_auto, get_youtube_captions

def main():
    base_dir = Path(__file__).parent.parent
    midi_path = base_dir / "outputs/youtube_test.mid"
    audio_path = base_dir / "outputs/youtube_test.wav"
    lyrics_path = base_dir / "outputs/sample_lyrics.txt"
    output_path = base_dir / "outputs/youtube_test_premium.html"

    if not midi_path.exists():
        print(f"MIDI file not found: {midi_path}")
        return 1

    print("=" * 60)
    print("🎸 고품질 악보 렌더링 테스트")
    print("=" * 60)

    # TAB 생성
    generator = TabGenerator(tempo=144)
    print(f"\n1. Loading MIDI...")
    tab_notes = generator.generate(midi_path)
    print(f"   ✓ Generated {len(tab_notes)} tab notes")

    # 코드 감지
    chords = None
    if audio_path.exists():
        print(f"\n2. Detecting chords (BTC model)...")
        try:
            detector = ChordDetector(large_voca=False)
            chords = detector.detect(audio_path)
            print(f"   ✓ Detected {len(chords)} chord events")
            # 처음 5개 코드 표시
            for c in chords[:5]:
                print(f"      {c.start_time:5.1f}s: {c.display_name}")
        except Exception as e:
            print(f"   ⚠ Chord detection failed: {e}")

    # 가사 로드
    lyrics = None
    if lyrics_path.exists():
        print(f"\n3. Loading lyrics...")
        lyrics = load_auto(lyrics_path)
        print(f"   ✓ Loaded {len(lyrics)} lyrics entries")

    # 고품질 악보 렌더링
    print(f"\n4. Rendering premium sheet music...")
    try:
        render_sheet_music(
            tab_notes=tab_notes,
            output_path=output_path,
            tempo=generator.tempo,
            tuning=generator.tuning,
            title="예배 기타 악보",
            chords=chords,
            lyrics=lyrics
        )
        print(f"   ✓ SUCCESS! File: {output_path}")
        print(f"   ✓ Size: {output_path.stat().st_size:,} bytes")
    except Exception as e:
        print(f"   ✗ FAILED: {e}")
        import traceback
        traceback.print_exc()
        return 1

    print("\n" + "=" * 60)
    print("✅ 완료!")
    print("=" * 60)
    print(f"\n📄 생성된 파일: {output_path}")
    print("   브라우저에서 열어 확인하세요!")
    return 0

if __name__ == "__main__":
    sys.exit(main())
