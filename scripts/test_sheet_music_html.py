#!/usr/bin/env python3
"""
음표 악보 HTML/PDF 생성 테스트
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import logging
logging.basicConfig(level=logging.INFO)

from src.tab_generator import TabGenerator
from src.chord_detector import ChordDetector

def main():
    base_dir = Path(__file__).parent.parent
    midi_path = base_dir / "outputs/youtube_test.mid"
    audio_path = base_dir / "outputs/youtube_test.wav"
    html_path = base_dir / "outputs/youtube_test_sheet.html"
    pdf_path = base_dir / "outputs/youtube_test_sheet.pdf"

    if not midi_path.exists():
        print(f"MIDI file not found: {midi_path}")
        return 1

    print("=" * 50)
    print("음표 악보 HTML/PDF 생성 테스트")
    print("=" * 50)

    generator = TabGenerator(tempo=144)

    print(f"\n1. Loading MIDI: {midi_path}")
    tab_notes = generator.generate(midi_path)
    print(f"   Generated {len(tab_notes)} tab notes")

    # 코드 감지
    chords = None
    if audio_path.exists():
        print(f"\n2. Detecting chords...")
        try:
            detector = ChordDetector(large_voca=False)
            chords = detector.detect(audio_path)
            print(f"   Detected {len(chords)} chord events")
        except Exception as e:
            print(f"   Chord detection skipped: {e}")

    # HTML 생성
    print(f"\n3. Generating HTML: {html_path}")
    try:
        generator.to_sheet_music_html(tab_notes, html_path, title="YouTube Test - Sheet Music", chords=chords)
        print(f"   SUCCESS! File size: {html_path.stat().st_size:,} bytes")
    except Exception as e:
        print(f"   FAILED: {e}")
        import traceback
        traceback.print_exc()

    # PDF 생성
    print(f"\n4. Generating PDF: {pdf_path}")
    try:
        generator.to_sheet_music_pdf(tab_notes, pdf_path, title="YouTube Test - Sheet Music", chords=chords)
        print(f"   SUCCESS! File size: {pdf_path.stat().st_size:,} bytes")
    except Exception as e:
        print(f"   FAILED: {e}")
        import traceback
        traceback.print_exc()

    print("\n" + "=" * 50)
    print("테스트 완료!")
    print("=" * 50)
    return 0

if __name__ == "__main__":
    sys.exit(main())
