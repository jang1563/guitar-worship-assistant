#!/usr/bin/env python3
"""
가사 포함 음표 악보 생성 테스트
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import logging
logging.basicConfig(level=logging.INFO)

from src.tab_generator import TabGenerator
from src.lyrics_loader import load_auto

def main():
    base_dir = Path(__file__).parent.parent
    midi_path = base_dir / "outputs/youtube_test.mid"
    lyrics_path = base_dir / "outputs/sample_lyrics.txt"
    html_path = base_dir / "outputs/youtube_test_with_lyrics.html"
    pdf_path = base_dir / "outputs/youtube_test_with_lyrics.pdf"

    if not midi_path.exists():
        print(f"MIDI file not found: {midi_path}")
        return 1

    print("=" * 50)
    print("가사 포함 음표 악보 생성 테스트")
    print("=" * 50)

    generator = TabGenerator(tempo=144)

    print(f"\n1. Loading MIDI: {midi_path}")
    tab_notes = generator.generate(midi_path)
    print(f"   Generated {len(tab_notes)} tab notes")

    # 가사 로드
    print(f"\n2. Loading lyrics: {lyrics_path}")
    lyrics = load_auto(lyrics_path)
    print(f"   Loaded {len(lyrics)} lyrics entries")
    for l in lyrics[:5]:
        print(f"      [{l['measure']+1}] {l['text']}")
    if len(lyrics) > 5:
        print(f"      ... and {len(lyrics) - 5} more")

    # HTML 생성 (가사 포함)
    print(f"\n3. Generating HTML with lyrics: {html_path}")
    try:
        generator.to_sheet_music_html(
            tab_notes,
            html_path,
            title="YouTube Test - 가사 포함",
            lyrics=lyrics
        )
        print(f"   SUCCESS! File size: {html_path.stat().st_size:,} bytes")
    except Exception as e:
        print(f"   FAILED: {e}")
        import traceback
        traceback.print_exc()
        return 1

    # PDF 생성 (가사 포함)
    print(f"\n4. Generating PDF with lyrics: {pdf_path}")
    try:
        generator.to_sheet_music_pdf(
            tab_notes,
            pdf_path,
            title="YouTube Test - 가사 포함",
            lyrics=lyrics
        )
        print(f"   SUCCESS! File size: {pdf_path.stat().st_size:,} bytes")
    except Exception as e:
        print(f"   FAILED: {e}")
        import traceback
        traceback.print_exc()
        return 1

    print("\n" + "=" * 50)
    print("테스트 완료!")
    print("=" * 50)
    print(f"\n생성된 파일:")
    print(f"  - {html_path}")
    print(f"  - {pdf_path}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
