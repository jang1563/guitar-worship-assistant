#!/usr/bin/env python3
"""
TAB + 가사 + 상세 코드 데모

개선된 기능 시연:
1. 상세 코드 표기 (M, m, 7, dim, aug, sus4 등)
2. 가사 표시
3. 노이즈 제거 및 충돌 해결
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import logging
logging.basicConfig(level=logging.INFO, format='%(message)s')

from src.tab_generator import TabGenerator
from src.chord_detector import ChordDetector
from src.lyrics_loader import get_youtube_captions


def main():
    base_dir = Path(__file__).parent.parent
    midi_path = base_dir / "outputs/midi/youtube_test.mid"
    audio_path = base_dir / "outputs/audio/youtube_test.wav"

    # YouTube URL (이전에 테스트한 곡)
    youtube_url = "https://www.youtube.com/watch?v=aZKVBRA_hAg"

    print("=" * 70)
    print("🎸 Guitar TAB + 가사 + 상세 코드 데모")
    print("=" * 70)

    if not midi_path.exists():
        print(f"❌ MIDI 파일을 찾을 수 없습니다: {midi_path}")
        return 1

    # 1. TAB 생성
    print("\n📝 1. TAB 생성 중...")
    generator = TabGenerator(tempo=144)
    tab_notes = generator.generate(midi_path)
    print(f"   ✓ {len(tab_notes)} 노트 생성됨")

    # 2. 코드 인식 (상세 코드 표기)
    chords = None
    if audio_path.exists():
        print("\n🎵 2. 코드 인식 중 (BTC 모델)...")
        try:
            detector = ChordDetector(large_voca=False)
            chords = detector.detect(audio_path)
            print(f"   ✓ {len(chords)} 코드 감지됨")

            # 상세 코드 표시
            print("\n   📌 코드 상세 정보 (처음 10개):")
            for chord in chords[:10]:
                if chord.chord_name != 'N':
                    print(f"      {chord.start_time:5.1f}s: {chord.display_name:6s} ({chord.full_name})")
        except Exception as e:
            print(f"   ⚠ 코드 인식 실패: {e}")

    # 3. YouTube 자막 가져오기
    lyrics = None
    print(f"\n📺 3. YouTube 자막 추출 중...")
    try:
        lyrics = get_youtube_captions(youtube_url, lang='ko')
        if lyrics:
            print(f"   ✓ {len(lyrics)} 자막 항목 추출됨")
            print("\n   📌 자막 샘플 (처음 5개):")
            for l in lyrics[:5]:
                time_str = f"{int(l['time']//60)}:{int(l['time']%60):02d}"
                text = l['text'][:40] + '...' if len(l['text']) > 40 else l['text']
                print(f"      [{time_str}] {text}")
        else:
            print("   ⚠ 자막을 찾을 수 없습니다")
    except Exception as e:
        print(f"   ❌ 자막 추출 실패: {e}")

    # 4. ASCII TAB 출력 (가사 + 코드 포함)
    print("\n" + "=" * 70)
    print("🎼 ASCII TAB (가사 + 코드 포함) - 처음 4줄")
    print("=" * 70)

    ascii_tab = generator.to_ascii(tab_notes, chords=chords, lyrics=lyrics)

    # 처음 4개 블록만 표시 (대략 40줄)
    lines = ascii_tab.split('\n')
    block_count = 0
    for i, line in enumerate(lines):
        if '[Measure' in line:
            block_count += 1
        if block_count > 4:
            break
        print(line)

    print("\n... (이하 생략)")

    # 5. HTML 파일 생성
    print("\n" + "=" * 70)
    output_html = base_dir / "outputs/tab/demo_with_lyrics.html"
    output_html.parent.mkdir(parents=True, exist_ok=True)

    generator.to_html(tab_notes, output_html, title="예배 기타 TAB", chords=chords, lyrics=lyrics)
    print(f"✅ HTML TAB 저장됨: {output_html}")
    print(f"   브라우저에서 열어 확인하세요!")

    # 6. 코드 품질 정보 요약
    if chords:
        print("\n" + "=" * 70)
        print("📊 코드 분석 요약")
        print("=" * 70)

        chord_counts = {}
        for c in chords:
            name = c.display_name
            if name != '-':
                chord_counts[name] = chord_counts.get(name, 0) + 1

        # 빈도순 정렬
        sorted_chords = sorted(chord_counts.items(), key=lambda x: x[1], reverse=True)

        print("\n   주요 코드 (빈도순):")
        for name, count in sorted_chords[:10]:
            bar = "█" * (count // 2)
            print(f"   {name:6s}: {count:3d} {bar}")

        # 코드 품질 분포
        quality_counts = {}
        for c in chords:
            q = c.quality
            if q:
                quality_counts[q] = quality_counts.get(q, 0) + 1

        print("\n   코드 품질 분포:")
        for q, count in sorted(quality_counts.items(), key=lambda x: x[1], reverse=True):
            quality_names = {
                'maj': '메이저', '': '메이저', 'min': '마이너', '7': '세븐',
                'min7': '마이너7', 'maj7': '메이저7', 'dim': '디미니시',
                'aug': '어그먼티드', 'sus4': '서스4', 'sus2': '서스2'
            }
            name = quality_names.get(q, q)
            print(f"   {name:12s}: {count}")

    print("\n" + "=" * 70)
    print("✅ 데모 완료!")
    print("=" * 70)

    return 0


if __name__ == "__main__":
    sys.exit(main())
