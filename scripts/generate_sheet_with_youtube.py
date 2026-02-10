#!/usr/bin/env python3
"""
YouTube 자막 + 코드 + 악보 통합 생성

사용법:
    python generate_sheet_with_youtube.py <youtube_url>
    python generate_sheet_with_youtube.py --midi <midi_file> --audio <audio_file> --url <youtube_url>
"""
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import logging
logging.basicConfig(level=logging.INFO, format='%(message)s')

from src.tab_generator import TabGenerator
from src.chord_detector import ChordDetector
from src.sheet_renderer import render_sheet_music
from src.lyrics_loader import get_youtube_captions

def main():
    parser = argparse.ArgumentParser(description='YouTube 자막 기반 악보 생성')
    parser.add_argument('url', nargs='?', help='YouTube URL')
    parser.add_argument('--midi', help='MIDI 파일 경로')
    parser.add_argument('--audio', help='오디오 파일 경로')
    parser.add_argument('--output', '-o', help='출력 파일 경로')
    parser.add_argument('--title', '-t', default='예배 기타 악보', help='악보 제목')
    parser.add_argument('--lang', default='ko', help='자막 언어 (기본: ko)')

    args = parser.parse_args()

    base_dir = Path(__file__).parent.parent

    # 기본 경로 설정 (새 디렉토리 구조)
    midi_path = Path(args.midi) if args.midi else base_dir / "outputs/midi/youtube_test.mid"
    audio_path = Path(args.audio) if args.audio else base_dir / "outputs/audio/youtube_test.wav"
    output_path = Path(args.output) if args.output else base_dir / "outputs/sheet/generated.html"

    print("=" * 60)
    print("🎸 YouTube 자막 기반 악보 생성")
    print("=" * 60)

    # 파일 확인
    if not midi_path.exists():
        print(f"❌ MIDI 파일을 찾을 수 없습니다: {midi_path}")
        return 1

    # 1. TAB 생성
    print(f"\n📝 1. MIDI 로드 중...")
    generator = TabGenerator(tempo=144)
    tab_notes = generator.generate(midi_path)
    print(f"   ✓ {len(tab_notes)} 노트 생성됨")

    # 2. 코드 감지
    chords = None
    if audio_path.exists():
        print(f"\n🎵 2. 코드 인식 중 (BTC 모델)...")
        try:
            detector = ChordDetector(large_voca=False)
            chords = detector.detect(audio_path)
            print(f"   ✓ {len(chords)} 코드 감지됨")

            # 대표 코드 표시
            unique_chords = list(set([c.display_name for c in chords if c.chord_name != 'N']))
            print(f"   📌 주요 코드: {', '.join(unique_chords[:10])}")
        except Exception as e:
            print(f"   ⚠ 코드 인식 실패: {e}")
    else:
        print(f"\n⚠ 오디오 파일이 없어 코드 인식을 건너뜁니다")

    # 3. YouTube 자막 가져오기
    lyrics = None
    if args.url:
        print(f"\n📺 3. YouTube 자막 추출 중...")
        print(f"   URL: {args.url}")
        try:
            lyrics = get_youtube_captions(args.url, lang=args.lang)
            if lyrics:
                print(f"   ✓ {len(lyrics)} 자막 항목 추출됨")
                # 샘플 표시
                for l in lyrics[:3]:
                    time_str = f"{int(l['time']//60)}:{int(l['time']%60):02d}"
                    text = l['text'][:30] + '...' if len(l['text']) > 30 else l['text']
                    print(f"      [{time_str}] {text}")
                if len(lyrics) > 3:
                    print(f"      ... 외 {len(lyrics) - 3}개")
            else:
                print(f"   ⚠ 자막을 찾을 수 없습니다 (자막이 없는 영상일 수 있음)")
        except Exception as e:
            print(f"   ❌ 자막 추출 실패: {e}")
    else:
        print(f"\n⚠ YouTube URL이 제공되지 않아 자막 없이 진행합니다")

    # 4. 악보 렌더링
    print(f"\n🎼 4. 고품질 악보 생성 중...")
    try:
        render_sheet_music(
            tab_notes=tab_notes,
            output_path=output_path,
            tempo=generator.tempo,
            tuning=generator.tuning,
            title=args.title,
            chords=chords,
            lyrics=lyrics
        )
        print(f"   ✓ 악보 저장됨: {output_path}")
        print(f"   ✓ 파일 크기: {output_path.stat().st_size:,} bytes")
    except Exception as e:
        print(f"   ❌ 악보 생성 실패: {e}")
        import traceback
        traceback.print_exc()
        return 1

    print("\n" + "=" * 60)
    print("✅ 완료!")
    print("=" * 60)
    print(f"\n📄 생성된 파일: {output_path}")
    print("   브라우저에서 열어 확인하세요!")

    # 요약
    print(f"\n📊 요약:")
    print(f"   - 노트: {len(tab_notes)}개")
    print(f"   - 코드: {len(chords) if chords else 0}개")
    print(f"   - 자막: {len(lyrics) if lyrics else 0}개")

    return 0

if __name__ == "__main__":
    sys.exit(main())
