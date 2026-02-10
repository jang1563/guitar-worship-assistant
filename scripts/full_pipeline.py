#!/usr/bin/env python3
"""
Guitar Worship Assistant - 전체 파이프라인 (v2.1)

YouTube URL -> 오디오 추출 -> 기타 분리 -> MIDI 변환 -> 코드 인식 -> 자막 추출 -> TAB 생성

v2.1 새 기능:
- 개선된 에러 핸들링 (커스텀 예외 클래스)
- 자동 재시도 로직 (네트워크 에러)
- 메모리 부족 시 자동 청크 처리 전환
- 상세한 에러 메시지

v2.0 기능:
- 트랜스포즈 지원
- 카포 자동 추천
- 섹션 감지 (인트로/버스/코러스)
- 테크닉 감지 (슬라이드/해머온/풀오프)
- 긴 곡 청크 처리 (메모리 최적화)

Usage:
    python scripts/full_pipeline.py --url "https://youtube.com/watch?v=..."
    python scripts/full_pipeline.py --url "..." --transpose -2 --capo 2
"""

import argparse
import logging
from pathlib import Path
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.audio_extractor import AudioExtractor
from src.source_separator import SourceSeparator
from src.pitch_tracker import PitchTracker
from src.tab_generator import TabGenerator
from src.chord_detector import ChordDetector
from src.lyrics_loader import get_youtube_captions
from src.bpm_detector import BPMDetector
from src.exceptions import (
    GuitarWorshipError,
    InvalidURLError,
    VideoUnavailableError,
    NetworkError,
    RateLimitError,
    SourceSeparationError,
    OutOfMemoryError,
    AudioProcessingError,
    TranscriptionError,
)

logger = logging.getLogger(__name__)


def setup_logging(verbose: bool = False):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
        datefmt='%H:%M:%S'
    )


def print_error(step: str, error: Exception, suggestion: str = None):
    """에러 출력 포맷팅"""
    print(f"\n   ❌ {step} 실패")
    print(f"   에러: {error}")

    if isinstance(error, GuitarWorshipError):
        if error.recoverable:
            print(f"   💡 복구 가능: 재시도하면 해결될 수 있습니다")
        if error.original_error:
            logger.debug(f"원인: {error.original_error}")

    if suggestion:
        print(f"   💡 해결 방법: {suggestion}")


def cleanup_on_failure(output_dir: Path):
    """실패 시 정리 작업"""
    # 부분적으로 생성된 파일들은 그대로 유지 (디버깅 용도)
    logger.info(f"부분 결과물은 {output_dir}에 보존됩니다")


def run_full_pipeline(
    youtube_url: str,
    output_dir: Path,
    title: str = None,
    capo: int = 0,
    transpose: int = 0,
    detect_sections: bool = True,
    detect_techniques: bool = True,
    auto_capo: bool = False
):
    """
    전체 파이프라인 실행

    Args:
        youtube_url: YouTube URL
        output_dir: 출력 디렉토리
        title: 악보 제목 (기본: YouTube 제목)
        capo: 카포 위치
        transpose: 트랜스포즈 (반음 단위)
        detect_sections: 섹션 감지 여부
        detect_techniques: 테크닉 감지 여부
        auto_capo: 자동 카포 추천 사용
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 출력 디렉토리 구조
    (output_dir / "audio").mkdir(exist_ok=True)
    (output_dir / "midi").mkdir(exist_ok=True)
    (output_dir / "tab").mkdir(exist_ok=True)

    total_start = time.time()
    results = {}

    # === Step 1: Audio Extraction ===
    print("\n" + "=" * 70)
    print("📥 STEP 1: YouTube 오디오 추출")
    print("=" * 70)

    extractor = AudioExtractor(output_dir=output_dir / "audio", max_retries=3)

    start = time.time()
    try:
        audio_path, metadata = extractor.extract(youtube_url, output_name="original")
    except InvalidURLError as e:
        print_error("YouTube URL 검증", e, "올바른 YouTube URL인지 확인하세요")
        raise
    except VideoUnavailableError as e:
        print_error("영상 접근", e, "영상이 공개 상태인지 확인하세요")
        raise
    except NetworkError as e:
        print_error("네트워크 연결", e, "인터넷 연결 상태를 확인하세요")
        raise
    except RateLimitError as e:
        print_error("YouTube 제한", e, f"{e.wait_seconds}초 후 다시 시도하세요")
        raise
    except Exception as e:
        print_error("오디오 추출", e)
        raise

    video_title = metadata.get('title', 'Unknown')
    if not title:
        title = video_title

    print(f"   제목: {video_title}")
    print(f"   길이: {metadata.get('duration', 'Unknown')}초")
    print(f"   출력: {audio_path}")
    print(f"   소요시간: {time.time() - start:.1f}초")

    results['audio_path'] = audio_path
    results['metadata'] = metadata

    # === Step 2: Source Separation ===
    print("\n" + "=" * 70)
    print("🎸 STEP 2: 기타 트랙 분리 (Demucs)")
    print("=" * 70)

    separator = SourceSeparator(
        model="htdemucs_6s",
        output_dir=output_dir / "audio" / "separated"
    )

    start = time.time()
    try:
        guitar_path = separator.get_guitar(audio_path)
    except OutOfMemoryError as e:
        print_error("메모리 부족", e, "GPU 메모리를 확인하거나 --chunked 옵션을 사용하세요")
        raise
    except AudioProcessingError as e:
        print_error("오디오 처리", e, "오디오 파일이 손상되지 않았는지 확인하세요")
        raise
    except SourceSeparationError as e:
        print_error("기타 분리", e)
        raise
    except Exception as e:
        print_error("기타 분리", e)
        raise

    print(f"   기타 트랙: {guitar_path}")
    print(f"   소요시간: {time.time() - start:.1f}초")

    results['guitar_path'] = guitar_path

    # === Step 3: BPM Detection ===
    print("\n" + "=" * 70)
    print("🥁 STEP 3: BPM 감지")
    print("=" * 70)

    bpm_detector = BPMDetector()
    start = time.time()
    bpm_result = bpm_detector.detect(guitar_path)

    tempo = round(bpm_result.bpm)
    print(f"   감지된 BPM: {bpm_result.bpm:.1f} (신뢰도: {bpm_result.confidence:.0%})")
    print(f"   박자: {bpm_result.time_signature[0]}/{bpm_result.time_signature[1]}")
    print(f"   소요시간: {time.time() - start:.1f}초")

    results['tempo'] = tempo
    results['bpm_result'] = bpm_result

    # === Step 4: Pitch Tracking (MIDI) ===
    print("\n" + "=" * 70)
    print("🎵 STEP 4: MIDI 변환 (GAPS 기타 특화 모델)")
    print("=" * 70)

    tracker = PitchTracker(instrument="guitar", device="auto")
    midi_path = output_dir / "midi" / "transcription.mid"
    transcription_model = "GAPS"

    start = time.time()
    try:
        tracker.transcribe(guitar_path, midi_path)
        print(f"   ✓ GAPS 모델 사용 (GuitarSet F1: 88.1%)")
        print(f"   MIDI: {midi_path}")
        print(f"   소요시간: {time.time() - start:.1f}초")
    except Exception as e:
        print(f"   GAPS 모델 오류: {e}")
        print("   Basic-pitch 폴백 사용...")
        transcription_model = "basic-pitch"
        from src.pitch_tracker import BasicPitchTracker
        fallback = BasicPitchTracker()
        fallback.transcribe(guitar_path, midi_path)
        print(f"   MIDI (폴백): {midi_path}")

    results['transcription_model'] = transcription_model

    results['midi_path'] = midi_path

    # === Step 5: Chord Detection ===
    print("\n" + "=" * 70)
    print("🎹 STEP 5: 코드 인식 (BTC 모델)")
    print("=" * 70)

    start = time.time()
    chords = None
    try:
        detector = ChordDetector(large_voca=False)
        chords = detector.detect(guitar_path)
        print(f"   감지된 코드: {len(chords)}개")

        # 주요 코드 표시
        chord_counts = {}
        for c in chords:
            name = c.display_name
            if name != '-':
                chord_counts[name] = chord_counts.get(name, 0) + 1

        top_chords = sorted(chord_counts.items(), key=lambda x: x[1], reverse=True)[:8]
        print(f"   주요 코드: {', '.join([c[0] for c in top_chords])}")
        print(f"   소요시간: {time.time() - start:.1f}초")
    except Exception as e:
        print(f"   코드 인식 오류: {e}")

    results['chords'] = chords

    # === Step 6: YouTube Captions ===
    print("\n" + "=" * 70)
    print("📺 STEP 6: YouTube 자막 추출")
    print("=" * 70)

    start = time.time()
    lyrics = None
    try:
        lyrics = get_youtube_captions(youtube_url, lang='ko')
        if lyrics:
            print(f"   추출된 자막: {len(lyrics)}개")
            # 샘플 표시
            for l in lyrics[:3]:
                time_str = f"{int(l['time']//60)}:{int(l['time']%60):02d}"
                text = l['text'][:40] + '...' if len(l['text']) > 40 else l['text']
                print(f"      [{time_str}] {text}")
            print(f"   소요시간: {time.time() - start:.1f}초")
        else:
            print("   자막 없음 (자막이 없는 영상)")
    except Exception as e:
        print(f"   자막 추출 오류: {e}")

    results['lyrics'] = lyrics

    # === Step 6.5: Section Detection ===
    sections = None
    if detect_sections:
        print("\n" + "=" * 70)
        print("🎼 STEP 6.5: 곡 구조 분석")
        print("=" * 70)

        start = time.time()
        try:
            from src.section_detector import SectionDetector
            section_detector = SectionDetector()
            sections = section_detector.detect(guitar_path)

            print(f"   감지된 섹션: {len(sections)}개")
            for s in sections[:5]:
                time_str = f"{int(s.start_time // 60)}:{int(s.start_time % 60):02d}"
                print(f"      [{time_str}] {s.label} ({s.duration:.0f}s)")
            if len(sections) > 5:
                print(f"      ... 외 {len(sections) - 5}개")
            print(f"   소요시간: {time.time() - start:.1f}초")
        except Exception as e:
            print(f"   섹션 분석 오류: {e}")

        results['sections'] = sections

    # === Step 6.6: Capo Suggestion ===
    suggested_capo = capo
    if auto_capo and chords:
        print("\n" + "=" * 70)
        print("🎸 STEP 6.6: 카포 자동 추천")
        print("=" * 70)

        temp_generator = TabGenerator(tempo=tempo)
        capo_suggestion = temp_generator.suggest_capo(chords)

        print(f"   원본 키: {capo_suggestion['original_key']}")
        print(f"   추천 카포: {capo_suggestion['capo']}프렛")
        print(f"   연주 키: {capo_suggestion['new_key']}")
        print(f"   쉬운 코드 비율: {capo_suggestion['easy_chord_ratio']}")

        if capo == 0:  # 카포 미지정시 추천값 사용
            suggested_capo = capo_suggestion['capo']
            print(f"   → 카포 {suggested_capo}프렛 적용")

        results['capo_suggestion'] = capo_suggestion

    # === Step 7: TAB Generation ===
    print("\n" + "=" * 70)
    print("📝 STEP 7: TAB 악보 생성")
    print("=" * 70)

    generator = TabGenerator(capo=suggested_capo, tempo=tempo, transpose=transpose)

    if transpose != 0:
        print(f"   트랜스포즈: {transpose:+d} 반음")

    start = time.time()
    tab_notes = generator.generate(midi_path)
    print(f"   생성된 노트: {len(tab_notes)}개")
    print(f"   소요시간: {time.time() - start:.1f}초")

    # 코드 트랜스포즈
    if transpose != 0 and chords:
        chords = generator.transpose_chords(chords, transpose)
        print(f"   코드 트랜스포즈 완료")

    results['tab_notes'] = tab_notes

    # === Step 7.5: Technique Detection ===
    techniques = None
    if detect_techniques:
        print("\n" + "=" * 70)
        print("🎵 STEP 7.5: 테크닉 감지")
        print("=" * 70)

        start = time.time()
        try:
            from src.technique_detector import TechniqueDetector
            tech_detector = TechniqueDetector()
            techniques = tech_detector.detect(tab_notes)

            summary = tech_detector.get_summary(techniques)
            print(f"   감지된 테크닉: {summary['total']}개")
            if summary.get('breakdown'):
                for tech_type, count in summary['breakdown'].items():
                    print(f"      {tech_type}: {count}개")
            print(f"   소요시간: {time.time() - start:.1f}초")
        except Exception as e:
            print(f"   테크닉 감지 오류: {e}")

        results['techniques'] = techniques

    # === Step 7.6: Tone Analysis & POD Go Preset ===
    tone_profile = None
    pod_go_preset = None

    print("\n" + "=" * 70)
    print("🎛️ STEP 7.6: 톤 분석 및 POD Go 프리셋 추천")
    print("=" * 70)

    start = time.time()
    try:
        from src.tone_analyzer import ToneAnalyzer
        from src.preset_matcher import PresetMatcher

        tone_analyzer = ToneAnalyzer()
        tone_profile = tone_analyzer.analyze(guitar_path)

        print(f"   Gain: {tone_profile.gain_category}")
        print(f"   EQ: {tone_profile.eq_category}")
        print(f"   Reverb: {'있음' if tone_profile.has_reverb else '없음'} "
              f"({tone_profile.reverb_intensity:.0%})")
        print(f"   Delay: {'있음' if tone_profile.has_delay else '없음'}"
              + (f" ({tone_profile.delay_time_ms:.0f}ms)" if tone_profile.delay_time_ms else ""))

        # POD Go 프리셋 매칭
        matcher = PresetMatcher()
        pod_go_preset = matcher.match(tone_profile)

        print(f"\n   📟 추천 POD Go 프리셋:")
        print(f"      앰프: {pod_go_preset.amp_model}")
        print(f"      캐비닛: {pod_go_preset.cab_model}")
        print(f"      Drive: {pod_go_preset.drive:.1f}")
        if pod_go_preset.reverb_type:
            print(f"      Reverb: {pod_go_preset.reverb_type} ({pod_go_preset.reverb_mix:.0f}%)")
        if pod_go_preset.delay_type:
            print(f"      Delay: {pod_go_preset.delay_type} ({pod_go_preset.delay_time_ms:.0f}ms)")
        print(f"   소요시간: {time.time() - start:.1f}초")

    except Exception as e:
        print(f"   톤 분석 오류: {e}")

    results['tone_profile'] = tone_profile
    results['pod_go_preset'] = pod_go_preset

    # === Step 8: Output Generation ===
    print("\n" + "=" * 70)
    print("💾 STEP 8: 출력 파일 생성")
    print("=" * 70)

    # 오디오 파일 경로 (비교 플레이어용)
    audio_paths = {
        'original': audio_path,
        'guitar': guitar_path
    }

    # HTML TAB (오디오 플레이어 + POD Go 프리셋 포함)
    html_path = output_dir / "tab" / f"{Path(audio_path).stem}_tab.html"
    generator.to_html(
        tab_notes, html_path,
        title=title, chords=chords, lyrics=lyrics,
        sections=sections, audio_paths=audio_paths,
        pod_go_preset=pod_go_preset
    )
    print(f"   HTML TAB: {html_path}")
    print(f"   🎧 오디오 비교 플레이어 포함")
    if pod_go_preset:
        print(f"   🎛️ POD Go 프리셋 추천 포함")

    # ASCII TAB 텍스트
    txt_path = output_dir / "tab" / f"{Path(audio_path).stem}_tab.txt"
    ascii_tab = generator.to_ascii(tab_notes, chords=chords, lyrics=lyrics)
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(f"# {title}\n")
        f.write(f"# Tempo: {tempo} BPM\n")
        f.write(f"# Generated by Guitar Worship Assistant\n\n")
        f.write(ascii_tab)
    print(f"   ASCII TAB: {txt_path}")

    # Guitar Pro (옵션)
    try:
        gp5_path = output_dir / "tab" / f"{Path(audio_path).stem}.gp5"
        generator.to_guitar_pro(tab_notes, gp5_path)
        print(f"   Guitar Pro: {gp5_path}")
    except ImportError:
        pass

    results['html_path'] = html_path
    results['txt_path'] = txt_path

    # === Summary ===
    total_time = time.time() - total_start

    print("\n" + "=" * 70)
    print("✅ 파이프라인 완료!")
    print("=" * 70)
    print(f"   제목: {title}")
    print(f"   총 소요시간: {total_time:.1f}초 ({total_time/60:.1f}분)")
    print(f"   노트: {len(tab_notes)}개")
    print(f"   코드: {len(chords) if chords else 0}개")
    print(f"   자막: {len(lyrics) if lyrics else 0}개")
    print(f"\n📁 출력 디렉토리: {output_dir}")
    print(f"\n🎸 TAB 악보 열기:")
    print(f"   open {html_path}")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Guitar Worship Assistant - 전체 파이프라인 v2.1",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
예제:
  python scripts/full_pipeline.py --url "https://youtube.com/watch?v=..."
  python scripts/full_pipeline.py --url "..." --transpose -2 --auto-capo
  python scripts/full_pipeline.py --url "..." --capo 2 --no-sections

에러 코드:
  1: 잘못된 YouTube URL
  2: 영상 접근 불가
  3: 네트워크 오류
  4: 메모리 부족
  5: 처리 오류
        """
    )

    parser.add_argument(
        '--url', '-u',
        required=True,
        help='YouTube URL'
    )

    parser.add_argument(
        '--output', '-o',
        default='./outputs',
        help='출력 디렉토리 (기본: ./outputs)'
    )

    parser.add_argument(
        '--title', '-t',
        help='악보 제목 (기본: YouTube 제목)'
    )

    parser.add_argument(
        '--capo', '-c',
        type=int,
        default=0,
        help='카포 위치 (기본: 0)'
    )

    parser.add_argument(
        '--transpose', '-T',
        type=int,
        default=0,
        help='트랜스포즈 반음 수 (예: -2, +3)'
    )

    parser.add_argument(
        '--auto-capo',
        action='store_true',
        help='자동 카포 추천 사용'
    )

    parser.add_argument(
        '--no-sections',
        action='store_true',
        help='섹션 분석 건너뛰기'
    )

    parser.add_argument(
        '--no-techniques',
        action='store_true',
        help='테크닉 감지 건너뛰기'
    )

    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='상세 로그 출력'
    )

    args = parser.parse_args()

    setup_logging(args.verbose)

    try:
        run_full_pipeline(
            youtube_url=args.url,
            output_dir=Path(args.output),
            title=args.title,
            capo=args.capo,
            transpose=args.transpose,
            detect_sections=not args.no_sections,
            detect_techniques=not args.no_techniques,
            auto_capo=args.auto_capo
        )
    except InvalidURLError:
        sys.exit(1)
    except VideoUnavailableError:
        sys.exit(2)
    except (NetworkError, RateLimitError):
        sys.exit(3)
    except OutOfMemoryError:
        sys.exit(4)
    except GuitarWorshipError as e:
        print(f"\n❌ 처리 실패: {e}")
        if args.verbose:
            traceback.print_exc()
        sys.exit(5)
    except KeyboardInterrupt:
        print("\n\n⚠️ 사용자에 의해 중단됨")
        sys.exit(130)
    except Exception as e:
        print(f"\n❌ 예상치 못한 오류: {e}")
        if args.verbose:
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
