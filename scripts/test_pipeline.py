#!/usr/bin/env python3
"""
Guitar Worship Assistant - 전체 파이프라인 테스트

Usage:
    python scripts/test_pipeline.py --url "https://youtube.com/watch?v=..."
    python scripts/test_pipeline.py --file input.wav
"""

import argparse
import logging
from pathlib import Path
import sys
import time

# 상위 디렉토리를 path에 추가
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.audio_extractor import AudioExtractor
from src.source_separator import SourceSeparator
from src.pitch_tracker import PitchTracker
from src.tab_generator import TabGenerator
from src.tone_analyzer import ToneAnalyzer
from src.preset_matcher import PresetMatcher


def setup_logging(verbose: bool = False):
    """로깅 설정"""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
        datefmt='%H:%M:%S'
    )


def run_pipeline(
    input_source: str,
    output_dir: Path,
    is_url: bool = True,
    skip_separation: bool = False,
    capo: int = 0
):
    """
    전체 파이프라인 실행
    
    Args:
        input_source: YouTube URL 또는 로컬 파일 경로
        output_dir: 출력 디렉토리
        is_url: True면 YouTube URL, False면 로컬 파일
        skip_separation: True면 분리 단계 스킵 (이미 기타 트랙인 경우)
        capo: 카포 위치
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    total_start = time.time()
    
    # === Step 1: Audio Extraction ===
    print("\n" + "="*60)
    print("STEP 1: Audio Extraction")
    print("="*60)
    
    extractor = AudioExtractor(output_dir=output_dir)
    
    if is_url:
        audio_path, metadata = extractor.extract(input_source, output_name="original")
        print(f"  Title: {metadata.get('title', 'Unknown')}")
        print(f"  Duration: {metadata.get('duration', 'Unknown')}s")
    else:
        audio_path = extractor.extract_from_file(Path(input_source))
        
    print(f"  Output: {audio_path}")
    
    # === Step 2: Source Separation ===
    if not skip_separation:
        print("\n" + "="*60)
        print("STEP 2: Source Separation (Demucs)")
        print("="*60)
        
        separator = SourceSeparator(
            model="htdemucs_6s",
            output_dir=output_dir / "separated"
        )
        
        start = time.time()
        guitar_path = separator.get_guitar(audio_path)
        print(f"  Time: {time.time() - start:.1f}s")
        print(f"  Guitar track: {guitar_path}")
    else:
        guitar_path = audio_path
        print("\n[Skipping separation - using input as guitar track]")
        
    # === Step 3: Pitch Tracking (MIDI) ===
    print("\n" + "="*60)
    print("STEP 3: Pitch Tracking (GAPS Model)")
    print("="*60)
    
    tracker = PitchTracker(instrument="guitar")
    midi_path = output_dir / "transcription.mid"
    
    start = time.time()
    try:
        tracker.transcribe(guitar_path, midi_path)
        print(f"  Time: {time.time() - start:.1f}s")
        print(f"  MIDI: {midi_path}")
    except Exception as e:
        print(f"  Error: {e}")
        print("  Trying basic-pitch fallback...")
        from src.pitch_tracker import BasicPitchTracker
        fallback = BasicPitchTracker()
        fallback.transcribe(guitar_path, midi_path)
        print(f"  MIDI (fallback): {midi_path}")
        
    # === Step 4: TAB Generation ===
    print("\n" + "="*60)
    print("STEP 4: TAB Generation")
    print("="*60)
    
    generator = TabGenerator(capo=capo)
    
    start = time.time()
    tab_notes = generator.generate(midi_path)
    print(f"  Notes: {len(tab_notes)}")
    print(f"  Time: {time.time() - start:.1f}s")
    
    # ASCII TAB 출력
    print("\n--- ASCII TAB (Preview) ---")
    ascii_tab = generator.to_ascii(tab_notes, beats_per_line=8)
    print(ascii_tab[:1000] + "..." if len(ascii_tab) > 1000 else ascii_tab)
    
    # Guitar Pro 저장
    gp5_path = output_dir / "tab.gp5"
    try:
        generator.to_guitar_pro(tab_notes, gp5_path)
        print(f"\n  Guitar Pro: {gp5_path}")
    except ImportError:
        print("\n  [pyguitarpro not installed, skipping .gp5]")
        
    # MusicXML 저장
    xml_path = output_dir / "tab.xml"
    try:
        generator.to_musicxml(tab_notes, xml_path)
        print(f"  MusicXML: {xml_path}")
    except Exception as e:
        print(f"  [MusicXML error: {e}]")
        
    # === Step 5: Tone Analysis ===
    print("\n" + "="*60)
    print("STEP 5: Tone Analysis")
    print("="*60)
    
    analyzer = ToneAnalyzer()
    profile = analyzer.analyze(guitar_path)
    
    print(f"  Gain: {profile.gain_category}")
    print(f"  EQ: {profile.eq_category}")
    print(f"  Reverb: {profile.has_reverb} (intensity: {profile.reverb_intensity:.2f})")
    print(f"  Delay: {profile.has_delay}")
    print(f"  BPM: {profile.bpm:.0f}")
    
    # === Step 6: POD Go Preset ===
    print("\n" + "="*60)
    print("STEP 6: POD Go Preset Recommendation")
    print("="*60)
    
    matcher = PresetMatcher()
    preset = matcher.match(profile)
    preset_text = matcher.to_text(preset)
    
    print(preset_text)
    
    # 프리셋 텍스트 저장
    preset_path = output_dir / "pod_go_preset.txt"
    with open(preset_path, 'w') as f:
        f.write(preset_text)
    print(f"\n  Preset saved: {preset_path}")
    
    # === Summary ===
    total_time = time.time() - total_start
    
    print("\n" + "="*60)
    print("PIPELINE COMPLETE")
    print("="*60)
    print(f"  Total time: {total_time:.1f}s")
    print(f"  Output directory: {output_dir}")
    print(f"\n  Files:")
    for f in output_dir.glob("*"):
        if f.is_file():
            print(f"    - {f.name}")
            
    return {
        'audio_path': audio_path,
        'guitar_path': guitar_path,
        'midi_path': midi_path,
        'tab_notes': tab_notes,
        'profile': profile,
        'preset': preset
    }


def main():
    parser = argparse.ArgumentParser(
        description="Guitar Worship Assistant - Full Pipeline Test"
    )
    
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        '--url', '-u',
        help='YouTube URL'
    )
    input_group.add_argument(
        '--file', '-f',
        help='Local audio file'
    )
    
    parser.add_argument(
        '--output', '-o',
        default='./outputs',
        help='Output directory (default: ./outputs)'
    )
    
    parser.add_argument(
        '--skip-separation', '-s',
        action='store_true',
        help='Skip source separation (input is already guitar track)'
    )
    
    parser.add_argument(
        '--capo', '-c',
        type=int,
        default=0,
        help='Capo position (default: 0)'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Verbose output'
    )
    
    args = parser.parse_args()
    
    setup_logging(args.verbose)
    
    if args.url:
        run_pipeline(
            args.url,
            Path(args.output),
            is_url=True,
            skip_separation=args.skip_separation,
            capo=args.capo
        )
    else:
        run_pipeline(
            args.file,
            Path(args.output),
            is_url=False,
            skip_separation=args.skip_separation,
            capo=args.capo
        )


if __name__ == "__main__":
    main()
