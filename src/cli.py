#!/usr/bin/env python3
"""
Guitar Worship Assistant - CLI Interface

Usage:
    gwa analyze <youtube_url>           - 전체 파이프라인 실행
    gwa tab <audio_file>                - TAB 생성만
    gwa tone <audio_file>               - 톤 분석만
    gwa preset <audio_file>             - POD Go 프리셋 추천
    gwa preset --style markers          - 스타일별 프리셋 생성
    gwa chords <audio_file>             - 코드 분석
"""

import click
import logging
import sys
import time
from pathlib import Path
from typing import Optional

# 로깅 설정
def setup_logging(verbose: bool = False):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
        datefmt='%H:%M:%S'
    )

logger = logging.getLogger(__name__)


@click.group()
@click.version_option(version='1.0.0', prog_name='Guitar Worship Assistant')
@click.option('-v', '--verbose', is_flag=True, help='자세한 출력')
@click.pass_context
def cli(ctx, verbose):
    """🎸 Guitar Worship Assistant - 한국 CCM 예배 기타리스트를 위한 TAB/프리셋 도구"""
    ctx.ensure_object(dict)
    ctx.obj['verbose'] = verbose
    setup_logging(verbose)


# ============================================================
# analyze - 전체 파이프라인
# ============================================================
@cli.command()
@click.argument('source')
@click.option('-o', '--output', default='./outputs', help='출력 디렉토리')
@click.option('--skip-separation', is_flag=True, help='소스 분리 스킵 (이미 기타 트랙인 경우)')
@click.option('--capo', default=0, type=int, help='카포 위치')
@click.option('--style', default=None, help='강제 스타일 지정 (markers, anointing, etc.)')
@click.pass_context
def analyze(ctx, source, output, skip_separation, capo, style):
    """
    전체 파이프라인 실행: YouTube URL 또는 로컬 파일 분석

    Examples:
        gwa analyze "https://youtube.com/watch?v=..."
        gwa analyze ./my_song.wav --skip-separation
        gwa analyze ./song.mp3 -o ./my_output --capo 2
    """
    from .audio_extractor import AudioExtractor
    from .source_separator import SourceSeparator
    from .pitch_tracker import PitchTracker
    from .tab_generator import TabGenerator
    from .chord_detector import ChordDetector
    from .tone_analyzer import ToneAnalyzer
    from .preset_matcher import PresetMatcher
    from .sheet_renderer import SheetRenderer

    output_dir = Path(output)
    output_dir.mkdir(parents=True, exist_ok=True)

    total_start = time.time()
    is_url = source.startswith('http')

    click.echo(click.style('\n🎸 Guitar Worship Assistant', fg='cyan', bold=True))
    click.echo(click.style('=' * 50, fg='cyan'))

    # Step 1: Audio Extraction
    click.echo(click.style('\n[1/6] 오디오 추출 중...', fg='yellow'))
    extractor = AudioExtractor(output_dir=output_dir / 'audio')

    if is_url:
        audio_path, metadata = extractor.extract(source, output_name='original')
        click.echo(f"  📹 Title: {metadata.get('title', 'Unknown')}")
        click.echo(f"  ⏱️  Duration: {metadata.get('duration', 'Unknown')}s")
    else:
        audio_path = extractor.extract_from_file(Path(source))
        metadata = {'title': Path(source).stem}

    click.echo(f"  ✅ {audio_path}")

    # Step 2: Source Separation
    if not skip_separation:
        click.echo(click.style('\n[2/6] 기타 트랙 분리 중 (Demucs)...', fg='yellow'))
        separator = SourceSeparator(
            model='htdemucs_6s',
            output_dir=output_dir / 'audio' / 'separated'
        )
        start = time.time()
        guitar_path = separator.get_guitar(audio_path)
        click.echo(f"  ⏱️  {time.time() - start:.1f}s")
        click.echo(f"  ✅ {guitar_path}")
    else:
        guitar_path = audio_path
        click.echo(click.style('\n[2/6] 소스 분리 스킵', fg='blue'))

    # Step 3: Pitch Tracking
    click.echo(click.style('\n[3/6] MIDI 변환 중 (GAPS 모델)...', fg='yellow'))
    tracker = PitchTracker(instrument='guitar')
    midi_path = output_dir / 'midi' / 'transcription.mid'
    midi_path.parent.mkdir(parents=True, exist_ok=True)

    start = time.time()
    try:
        tracker.transcribe(guitar_path, midi_path)
    except Exception as e:
        click.echo(click.style(f"  ⚠️  GAPS 실패: {e}", fg='red'))
        click.echo("  🔄 basic-pitch fallback 사용...")
        from .pitch_tracker import BasicPitchTracker
        BasicPitchTracker().transcribe(guitar_path, midi_path)

    click.echo(f"  ⏱️  {time.time() - start:.1f}s")
    click.echo(f"  ✅ {midi_path}")

    # Step 4: TAB Generation
    click.echo(click.style('\n[4/6] TAB 악보 생성 중...', fg='yellow'))
    generator = TabGenerator(capo=capo)
    tab_notes = generator.generate(midi_path)

    tab_dir = output_dir / 'tab'
    tab_dir.mkdir(parents=True, exist_ok=True)

    # ASCII TAB
    ascii_tab = generator.to_ascii(tab_notes, beats_per_line=8)
    tab_txt_path = tab_dir / 'original_tab.txt'
    with open(tab_txt_path, 'w') as f:
        f.write(ascii_tab)

    # Guitar Pro
    gp5_path = tab_dir / 'original.gp5'
    try:
        generator.to_guitar_pro(tab_notes, gp5_path)
        click.echo(f"  ✅ Guitar Pro: {gp5_path}")
    except Exception as e:
        click.echo(click.style(f"  ⚠️  GP5 생성 실패: {e}", fg='red'))

    click.echo(f"  ✅ ASCII TAB: {tab_txt_path}")
    click.echo(f"  📝 노트 수: {len(tab_notes)}")

    # Step 5: Tone Analysis & Chord Detection
    click.echo(click.style('\n[5/6] 톤 분석 및 코드 인식 중...', fg='yellow'))

    analyzer = ToneAnalyzer()
    profile = analyzer.analyze(guitar_path)

    if style:
        profile.style_estimate = style
        profile.confidence = 1.0

    click.echo(f"  🎛️  Gain: {profile.gain_category}")
    click.echo(f"  🎚️  EQ: {profile.eq_category}")
    click.echo(f"  🎵 Style: {profile.style_estimate} ({profile.confidence:.0%})")
    click.echo(f"  🔊 Reverb: {'✓' if profile.has_reverb else '✗'} ({profile.reverb_intensity:.0%})")
    click.echo(f"  🔁 Delay: {'✓' if profile.has_delay else '✗'}")

    # Chord Detection
    try:
        chord_detector = ChordDetector()
        chords = chord_detector.detect(guitar_path)
        click.echo(f"  🎹 코드: {len(chords)}개 감지")

        # LAB 파일 저장
        lab_path = output_dir / 'chords.lab'
        chord_detector.save_lab(chords, lab_path)
    except Exception as e:
        click.echo(click.style(f"  ⚠️  코드 인식 실패: {e}", fg='red'))
        chords = []

    # Step 6: Preset Generation
    click.echo(click.style('\n[6/6] POD Go 프리셋 생성 중...', fg='yellow'))
    matcher = PresetMatcher()
    preset = matcher.match(profile)

    # 텍스트 가이드
    preset_txt = output_dir / 'pod_go_preset.txt'
    with open(preset_txt, 'w') as f:
        f.write(matcher.to_text(preset))

    # HLX 파일
    hlx_path = output_dir / f'{preset.name}.hlx'
    matcher.to_hlx(preset, hlx_path)

    click.echo(f"  ✅ Text: {preset_txt}")
    click.echo(f"  ✅ HLX: {hlx_path}")

    # HTML Sheet (with chords)
    click.echo(click.style('\n[Bonus] HTML 악보 렌더링...', fg='blue'))
    renderer = SheetRenderer(tempo=int(profile.bpm))
    html_path = tab_dir / 'original_tab.html'
    renderer.render_html(
        tab_notes=tab_notes,
        output_path=html_path,
        title=metadata.get('title', 'Guitar TAB'),
        chords=chords if chords else None
    )
    click.echo(f"  ✅ HTML: {html_path}")

    # Summary
    total_time = time.time() - total_start

    click.echo(click.style('\n' + '=' * 50, fg='green'))
    click.echo(click.style('✅ 완료!', fg='green', bold=True))
    click.echo(click.style('=' * 50, fg='green'))
    click.echo(f"  ⏱️  총 소요 시간: {total_time:.1f}s")
    click.echo(f"  📁 출력 디렉토리: {output_dir}")
    click.echo(f"  🎸 추천 스타일: {preset.style.upper()}")
    click.echo(f"  🔊 추천 앰프: {preset.amp_model}")


# ============================================================
# tab - TAB 생성만
# ============================================================
@cli.command()
@click.argument('audio_file', type=click.Path(exists=True))
@click.option('-o', '--output', default=None, help='출력 디렉토리')
@click.option('--capo', default=0, type=int, help='카포 위치')
@click.option('--format', 'fmt', type=click.Choice(['ascii', 'gp5', 'html', 'all']), default='all')
@click.pass_context
def tab(ctx, audio_file, output, capo, fmt):
    """
    오디오 파일에서 TAB 악보 생성

    Examples:
        gwa tab guitar.wav
        gwa tab song.mp3 --capo 2 --format gp5
    """
    from .pitch_tracker import PitchTracker
    from .tab_generator import TabGenerator
    from .sheet_renderer import SheetRenderer
    from .bpm_detector import BPMDetector

    audio_path = Path(audio_file)
    output_dir = Path(output) if output else audio_path.parent / f'{audio_path.stem}_tab'
    output_dir.mkdir(parents=True, exist_ok=True)

    click.echo(click.style(f'\n🎸 TAB 생성: {audio_path.name}', fg='cyan', bold=True))

    # BPM Detection
    bpm_detector = BPMDetector()
    bpm_result = bpm_detector.detect(audio_path)
    click.echo(f"  🎵 BPM: {bpm_result.bpm}")

    # MIDI 변환
    click.echo('  📝 MIDI 변환 중...')
    tracker = PitchTracker(instrument='guitar')
    midi_path = output_dir / 'transcription.mid'
    tracker.transcribe(audio_path, midi_path)

    # TAB 생성
    click.echo('  🎼 TAB 생성 중...')
    generator = TabGenerator(capo=capo, tempo=int(bpm_result.bpm))
    tab_notes = generator.generate(midi_path)

    click.echo(f"  ✅ 노트 수: {len(tab_notes)}")

    # 출력
    if fmt in ['ascii', 'all']:
        ascii_tab = generator.to_ascii(tab_notes)
        txt_path = output_dir / 'tab.txt'
        with open(txt_path, 'w') as f:
            f.write(ascii_tab)
        click.echo(f"  📄 ASCII: {txt_path}")

    if fmt in ['gp5', 'all']:
        try:
            gp5_path = output_dir / 'tab.gp5'
            generator.to_guitar_pro(tab_notes, gp5_path)
            click.echo(f"  🎸 GP5: {gp5_path}")
        except Exception as e:
            click.echo(click.style(f"  ⚠️  GP5 실패: {e}", fg='red'))

    if fmt in ['html', 'all']:
        renderer = SheetRenderer(tempo=int(bpm_result.bpm))
        html_path = output_dir / 'tab.html'
        renderer.render_html(tab_notes, html_path, title=audio_path.stem)
        click.echo(f"  🌐 HTML: {html_path}")

    click.echo(click.style('\n✅ TAB 생성 완료!', fg='green'))


# ============================================================
# tone - 톤 분석
# ============================================================
@cli.command()
@click.argument('audio_file', type=click.Path(exists=True))
@click.option('--json', 'as_json', is_flag=True, help='JSON 형식으로 출력')
@click.pass_context
def tone(ctx, audio_file, as_json):
    """
    오디오 파일의 톤 특성 분석

    Examples:
        gwa tone guitar.wav
        gwa tone song.mp3 --json
    """
    import json
    from .tone_analyzer import ToneAnalyzer

    audio_path = Path(audio_file)

    click.echo(click.style(f'\n🎛️ 톤 분석: {audio_path.name}', fg='cyan', bold=True))

    analyzer = ToneAnalyzer()
    profile = analyzer.analyze(audio_path)

    if as_json:
        click.echo(json.dumps(profile.to_dict(), indent=2, ensure_ascii=False))
    else:
        click.echo(click.style('\n📊 기본 분석', fg='yellow'))
        click.echo(f"  Gain: {profile.gain_category}")
        click.echo(f"  EQ: {profile.eq_category}")
        click.echo(f"  BPM: {profile.bpm:.0f}")

        click.echo(click.style('\n🔊 공간계 이펙트', fg='yellow'))
        click.echo(f"  Reverb: {'✓' if profile.has_reverb else '✗'} "
                  f"({profile.reverb_type}, {profile.reverb_intensity:.0%})")
        click.echo(f"  Delay: {'✓' if profile.has_delay else '✗'}"
                  + (f" ({profile.delay_time_ms:.0f}ms)" if profile.delay_time_ms else ''))

        click.echo(click.style('\n🎛️ 이펙트 체인', fg='yellow'))
        click.echo(f"  Chorus: {'✓' if profile.effects.has_chorus else '✗'}")
        click.echo(f"  Compression: {'✓' if profile.effects.has_compression else '✗'}")
        click.echo(f"  Tremolo: {'✓' if profile.effects.has_tremolo else '✗'}")
        click.echo(f"  Overdrive: {profile.effects.overdrive_amount:.0%}")

        click.echo(click.style('\n🎵 스타일 추정', fg='yellow'))
        click.echo(f"  {profile.style_estimate.upper()} (신뢰도: {profile.confidence:.0%})")

        click.echo(click.style('\n📈 상세 수치', fg='blue'))
        click.echo(f"  RMS: {profile.rms_db:.1f} dB")
        click.echo(f"  Spectral Centroid: {profile.spectral_centroid_hz:.0f} Hz")
        click.echo(f"  Spectral Flux: {profile.spectral_flux:.3f}")
        click.echo(f"  Harmonic Ratio: {profile.harmonic_ratio:.2f}")


# ============================================================
# preset - POD Go 프리셋 생성
# ============================================================
@cli.command()
@click.argument('audio_file', type=click.Path(exists=True), required=False)
@click.option('--style', type=click.Choice([
    'hillsong', 'bethel', 'traditional', 'modern',
    'markers', 'anointing', 'welove', 'ywam', 'teamlook', 'iworship', 'gcn'
]), help='스타일 지정 (파일 없이 프리셋 생성)')
@click.option('-o', '--output', default='.', help='출력 디렉토리')
@click.option('--hlx', is_flag=True, help='HLX 파일도 생성')
@click.pass_context
def preset(ctx, audio_file, style, output, hlx):
    """
    POD Go 프리셋 생성

    Examples:
        gwa preset guitar.wav --hlx
        gwa preset --style markers -o ./presets
        gwa preset --style hillsong --hlx
    """
    from .preset_matcher import PresetMatcher

    output_dir = Path(output)
    output_dir.mkdir(parents=True, exist_ok=True)
    matcher = PresetMatcher()

    if audio_file:
        # 오디오 분석 후 프리셋 생성
        from .tone_analyzer import ToneAnalyzer

        audio_path = Path(audio_file)
        click.echo(click.style(f'\n🎸 프리셋 생성: {audio_path.name}', fg='cyan', bold=True))

        analyzer = ToneAnalyzer()
        profile = analyzer.analyze(audio_path)

        if style:
            profile.style_estimate = style
            profile.confidence = 1.0

        preset_obj = matcher.match(profile)

        # 출력
        click.echo(matcher.to_text(preset_obj))

        # 파일 저장
        txt_path = output_dir / f'{preset_obj.name}.txt'
        with open(txt_path, 'w') as f:
            f.write(matcher.to_text(preset_obj))
        click.echo(f"\n📄 Text: {txt_path}")

        if hlx:
            hlx_path = output_dir / f'{preset_obj.name}.hlx'
            matcher.to_hlx(preset_obj, hlx_path)
            click.echo(f"📦 HLX: {hlx_path}")

    elif style:
        # 스타일만 지정하여 프리셋 생성
        click.echo(click.style(f'\n🎸 {style.upper()} 스타일 프리셋 생성', fg='cyan', bold=True))

        presets = matcher.get_style_presets(style)

        for preset_obj in presets:
            click.echo(f"\n--- {preset_obj.name} ---")

            txt_path = output_dir / f'{preset_obj.name}.txt'
            with open(txt_path, 'w') as f:
                f.write(matcher.to_text(preset_obj))
            click.echo(f"  📄 {txt_path}")

            if hlx:
                hlx_path = output_dir / f'{preset_obj.name}.hlx'
                matcher.to_hlx(preset_obj, hlx_path)
                click.echo(f"  📦 {hlx_path}")

        click.echo(click.style(f'\n✅ {len(presets)}개 프리셋 생성 완료!', fg='green'))

    else:
        click.echo(click.style('오디오 파일 또는 --style 옵션을 지정해주세요.', fg='red'))
        raise click.Abort()


# ============================================================
# chords - 코드 분석
# ============================================================
@cli.command()
@click.argument('audio_file', type=click.Path(exists=True))
@click.option('-o', '--output', default=None, help='출력 LAB 파일')
@click.option('--large-voca', is_flag=True, help='170개 대어휘 코드 사용')
@click.pass_context
def chords(ctx, audio_file, output, large_voca):
    """
    오디오 파일에서 코드 분석

    Examples:
        gwa chords song.wav
        gwa chords song.mp3 -o chords.lab --large-voca
    """
    from .chord_detector import ChordDetector

    audio_path = Path(audio_file)

    click.echo(click.style(f'\n🎹 코드 분석: {audio_path.name}', fg='cyan', bold=True))

    detector = ChordDetector(large_voca=large_voca)
    chord_events = detector.detect(audio_path)

    click.echo(f"\n  감지된 코드: {len(chord_events)}개")
    click.echo(click.style('\n--- 코드 진행 ---', fg='yellow'))

    # 처음 20개만 표시
    for i, chord in enumerate(chord_events[:20]):
        click.echo(f"  {chord.start_time:6.2f}s - {chord.end_time:6.2f}s: "
                  f"{chord.display_name:6s} ({chord.duration:.2f}s)")

    if len(chord_events) > 20:
        click.echo(f"  ... ({len(chord_events) - 20}개 더)")

    # LAB 파일 저장
    if output:
        output_path = Path(output)
    else:
        output_path = audio_path.with_suffix('.lab')

    detector.save_lab(chord_events, output_path)
    click.echo(f"\n📄 LAB 파일: {output_path}")

    # 가장 많이 나온 코드 통계
    from collections import Counter
    chord_counts = Counter(c.display_name for c in chord_events if c.chord_name != 'N')

    click.echo(click.style('\n--- 코드 통계 (Top 10) ---', fg='yellow'))
    for chord_name, count in chord_counts.most_common(10):
        click.echo(f"  {chord_name:6s}: {count}회")


# ============================================================
# benchmark - 벤치마크 실행
# ============================================================
@cli.command()
@click.option('--test-dir', default=None, help='테스트 오디오 디렉토리')
@click.option('-o', '--output', default='./benchmark_results.json', help='결과 JSON 파일')
@click.pass_context
def benchmark(ctx, test_dir, output):
    """
    톤 분석 벤치마크 실행

    Examples:
        gwa benchmark --test-dir ./test_audio
    """
    from .evaluator import ToneEvaluator
    import json

    click.echo(click.style('\n📊 벤치마크 실행', fg='cyan', bold=True))

    evaluator = ToneEvaluator()

    if test_dir:
        test_path = Path(test_dir)
        audio_files = list(test_path.glob('*.wav')) + list(test_path.glob('*.mp3'))

        click.echo(f"  테스트 파일: {len(audio_files)}개")

        results = evaluator.evaluate_batch(audio_files)
    else:
        click.echo("  기본 테스트 세트 사용")
        results = evaluator.run_default_benchmark()

    # 결과 저장
    output_path = Path(output)
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)

    click.echo(f"\n📄 결과: {output_path}")
    click.echo(click.style('\n--- 결과 요약 ---', fg='yellow'))

    for key, value in results.items():
        if isinstance(value, float):
            click.echo(f"  {key}: {value:.1f}%")
        else:
            click.echo(f"  {key}: {value}")


# ============================================================
# styles - 지원하는 스타일 목록
# ============================================================
@cli.command()
def styles():
    """지원하는 예배 스타일 목록"""
    from .preset_matcher import PresetMatcher

    matcher = PresetMatcher()

    click.echo(click.style('\n🎸 지원하는 예배 스타일', fg='cyan', bold=True))
    click.echo(click.style('=' * 60, fg='cyan'))

    # 해외 스타일
    click.echo(click.style('\n🌏 해외 사역단체', fg='yellow'))
    for style in ['hillsong', 'bethel', 'traditional', 'modern']:
        template = matcher.STYLE_TEMPLATES.get(style, {})
        desc = template.get('description', '')
        click.echo(f"  • {style:12s} - {desc}")

    # 한국 스타일
    click.echo(click.style('\n🇰🇷 한국 사역단체', fg='yellow'))
    for style in ['markers', 'anointing', 'welove', 'ywam', 'teamlook', 'iworship', 'gcn', 'ccd']:
        template = matcher.STYLE_TEMPLATES.get(style, {})
        desc = template.get('description', '')
        songs = template.get('signature_songs', [])
        click.echo(f"  • {style:12s} - {desc}")
        if songs:
            click.echo(f"    대표곡: {', '.join(songs[:2])}")


# ============================================================
# Entry point
# ============================================================
def main():
    cli(obj={})


if __name__ == '__main__':
    main()
