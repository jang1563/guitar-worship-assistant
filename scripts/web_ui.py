#!/usr/bin/env python3
"""
Guitar Worship Assistant - Gradio Web UI

예배 기타리스트를 위한 웹 인터페이스
YouTube URL 입력 → TAB 악보 + 코드 + 톤 분석

Usage:
    python scripts/web_ui.py
    # 브라우저에서 http://localhost:7860 접속
"""

import sys
from pathlib import Path
import logging
import tempfile
import shutil

# 상위 디렉토리 추가
sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def process_youtube(
    url: str,
    capo: int = 0,
    transpose: int = 0,
    detect_sections: bool = True,
    progress=None
):
    """YouTube URL 처리 파이프라인"""
    from src.audio_extractor import AudioExtractor
    from src.source_separator import SourceSeparator
    from src.pitch_tracker import PitchTracker
    from src.tab_generator import TabGenerator
    from src.chord_detector import ChordDetector
    from src.bpm_detector import BPMDetector
    from src.lyrics_loader import get_youtube_captions

    results = {}
    output_dir = Path(tempfile.mkdtemp())

    try:
        # Step 1: 오디오 추출
        if progress:
            progress(0.1, desc="YouTube 오디오 추출 중...")

        extractor = AudioExtractor(output_dir=output_dir / "audio")
        audio_path, metadata = extractor.extract(url, output_name="original")
        title = metadata.get('title', 'Unknown')
        results['title'] = title
        results['duration'] = metadata.get('duration', 0)

        # Step 2: 기타 분리
        if progress:
            progress(0.25, desc="기타 트랙 분리 중 (Demucs)...")

        separator = SourceSeparator(
            model="htdemucs_6s",
            output_dir=output_dir / "separated"
        )
        guitar_path = separator.get_guitar(audio_path)
        results['guitar_path'] = str(guitar_path)

        # Step 3: BPM 감지
        if progress:
            progress(0.35, desc="BPM 감지 중...")

        bpm_detector = BPMDetector()
        bpm_result = bpm_detector.detect(guitar_path)
        tempo = round(bpm_result.bpm)
        results['tempo'] = tempo
        results['time_signature'] = f"{bpm_result.time_signature[0]}/{bpm_result.time_signature[1]}"

        # Step 4: MIDI 변환
        if progress:
            progress(0.45, desc="MIDI 변환 중 (GAPS 모델)...")

        tracker = PitchTracker(instrument="guitar")
        midi_path = output_dir / "transcription.mid"
        tracker.transcribe(guitar_path, midi_path)

        # Step 5: 코드 인식
        if progress:
            progress(0.6, desc="코드 인식 중 (BTC 모델)...")

        chords = None
        try:
            detector = ChordDetector(large_voca=False)
            chords = detector.detect(guitar_path)
            results['chord_count'] = len(chords)
        except Exception as e:
            logger.warning(f"Chord detection failed: {e}")
            results['chord_count'] = 0

        # Step 6: 섹션 감지
        sections = None
        if detect_sections:
            if progress:
                progress(0.7, desc="곡 구조 분석 중...")
            try:
                from src.section_detector import SectionDetector
                section_detector = SectionDetector()
                sections = section_detector.detect(guitar_path)
                results['sections'] = [
                    {'label': s.label, 'start': s.start_time, 'end': s.end_time}
                    for s in sections
                ]
            except Exception as e:
                logger.warning(f"Section detection failed: {e}")

        # Step 7: 가사 추출
        if progress:
            progress(0.75, desc="자막 추출 중...")

        lyrics = None
        try:
            lyrics = get_youtube_captions(url, lang='ko')
            results['lyrics_count'] = len(lyrics) if lyrics else 0
        except Exception as e:
            logger.warning(f"Lyrics extraction failed: {e}")
            results['lyrics_count'] = 0

        # Step 8: TAB 생성
        if progress:
            progress(0.85, desc="TAB 악보 생성 중...")

        generator = TabGenerator(capo=capo, tempo=tempo, transpose=transpose)
        tab_notes = generator.generate(midi_path)
        results['note_count'] = len(tab_notes)

        # 카포 추천
        if chords:
            capo_suggestion = generator.suggest_capo(chords)
            results['capo_suggestion'] = capo_suggestion

            # 코드 트랜스포즈
            if transpose != 0:
                chords = generator.transpose_chords(chords, transpose)

        # Step 8.5: 톤 분석 및 POD Go 프리셋
        pod_go_preset = None
        tone_profile = None
        if progress:
            progress(0.9, desc="톤 분석 중...")

        try:
            from src.tone_analyzer import ToneAnalyzer
            from src.preset_matcher import PresetMatcher

            tone_analyzer = ToneAnalyzer()
            tone_profile = tone_analyzer.analyze(guitar_path)

            matcher = PresetMatcher()
            pod_go_preset = matcher.match(tone_profile)

            results['tone'] = {
                'gain': tone_profile.gain_category,
                'eq': tone_profile.eq_category,
                'reverb': tone_profile.has_reverb,
                'delay': tone_profile.has_delay
            }
            results['pod_go'] = {
                'amp': pod_go_preset.amp_model,
                'cab': pod_go_preset.cab_model,
                'drive': pod_go_preset.drive,
                'reverb': pod_go_preset.reverb_type,
                'delay': pod_go_preset.delay_type
            }
        except Exception as e:
            logger.warning(f"Tone analysis failed: {e}")

        # HTML 생성 (오디오 비교 플레이어 + POD Go 포함)
        html_path = output_dir / "tab.html"
        audio_paths = {
            'original': audio_path,
            'guitar': guitar_path
        }
        generator.to_html(
            tab_notes,
            html_path,
            title=title,
            chords=chords,
            lyrics=lyrics,
            sections=sections,
            audio_paths=audio_paths,
            pod_go_preset=pod_go_preset
        )

        # ASCII TAB 생성
        ascii_tab = generator.to_ascii(tab_notes, chords=chords, lyrics=lyrics)
        results['ascii_tab'] = ascii_tab

        # HTML 읽기
        with open(html_path, 'r', encoding='utf-8') as f:
            results['html'] = f.read()

        # 섹션 구조 텍스트
        if sections:
            from src.section_detector import SectionDetector
            section_detector = SectionDetector()
            results['structure'] = section_detector.format_structure(sections)

        if progress:
            progress(1.0, desc="완료!")

        return results

    except Exception as e:
        logger.error(f"Pipeline error: {e}")
        import traceback
        traceback.print_exc()
        return {'error': str(e)}

    finally:
        # 임시 폴더 정리 (옵션)
        # shutil.rmtree(output_dir, ignore_errors=True)
        pass


def create_ui():
    """Gradio UI 생성"""
    try:
        import gradio as gr
    except ImportError:
        print("Gradio not installed. Run: pip install gradio")
        sys.exit(1)

    with gr.Blocks(
        title="Guitar Worship Assistant",
        theme=gr.themes.Soft(),
        css="""
        .tab-output { font-family: 'JetBrains Mono', 'Courier New', monospace; }
        .header { text-align: center; margin-bottom: 20px; }
        """
    ) as demo:

        gr.Markdown("""
        # 🎸 Guitar Worship Assistant

        **YouTube 예배곡 → TAB 악보 + POD Go 톤 추천**

        1. YouTube URL 입력
        2. 옵션 설정 (카포, 트랜스포즈)
        3. "변환 시작" 클릭
        4. TAB 악보, 코드, 가사, POD Go 세팅 확인!

        ✨ **v2.1 새 기능**: 리허설 모드, 오디오 비교, POD Go 프리셋 추천
        """)

        with gr.Row():
            with gr.Column(scale=2):
                url_input = gr.Textbox(
                    label="YouTube URL",
                    placeholder="https://www.youtube.com/watch?v=...",
                    lines=1
                )

            with gr.Column(scale=1):
                capo_input = gr.Slider(
                    label="카포 위치",
                    minimum=0,
                    maximum=12,
                    value=0,
                    step=1
                )

                transpose_input = gr.Slider(
                    label="트랜스포즈 (반음)",
                    minimum=-12,
                    maximum=12,
                    value=0,
                    step=1
                )

                section_checkbox = gr.Checkbox(
                    label="곡 구조 분석",
                    value=True
                )

        submit_btn = gr.Button("🎵 변환 시작", variant="primary", size="lg")

        # 결과 출력
        with gr.Row():
            with gr.Column():
                gr.Markdown("### 📊 분석 결과")
                result_json = gr.JSON(label="메타데이터")

            with gr.Column():
                gr.Markdown("### 🎼 곡 구조")
                structure_output = gr.Textbox(
                    label="섹션",
                    lines=10,
                    max_lines=15
                )

        with gr.Tabs():
            with gr.Tab("🎸 TAB 악보"):
                tab_output = gr.HTML(label="TAB 악보")

            with gr.Tab("📝 ASCII TAB"):
                ascii_output = gr.Textbox(
                    label="ASCII TAB",
                    lines=30,
                    max_lines=50,
                    elem_classes=["tab-output"]
                )

            with gr.Tab("💡 카포 추천"):
                capo_output = gr.JSON(label="카포 추천")

            with gr.Tab("🎛️ POD Go 세팅"):
                gr.Markdown("### POD Go 추천 프리셋")
                tone_output = gr.JSON(label="톤 분석 결과")
                podgo_output = gr.JSON(label="POD Go 추천 세팅")

        # 처리 함수
        def process_and_display(url, capo, transpose, detect_sections, progress=gr.Progress()):
            if not url:
                return {}, "", "<p>URL을 입력하세요</p>", "", {}, {}, {}

            progress(0, desc="시작...")
            results = process_youtube(url, capo, transpose, detect_sections, progress)

            if 'error' in results:
                error_html = f"<p style='color:red;'>❌ Error: {results['error']}</p>"
                return {'error': results['error']}, "", error_html, "", {}, {}, {}

            # 메타데이터
            meta = {
                'title': results.get('title', 'Unknown'),
                'duration': f"{results.get('duration', 0)}초",
                'tempo': f"{results.get('tempo', 120)} BPM",
                'time_signature': results.get('time_signature', '4/4'),
                'notes': results.get('note_count', 0),
                'chords': results.get('chord_count', 0),
                'lyrics': results.get('lyrics_count', 0)
            }

            structure = results.get('structure', '섹션 정보 없음')
            html = results.get('html', '<p>HTML 생성 실패</p>')
            ascii_tab = results.get('ascii_tab', 'TAB 생성 실패')
            capo_suggestion = results.get('capo_suggestion', {})
            tone_info = results.get('tone', {'message': '톤 분석 없음'})
            podgo_info = results.get('pod_go', {'message': 'POD Go 추천 없음'})

            return meta, structure, html, ascii_tab, capo_suggestion, tone_info, podgo_info

        submit_btn.click(
            fn=process_and_display,
            inputs=[url_input, capo_input, transpose_input, section_checkbox],
            outputs=[result_json, structure_output, tab_output, ascii_output, capo_output, tone_output, podgo_output]
        )

        # 예제
        gr.Examples(
            examples=[
                ["https://www.youtube.com/watch?v=dQw4w9WgXcQ", 0, 0, True],
            ],
            inputs=[url_input, capo_input, transpose_input, section_checkbox],
            label="예제 (테스트용)"
        )

        gr.Markdown("""
        ---
        **Guitar Worship Assistant** | GAPS + Demucs + BTC 기반 자동 채보

        - GAPS 모델: GuitarSet 88.1% F-measure
        - Demucs htdemucs_6s: 기타 전용 스템 분리
        - BTC 모델: 코드 인식 ~85% 정확도
        """)

    return demo


def main():
    """메인 함수"""
    demo = create_ui()

    # 서버 시작
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,  # True로 변경하면 공개 URL 생성
        show_error=True
    )


if __name__ == "__main__":
    main()
