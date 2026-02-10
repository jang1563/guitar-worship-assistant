"""
Sheet Music Renderer - 고품질 악보 렌더링

VexFlow 기반 아름다운 악보 출력
- 오선보 + TAB 통합
- 코드 기호 표시
- 가사 동기화
"""

from pathlib import Path
from typing import List, Dict, Optional
import json
import logging

logger = logging.getLogger(__name__)

# MIDI 피치 → 음이름 변환
NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']


def midi_to_note_name(midi_pitch: int) -> str:
    note = NOTE_NAMES[midi_pitch % 12]
    octave = (midi_pitch // 12) - 1
    return f"{note}{octave}"


def midi_to_vexflow(midi_pitch: int) -> str:
    """MIDI 피치를 VexFlow 형식으로 변환"""
    note = NOTE_NAMES[midi_pitch % 12].lower()
    octave = (midi_pitch // 12) - 1
    if '#' in note:
        return f"{note[0]}#/{octave}"
    return f"{note}/{octave}"


class SheetRenderer:
    """고품질 악보 렌더러"""

    def __init__(
        self,
        tempo: int = 120,
        tuning: List[int] = None
    ):
        self.tempo = tempo
        self.tuning = tuning or [40, 45, 50, 55, 59, 64]

    def render_html(
        self,
        tab_notes: List,
        output_path: Path,
        title: str = "Guitar Sheet Music",
        chords: Optional[List] = None,
        lyrics: Optional[List[Dict]] = None,
        show_tab: bool = True,
        measures_per_line: int = 4
    ):
        """
        고품질 HTML 악보 렌더링

        Args:
            tab_notes: TabNote 리스트
            output_path: 출력 경로
            title: 제목
            chords: 코드 이벤트 리스트
            lyrics: 가사 리스트
            show_tab: TAB 표시 여부
            measures_per_line: 줄당 마디 수
        """
        logger.info(f"Rendering high-quality sheet music: {output_path}")

        beat_duration = 60.0 / self.tempo

        # 노트를 마디/박자별로 그룹화
        notes_by_measure = {}
        for tab_note in tab_notes:
            measure_num = int(tab_note.start_time / beat_duration) // 4
            beat_in_measure = int(tab_note.start_time / beat_duration) % 4
            key = (measure_num, beat_in_measure)
            if key not in notes_by_measure:
                notes_by_measure[key] = []
            pitch = self.tuning[tab_note.string] + tab_note.fret
            notes_by_measure[key].append({
                'pitch': pitch,
                'vexflow': midi_to_vexflow(pitch),
                'string': tab_note.string,
                'fret': tab_note.fret
            })

        if not notes_by_measure:
            logger.warning("No notes to render")
            return

        max_measure = max(k[0] for k in notes_by_measure.keys())
        total_measures = min(max_measure + 1, 200)  # 최대 200마디

        # VexFlow 데이터 생성
        measures_data = []
        for m in range(total_measures):
            measure = {'notes': [], 'chord': None, 'lyrics': None}
            for beat in range(4):
                key = (m, beat)
                if key in notes_by_measure:
                    beat_notes = notes_by_measure[key]
                    if len(beat_notes) > 1:
                        keys = [n['vexflow'] for n in beat_notes]
                        tab_info = [(n['string'], n['fret']) for n in beat_notes]
                    else:
                        keys = [beat_notes[0]['vexflow']]
                        tab_info = [(beat_notes[0]['string'], beat_notes[0]['fret'])]
                    measure['notes'].append({
                        'keys': keys,
                        'duration': 'q',
                        'tab': tab_info
                    })
                else:
                    measure['notes'].append({'keys': ['b/4'], 'duration': 'qr', 'tab': []})
            measures_data.append(measure)

        # 코드 매핑
        if chords:
            for chord in chords:
                m = int(chord.start_time / beat_duration) // 4
                if m < len(measures_data) and chord.chord_name != 'N':
                    if measures_data[m]['chord'] is None:
                        measures_data[m]['chord'] = chord.display_name

        # 가사 매핑
        lyrics_by_measure = {}
        if lyrics:
            for lyric in lyrics:
                if 'measure' in lyric:
                    m = lyric['measure']
                elif 'time' in lyric:
                    m = int(lyric['time'] / beat_duration) // 4
                else:
                    continue
                if m < len(measures_data):
                    if m not in lyrics_by_measure:
                        lyrics_by_measure[m] = []
                    lyrics_by_measure[m].append(lyric.get('text', ''))

            for m, texts in lyrics_by_measure.items():
                if m < len(measures_data):
                    measures_data[m]['lyrics'] = ' '.join(texts)

        measures_json = json.dumps(measures_data)

        html = self._generate_html(
            title=title,
            tempo=self.tempo,
            total_notes=len(tab_notes),
            total_measures=total_measures,
            measures_json=measures_json,
            measures_per_line=measures_per_line,
            show_tab=show_tab
        )

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html)

        logger.info(f"Sheet music saved: {output_path}")

    def _generate_html(
        self,
        title: str,
        tempo: int,
        total_notes: int,
        total_measures: int,
        measures_json: str,
        measures_per_line: int,
        show_tab: bool
    ) -> str:
        """HTML 생성"""

        return f'''<!DOCTYPE html>
<html lang="ko">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <script src="https://cdn.jsdelivr.net/npm/vexflow@4.2.2/build/cjs/vexflow.js"></script>
    <style>
        * {{
            box-sizing: border-box;
        }}
        body {{
            font-family: 'Noto Sans KR', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            margin: 0;
            padding: 20px;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
        }}
        .header {{
            background: rgba(255,255,255,0.95);
            border-radius: 16px;
            padding: 30px;
            margin-bottom: 20px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.2);
        }}
        .header h1 {{
            margin: 0 0 15px 0;
            font-size: 28px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        }}
        .meta {{
            display: flex;
            gap: 20px;
            flex-wrap: wrap;
        }}
        .meta-item {{
            background: #f0f0f0;
            padding: 8px 16px;
            border-radius: 20px;
            font-size: 14px;
            color: #555;
        }}
        .meta-item strong {{
            color: #333;
        }}
        .sheet-wrapper {{
            background: rgba(255,255,255,0.98);
            border-radius: 16px;
            padding: 30px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.2);
            overflow-x: auto;
        }}
        #sheet {{
            min-height: 400px;
        }}
        .measure-line {{
            margin-bottom: 40px;
            position: relative;
        }}
        .line-lyrics {{
            display: flex;
            padding-left: 40px;
            margin-top: 5px;
        }}
        .lyric-item {{
            flex: 1;
            text-align: center;
            font-size: 14px;
            color: #1976D2;
            font-weight: 500;
            padding: 5px;
        }}
        .line-chords {{
            display: flex;
            padding-left: 40px;
            margin-bottom: 5px;
        }}
        .chord-item {{
            flex: 1;
            text-align: left;
            font-size: 16px;
            color: #D32F2F;
            font-weight: bold;
            padding: 5px;
        }}
        .tab-section {{
            background: #fafafa;
            border-radius: 12px;
            padding: 20px;
            margin-top: 30px;
        }}
        .tab-section h3 {{
            margin: 0 0 15px 0;
            color: #333;
        }}
        .tab-grid {{
            font-family: 'Courier New', monospace;
            font-size: 13px;
            line-height: 1.6;
            white-space: pre;
            overflow-x: auto;
        }}
        .footer {{
            text-align: center;
            margin-top: 20px;
            color: rgba(255,255,255,0.8);
            font-size: 12px;
        }}
        @media print {{
            body {{
                background: white;
                padding: 0;
            }}
            .header, .sheet-wrapper {{
                box-shadow: none;
                border: 1px solid #ddd;
            }}
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🎸 {title}</h1>
            <div class="meta">
                <div class="meta-item"><strong>Tempo:</strong> {tempo} BPM</div>
                <div class="meta-item"><strong>Notes:</strong> {total_notes}</div>
                <div class="meta-item"><strong>Measures:</strong> {total_measures}</div>
                <div class="meta-item"><strong>Time:</strong> 4/4</div>
            </div>
        </div>

        <div class="sheet-wrapper">
            <div id="sheet"></div>
        </div>

        <div class="footer">
            Generated by Guitar Worship Assistant
        </div>
    </div>

    <script>
        const {{ Renderer, Stave, StaveNote, Voice, Formatter, Accidental, TextNote, Annotation }} = Vex.Flow;

        const measuresData = {measures_json};
        const MEASURES_PER_LINE = {measures_per_line};
        const MEASURE_WIDTH = 240;
        const LINE_HEIGHT = 180;  // 가사 공간 확보
        const STAVE_Y_OFFSET = 70;

        const container = document.getElementById('sheet');
        const totalLines = Math.ceil(Math.min(measuresData.length, 100) / MEASURES_PER_LINE);

        const renderer = new Renderer(container, Renderer.Backends.SVG);
        renderer.resize(MEASURES_PER_LINE * MEASURE_WIDTH + 80, totalLines * LINE_HEIGHT + 100);
        const context = renderer.getContext();
        context.setFont('Arial', 12);

        const maxMeasures = Math.min(measuresData.length, 100);

        for (let i = 0; i < maxMeasures; i++) {{
            const lineNum = Math.floor(i / MEASURES_PER_LINE);
            const posInLine = i % MEASURES_PER_LINE;
            const x = 20 + posInLine * MEASURE_WIDTH;
            const y = STAVE_Y_OFFSET + lineNum * LINE_HEIGHT;

            const measureData = measuresData[i];

            // 코드 표시 (보표 위)
            if (measureData.chord) {{
                context.save();
                context.setFont('Arial', 14, 'bold');
                context.fillStyle = '#D32F2F';
                context.fillText(measureData.chord, x + 5, y - 10);
                context.restore();
            }}

            // 보표 생성
            const stave = new Stave(x, y, MEASURE_WIDTH - 10);
            if (posInLine === 0) {{
                stave.addClef('treble');
                if (lineNum === 0) {{
                    stave.addTimeSignature('4/4');
                }}
            }}
            stave.setContext(context).draw();

            // 노트 생성
            const notes = measureData.notes.map(noteData => {{
                try {{
                    const note = new StaveNote({{
                        keys: noteData.keys,
                        duration: noteData.duration,
                        auto_stem: true
                    }});

                    noteData.keys.forEach((key, idx) => {{
                        if (key.includes('#')) {{
                            note.addModifier(new Accidental('#'), idx);
                        }}
                    }});

                    return note;
                }} catch(e) {{
                    return new StaveNote({{ keys: ['b/4'], duration: 'qr' }});
                }}
            }});

            try {{
                const voice = new Voice({{ num_beats: 4, beat_value: 4 }});
                voice.addTickables(notes);
                new Formatter().joinVoices([voice]).format([voice], MEASURE_WIDTH - 60);
                voice.draw(context, stave);
            }} catch(e) {{
                console.log('Measure ' + (i+1) + ' error:', e);
            }}

            // 가사 표시 (보표 아래 - 충분한 간격)
            if (measureData.lyrics) {{
                context.save();
                context.setFont('Arial', 13, 'normal');
                context.fillStyle = '#1565C0';
                const lyricText = measureData.lyrics.length > 20
                    ? measureData.lyrics.substring(0, 20) + '...'
                    : measureData.lyrics;
                context.fillText(lyricText, x + 5, y + 110);  // 110px 아래로 이동
                context.restore();
            }}

            // 마디 번호 (첫 마디마다)
            if (posInLine === 0) {{
                context.save();
                context.setFont('Arial', 10, 'normal');
                context.fillStyle = '#999';
                context.fillText((i + 1).toString(), x - 15, y + 25);
                context.restore();
            }}
        }}
    </script>
</body>
</html>'''


def render_sheet_music(
    tab_notes: List,
    output_path: Path,
    tempo: int = 120,
    tuning: List[int] = None,
    title: str = "Guitar Sheet Music",
    chords: Optional[List] = None,
    lyrics: Optional[List[Dict]] = None
):
    """편의 함수: 고품질 악보 렌더링"""
    renderer = SheetRenderer(tempo=tempo, tuning=tuning)
    renderer.render_html(
        tab_notes=tab_notes,
        output_path=output_path,
        title=title,
        chords=chords,
        lyrics=lyrics
    )
