"""
TAB Evaluator - 정확도 평가 시스템

mir_eval 라이브러리 기반 피치/온셋 평가
GuitarSet 데이터셋 지원
"""

from pathlib import Path
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
import logging
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class EvaluationResult:
    """평가 결과"""
    # 피치 정확도
    pitch_precision: float
    pitch_recall: float
    pitch_f1: float

    # 온셋 정확도
    onset_precision: float
    onset_recall: float
    onset_f1: float

    # 오프셋 정확도
    offset_precision: float
    offset_recall: float
    offset_f1: float

    # 노트 수
    ref_notes: int
    est_notes: int
    matched_notes: int

    # 추가 메트릭
    chroma_accuracy: float  # 옥타브 무시 피치 정확도

    def __str__(self):
        return f"""
=== TAB Evaluation Results ===

Pitch Accuracy:
  Precision: {self.pitch_precision:.2%}
  Recall:    {self.pitch_recall:.2%}
  F1 Score:  {self.pitch_f1:.2%}

Onset Accuracy:
  Precision: {self.onset_precision:.2%}
  Recall:    {self.onset_recall:.2%}
  F1 Score:  {self.onset_f1:.2%}

Offset Accuracy:
  Precision: {self.offset_precision:.2%}
  Recall:    {self.offset_recall:.2%}
  F1 Score:  {self.offset_f1:.2%}

Chroma Accuracy: {self.chroma_accuracy:.2%}

Notes:
  Reference: {self.ref_notes}
  Estimated: {self.est_notes}
  Matched:   {self.matched_notes}
"""


class TabEvaluator:
    """TAB 정확도 평가"""

    def __init__(
        self,
        onset_tolerance: float = 0.05,  # 50ms
        offset_ratio: float = 0.2,      # 20%
        offset_min_tolerance: float = 0.05  # 50ms
    ):
        """
        Args:
            onset_tolerance: 온셋 허용 오차 (초)
            offset_ratio: 오프셋 허용 비율
            offset_min_tolerance: 최소 오프셋 허용 오차 (초)
        """
        self.onset_tolerance = onset_tolerance
        self.offset_ratio = offset_ratio
        self.offset_min_tolerance = offset_min_tolerance

    def evaluate_midi(
        self,
        ref_midi_path: Path,
        est_midi_path: Path
    ) -> EvaluationResult:
        """
        두 MIDI 파일 비교 평가

        Args:
            ref_midi_path: 정답 MIDI 파일
            est_midi_path: 추정 MIDI 파일

        Returns:
            EvaluationResult 객체
        """
        import pretty_midi

        ref_midi_path = Path(ref_midi_path)
        est_midi_path = Path(est_midi_path)

        # MIDI 로드
        ref_midi = pretty_midi.PrettyMIDI(str(ref_midi_path))
        est_midi = pretty_midi.PrettyMIDI(str(est_midi_path))

        # 노트 추출
        ref_notes = self._extract_notes(ref_midi)
        est_notes = self._extract_notes(est_midi)

        return self._evaluate_notes(ref_notes, est_notes)

    def evaluate_tab_notes(
        self,
        ref_notes: List,  # TabNote 리스트
        est_notes: List,
        tuning: List[int] = None
    ) -> EvaluationResult:
        """
        TabNote 리스트 비교 평가

        Args:
            ref_notes: 정답 TabNote 리스트
            est_notes: 추정 TabNote 리스트
            tuning: 튜닝 (MIDI 노트 번호)

        Returns:
            EvaluationResult 객체
        """
        if tuning is None:
            tuning = [40, 45, 50, 55, 59, 64]  # 표준 튜닝

        # TabNote를 (onset, offset, pitch) 형태로 변환
        def tab_to_notes(tab_notes):
            notes = []
            for tn in tab_notes:
                pitch = tuning[tn.string] + tn.fret
                notes.append((tn.start_time, tn.end_time, pitch))
            return notes

        ref = tab_to_notes(ref_notes)
        est = tab_to_notes(est_notes)

        return self._evaluate_notes(ref, est)

    def _extract_notes(self, midi) -> List[Tuple[float, float, int]]:
        """MIDI에서 노트 추출"""
        notes = []
        for instrument in midi.instruments:
            if not instrument.is_drum:
                for note in instrument.notes:
                    notes.append((note.start, note.end, note.pitch))
        return sorted(notes, key=lambda x: x[0])

    def _evaluate_notes(
        self,
        ref_notes: List[Tuple[float, float, int]],
        est_notes: List[Tuple[float, float, int]]
    ) -> EvaluationResult:
        """
        노트 비교 평가

        Args:
            ref_notes: [(onset, offset, pitch), ...]
            est_notes: [(onset, offset, pitch), ...]
        """
        try:
            import mir_eval
            return self._evaluate_with_mir_eval(ref_notes, est_notes)
        except ImportError:
            logger.warning("mir_eval not installed, using simple evaluation")
            return self._evaluate_simple(ref_notes, est_notes)

    def _evaluate_with_mir_eval(
        self,
        ref_notes: List[Tuple[float, float, int]],
        est_notes: List[Tuple[float, float, int]]
    ) -> EvaluationResult:
        """mir_eval 라이브러리 사용 평가"""
        import mir_eval

        if not ref_notes or not est_notes:
            return EvaluationResult(
                pitch_precision=0, pitch_recall=0, pitch_f1=0,
                onset_precision=0, onset_recall=0, onset_f1=0,
                offset_precision=0, offset_recall=0, offset_f1=0,
                ref_notes=len(ref_notes), est_notes=len(est_notes),
                matched_notes=0, chroma_accuracy=0
            )

        # mir_eval 형식으로 변환
        ref_intervals = np.array([[n[0], n[1]] for n in ref_notes])
        ref_pitches = np.array([n[2] for n in ref_notes])
        est_intervals = np.array([[n[0], n[1]] for n in est_notes])
        est_pitches = np.array([n[2] for n in est_notes])

        # Hz로 변환 (MIDI → Hz)
        ref_pitches_hz = 440.0 * (2.0 ** ((ref_pitches - 69) / 12.0))
        est_pitches_hz = 440.0 * (2.0 ** ((est_pitches - 69) / 12.0))

        # 노트 평가 (온셋 + 피치)
        precision, recall, f1, _ = mir_eval.transcription.precision_recall_f1_overlap(
            ref_intervals, ref_pitches_hz,
            est_intervals, est_pitches_hz,
            onset_tolerance=self.onset_tolerance,
            pitch_tolerance=50.0,  # 50 cents
            offset_ratio=self.offset_ratio,
            offset_min_tolerance=self.offset_min_tolerance
        )

        # 온셋만 평가
        onset_precision, onset_recall, onset_f1 = mir_eval.onset.f_measure(
            ref_intervals[:, 0],
            est_intervals[:, 0],
            window=self.onset_tolerance
        )

        # 크로마 정확도 (옥타브 무시)
        ref_chroma = ref_pitches % 12
        est_chroma = est_pitches % 12

        # 매칭된 노트 수 계산
        matched = self._count_matched_notes(ref_notes, est_notes)

        return EvaluationResult(
            pitch_precision=precision,
            pitch_recall=recall,
            pitch_f1=f1,
            onset_precision=onset_precision,
            onset_recall=onset_recall,
            onset_f1=onset_f1,
            offset_precision=precision,  # 오프셋 포함 평가 결과
            offset_recall=recall,
            offset_f1=f1,
            ref_notes=len(ref_notes),
            est_notes=len(est_notes),
            matched_notes=matched,
            chroma_accuracy=self._calculate_chroma_accuracy(ref_notes, est_notes)
        )

    def _evaluate_simple(
        self,
        ref_notes: List[Tuple[float, float, int]],
        est_notes: List[Tuple[float, float, int]]
    ) -> EvaluationResult:
        """간단한 평가 (mir_eval 없이)"""
        if not ref_notes or not est_notes:
            return EvaluationResult(
                pitch_precision=0, pitch_recall=0, pitch_f1=0,
                onset_precision=0, onset_recall=0, onset_f1=0,
                offset_precision=0, offset_recall=0, offset_f1=0,
                ref_notes=len(ref_notes), est_notes=len(est_notes),
                matched_notes=0, chroma_accuracy=0
            )

        # 매칭
        matched = 0
        used_est = set()

        for ref_onset, ref_offset, ref_pitch in ref_notes:
            for j, (est_onset, est_offset, est_pitch) in enumerate(est_notes):
                if j in used_est:
                    continue
                if (abs(ref_onset - est_onset) <= self.onset_tolerance and
                    ref_pitch == est_pitch):
                    matched += 1
                    used_est.add(j)
                    break

        precision = matched / len(est_notes) if est_notes else 0
        recall = matched / len(ref_notes) if ref_notes else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        return EvaluationResult(
            pitch_precision=precision,
            pitch_recall=recall,
            pitch_f1=f1,
            onset_precision=precision,
            onset_recall=recall,
            onset_f1=f1,
            offset_precision=precision,
            offset_recall=recall,
            offset_f1=f1,
            ref_notes=len(ref_notes),
            est_notes=len(est_notes),
            matched_notes=matched,
            chroma_accuracy=self._calculate_chroma_accuracy(ref_notes, est_notes)
        )

    def _count_matched_notes(
        self,
        ref_notes: List[Tuple[float, float, int]],
        est_notes: List[Tuple[float, float, int]]
    ) -> int:
        """매칭된 노트 수 계산"""
        matched = 0
        used_est = set()

        for ref_onset, ref_offset, ref_pitch in ref_notes:
            for j, (est_onset, est_offset, est_pitch) in enumerate(est_notes):
                if j in used_est:
                    continue
                if (abs(ref_onset - est_onset) <= self.onset_tolerance and
                    ref_pitch == est_pitch):
                    matched += 1
                    used_est.add(j)
                    break

        return matched

    def _calculate_chroma_accuracy(
        self,
        ref_notes: List[Tuple[float, float, int]],
        est_notes: List[Tuple[float, float, int]]
    ) -> float:
        """크로마 정확도 (옥타브 무시)"""
        matched = 0
        used_est = set()

        for ref_onset, _, ref_pitch in ref_notes:
            ref_chroma = ref_pitch % 12
            for j, (est_onset, _, est_pitch) in enumerate(est_notes):
                if j in used_est:
                    continue
                est_chroma = est_pitch % 12
                if (abs(ref_onset - est_onset) <= self.onset_tolerance and
                    ref_chroma == est_chroma):
                    matched += 1
                    used_est.add(j)
                    break

        return matched / len(ref_notes) if ref_notes else 0


class GuitarSetEvaluator:
    """GuitarSet 데이터셋 기반 평가"""

    GUITARSET_URL = "https://zenodo.org/record/3371780"

    def __init__(self, guitarset_path: Optional[Path] = None):
        """
        Args:
            guitarset_path: GuitarSet 데이터셋 경로
        """
        self.guitarset_path = guitarset_path
        self.evaluator = TabEvaluator()

    def download_sample(self, output_dir: Path) -> Path:
        """GuitarSet 샘플 다운로드"""
        logger.info("GuitarSet 다운로드 안내:")
        logger.info(f"  {self.GUITARSET_URL}")
        logger.info("  수동으로 다운로드하여 지정 경로에 압축 해제하세요.")
        return output_dir

    def evaluate_pipeline(
        self,
        transcribe_func,
        audio_path: Path,
        annotation_path: Path
    ) -> EvaluationResult:
        """
        파이프라인 전체 평가

        Args:
            transcribe_func: 오디오 → MIDI 변환 함수
            audio_path: 입력 오디오 파일
            annotation_path: 정답 JAMS 파일

        Returns:
            EvaluationResult 객체
        """
        import tempfile

        # 변환 실행
        with tempfile.NamedTemporaryFile(suffix='.mid', delete=False) as f:
            est_midi_path = Path(f.name)

        try:
            transcribe_func(audio_path, est_midi_path)

            # JAMS 어노테이션 로드
            ref_notes = self._load_jams_annotation(annotation_path)

            # 추정 결과 로드
            import pretty_midi
            est_midi = pretty_midi.PrettyMIDI(str(est_midi_path))
            est_notes = []
            for inst in est_midi.instruments:
                for note in inst.notes:
                    est_notes.append((note.start, note.end, note.pitch))

            return self.evaluator._evaluate_notes(ref_notes, est_notes)

        finally:
            if est_midi_path.exists():
                est_midi_path.unlink()

    def _load_jams_annotation(self, jams_path: Path) -> List[Tuple[float, float, int]]:
        """JAMS 어노테이션 파일 로드"""
        try:
            import jams
        except ImportError:
            raise RuntimeError("jams library required. Run: pip install jams")

        jam = jams.load(str(jams_path))
        notes = []

        for ann in jam.annotations:
            if ann.namespace == 'pitch_midi':
                for obs in ann.data:
                    pitch = int(obs.value)
                    notes.append((obs.time, obs.time + obs.duration, pitch))

        return sorted(notes, key=lambda x: x[0])


class ToneEvaluator:
    """톤 분석 정확도 평가"""

    # 테스트 케이스: (파일명 패턴, 예상 결과)
    DEFAULT_TEST_CASES = {
        'hillsong': {
            'gain': 'edge',
            'style': 'hillsong',
            'reverb': True,
            'delay': True,
            'chorus': True
        },
        'bethel': {
            'gain': 'crunch',
            'style': 'bethel',
            'reverb': True,
            'delay': True,
            'chorus': False
        },
        'markers': {
            'gain': 'edge',
            'style': 'markers',
            'reverb': True,
            'delay': True,
            'chorus': True
        },
        'anointing': {
            'gain': 'clean',
            'style': 'anointing',
            'reverb': True,
            'delay': True,
            'chorus': False
        },
        'clean': {
            'gain': 'clean',
            'reverb': False,
            'delay': False
        },
        'crunch': {
            'gain': 'crunch',
            'reverb': True,
            'delay': False
        }
    }

    def __init__(self):
        self.results = []

    def evaluate_single(
        self,
        audio_path: Path,
        expected: Dict[str, any]
    ) -> Dict[str, any]:
        """단일 파일 평가"""
        from .tone_analyzer import ToneAnalyzer

        analyzer = ToneAnalyzer()
        profile = analyzer.analyze(audio_path)

        result = {
            'file': str(audio_path),
            'expected': expected,
            'predicted': {
                'gain': profile.gain_category,
                'style': profile.style_estimate,
                'reverb': profile.has_reverb,
                'delay': profile.has_delay,
                'chorus': profile.effects.has_chorus
            },
            'correct': {}
        }

        # 정확도 계산
        for key in expected:
            if key in result['predicted']:
                result['correct'][key] = expected[key] == result['predicted'][key]

        return result

    def evaluate_batch(self, audio_files: List[Path]) -> Dict[str, float]:
        """배치 평가"""
        results = []

        for audio_path in audio_files:
            # 파일명에서 예상 결과 추론
            filename = audio_path.stem.lower()
            expected = {}

            for pattern, test_case in self.DEFAULT_TEST_CASES.items():
                if pattern in filename:
                    expected = test_case.copy()
                    break

            if expected:
                result = self.evaluate_single(audio_path, expected)
                results.append(result)

        return self._aggregate_results(results)

    def run_default_benchmark(self) -> Dict[str, float]:
        """기본 벤치마크 실행 (outputs 폴더에서)"""
        from pathlib import Path

        outputs_dir = Path(__file__).parent.parent / 'outputs'
        audio_files = []

        # 분리된 기타 트랙 찾기
        for pattern in ['**/guitar.wav', '**/separated/**/guitar.wav']:
            audio_files.extend(outputs_dir.glob(pattern))

        if not audio_files:
            logger.warning("No test files found in outputs/")
            return {'error': 'No test files found'}

        return self.evaluate_batch(audio_files)

    def _aggregate_results(self, results: List[Dict]) -> Dict[str, float]:
        """결과 집계"""
        if not results:
            return {'error': 'No results'}

        metrics = {
            'total_tests': len(results),
            'gain_category_accuracy': 0,
            'style_accuracy': 0,
            'reverb_f1': 0,
            'delay_f1': 0,
            'chorus_f1': 0
        }

        # 카테고리별 정확도
        gain_correct = sum(1 for r in results if r['correct'].get('gain', False))
        style_correct = sum(1 for r in results if r['correct'].get('style', False))

        metrics['gain_category_accuracy'] = (gain_correct / len(results)) * 100
        metrics['style_accuracy'] = (style_correct / len(results)) * 100

        # 이펙트 F1 계산
        for effect in ['reverb', 'delay', 'chorus']:
            tp = sum(1 for r in results
                    if r['expected'].get(effect) == True and r['predicted'].get(effect) == True)
            fp = sum(1 for r in results
                    if r['expected'].get(effect) == False and r['predicted'].get(effect) == True)
            fn = sum(1 for r in results
                    if r['expected'].get(effect) == True and r['predicted'].get(effect) == False)

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

            metrics[f'{effect}_f1'] = f1 * 100

        return metrics


# CLI 테스트
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print("Usage: python evaluator.py <ref_midi> <est_midi>")
        print("       python evaluator.py --tone <audio_file>")
        sys.exit(1)

    logging.basicConfig(level=logging.INFO)

    if sys.argv[1] == '--tone':
        evaluator = ToneEvaluator()
        result = evaluator.run_default_benchmark()
        print(result)
    else:
        evaluator = TabEvaluator()
        result = evaluator.evaluate_midi(Path(sys.argv[1]), Path(sys.argv[2]))
        print(result)
