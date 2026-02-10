#!/usr/bin/env python3
"""
GAPS Guitar Transcription Model Test

Xavier Riley's hf-midi-transcription 모델 테스트

Usage:
    python scripts/test_gaps_model.py --input guitar.wav --output result.mid
    python scripts/test_gaps_model.py --input guitar.wav --compare basic_pitch
"""

import argparse
import logging
from pathlib import Path
import sys
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_hf_midi_transcription(input_path: Path, output_path: Path):
    """hf-midi-transcription 패키지 테스트"""
    try:
        from hf_midi_transcription import MidiTranscriptionModel
        
        logger.info("Loading GAPS guitar model...")
        start = time.time()
        
        model = MidiTranscriptionModel.from_pretrained(
            "xavriley/midi-transcription-models",
            instrument="guitar"
        )
        
        logger.info(f"Model loaded in {time.time() - start:.1f}s")
        
        logger.info(f"Transcribing: {input_path}")
        start = time.time()
        
        model.transcribe(str(input_path), str(output_path))
        
        logger.info(f"Transcription complete in {time.time() - start:.1f}s")
        logger.info(f"Output: {output_path}")
        
        return True
        
    except ImportError as e:
        logger.warning(f"hf-midi-transcription not available: {e}")
        return False


def test_basic_pitch(input_path: Path, output_path: Path):
    """basic-pitch fallback 테스트"""
    try:
        from basic_pitch.inference import predict_and_save
        
        logger.info("Using basic-pitch fallback...")
        start = time.time()
        
        predict_and_save(
            [str(input_path)],
            str(output_path.parent),
            save_midi=True,
            sonify_midi=False,
            save_model_outputs=False,
            save_notes=False
        )
        
        # 파일명 정리
        expected = output_path.parent / f"{input_path.stem}_basic_pitch.mid"
        if expected.exists() and expected != output_path:
            expected.rename(output_path)
            
        logger.info(f"Transcription complete in {time.time() - start:.1f}s")
        logger.info(f"Output: {output_path}")
        
        return True
        
    except ImportError as e:
        logger.error(f"basic-pitch not available: {e}")
        return False


def test_direct_huggingface(input_path: Path, output_path: Path):
    """HuggingFace에서 직접 모델 로드 테스트"""
    try:
        import torch
        from huggingface_hub import hf_hub_download, list_repo_files
        
        logger.info("Testing direct HuggingFace access...")
        
        repo_id = "xavriley/midi-transcription-models"
        
        # 레포지토리 파일 목록 확인
        logger.info(f"Checking repository: {repo_id}")
        files = list_repo_files(repo_id)
        logger.info(f"Available files: {files}")
        
        # 기타 모델 다운로드 시도
        try:
            checkpoint = hf_hub_download(
                repo_id=repo_id,
                filename="guitar_model.pth"
            )
            logger.info(f"Downloaded: {checkpoint}")
        except Exception as e:
            logger.warning(f"guitar_model.pth not found: {e}")
            
            # safetensors 시도
            try:
                checkpoint = hf_hub_download(
                    repo_id=repo_id,
                    filename="model.safetensors"
                )
                logger.info(f"Downloaded safetensors: {checkpoint}")
            except Exception as e2:
                logger.error(f"No model found: {e2}")
                return False
                
        return True
        
    except ImportError as e:
        logger.error(f"Required packages not available: {e}")
        return False


def analyze_midi(midi_path: Path):
    """MIDI 파일 분석"""
    try:
        import pretty_midi
        
        midi = pretty_midi.PrettyMIDI(str(midi_path))
        
        total_notes = 0
        for inst in midi.instruments:
            if not inst.is_drum:
                total_notes += len(inst.notes)
                
        tempo_changes = midi.get_tempo_changes()
        tempo = tempo_changes[1][0] if len(tempo_changes[1]) > 0 else 120
        
        duration = midi.get_end_time()
        
        print(f"\n=== MIDI Analysis: {midi_path.name} ===")
        print(f"  Notes: {total_notes}")
        print(f"  Duration: {duration:.1f}s")
        print(f"  Tempo: {tempo:.0f} BPM")
        
        if total_notes > 0:
            # 음역대 분석
            all_pitches = []
            for inst in midi.instruments:
                if not inst.is_drum:
                    all_pitches.extend([n.pitch for n in inst.notes])
                    
            min_pitch = min(all_pitches)
            max_pitch = max(all_pitches)
            
            print(f"  Pitch range: {min_pitch} - {max_pitch}")
            print(f"  (Guitar standard: 40-84)")
            
            # 기타 범위 확인
            in_range = sum(1 for p in all_pitches if 40 <= p <= 84)
            print(f"  In guitar range: {in_range}/{len(all_pitches)} ({100*in_range/len(all_pitches):.0f}%)")
            
    except ImportError:
        logger.warning("pretty_midi not available for analysis")
    except Exception as e:
        logger.error(f"MIDI analysis failed: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="Test GAPS Guitar Transcription Model"
    )
    
    parser.add_argument(
        '--input', '-i',
        required=True,
        help='Input audio file (WAV recommended)'
    )
    
    parser.add_argument(
        '--output', '-o',
        help='Output MIDI file (default: input_name.mid)'
    )
    
    parser.add_argument(
        '--method', '-m',
        choices=['auto', 'gaps', 'basic_pitch', 'check'],
        default='auto',
        help='Transcription method'
    )
    
    args = parser.parse_args()
    
    input_path = Path(args.input)
    
    if not input_path.exists():
        logger.error(f"Input file not found: {input_path}")
        sys.exit(1)
        
    output_path = Path(args.output) if args.output else input_path.with_suffix(".mid")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    if args.method == 'check':
        # 환경 확인만
        print("\n=== Environment Check ===")
        
        # hf-midi-transcription
        try:
            import hf_midi_transcription
            print("✓ hf-midi-transcription: installed")
        except ImportError:
            print("✗ hf-midi-transcription: NOT installed")
            print("  Install: pip install git+https://github.com/xavriley/hf_midi_transcription.git")
            
        # basic-pitch
        try:
            import basic_pitch
            print("✓ basic-pitch: installed")
        except ImportError:
            print("✗ basic-pitch: NOT installed")
            print("  Install: pip install basic-pitch")
            
        # huggingface_hub
        try:
            import huggingface_hub
            print("✓ huggingface_hub: installed")
        except ImportError:
            print("✗ huggingface_hub: NOT installed")
            
        # PyTorch
        try:
            import torch
            print(f"✓ torch: {torch.__version__}")
            print(f"  CUDA: {torch.cuda.is_available()}")
            if torch.cuda.is_available():
                print(f"  GPU: {torch.cuda.get_device_name(0)}")
        except ImportError:
            print("✗ torch: NOT installed")
            
        # HuggingFace 모델 확인
        print("\n=== HuggingFace Model Check ===")
        test_direct_huggingface(input_path, output_path)
        
        return
        
    # 실제 transcription
    success = False
    
    if args.method in ['auto', 'gaps']:
        success = test_hf_midi_transcription(input_path, output_path)
        
    if not success and args.method in ['auto', 'basic_pitch']:
        success = test_basic_pitch(input_path, output_path)
        
    if success and output_path.exists():
        analyze_midi(output_path)
    else:
        logger.error("Transcription failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
