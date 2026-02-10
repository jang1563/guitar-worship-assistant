"""
Pitch Tracker - GAPS 모델 기반 Audio → MIDI 변환

Xavier Riley의 hf-midi-transcription 모델 사용
HuggingFace: xavriley/midi-transcription-models

GAPS 모델 정보:
- GuitarSet F-measure: 88.1% (zero-shot)
- 기타, 베이스, 색소폰, 피아노 지원
"""

from pathlib import Path
from typing import Optional, Union
import logging
import numpy as np

logger = logging.getLogger(__name__)


def get_device():
    """자동 디바이스 감지"""
    import torch
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    else:
        return "cpu"


class PitchTracker:
    """
    GAPS 기타 특화 모델을 이용한 Audio → MIDI 변환
    
    두 가지 방식 지원:
    1. hf-midi-transcription 패키지 사용 (권장)
    2. 직접 모델 로드 (패키지 설치 실패시)
    """
    
    HF_MODEL_ID = "xavriley/midi-transcription-models"
    
    def __init__(
        self,
        instrument: str = "guitar",
        device: str = "auto",
        use_package: bool = True
    ):
        """
        Args:
            instrument: 악기 종류 (guitar, bass, piano, saxophone)
            device: cuda/cpu/auto
            use_package: True면 hf-midi-transcription 패키지 사용
        """
        self.instrument = instrument
        self.device = device
        self.use_package = use_package
        self._model = None
        
    def load_model(self):
        """모델 로드"""
        if self._model is not None:
            return
            
        if self.use_package:
            self._load_from_package()
        else:
            self._load_direct()
            
    def _load_from_package(self):
        """hf-midi-transcription 패키지 사용"""
        try:
            from hf_midi_transcription import MidiTranscriptionModel
            
            logger.info(f"Loading GAPS model for {self.instrument}...")
            self._model = MidiTranscriptionModel.from_pretrained(
                self.HF_MODEL_ID,
                instrument=self.instrument
            )
            
            # Device 설정
            if self.device == "auto":
                import torch
                if torch.cuda.is_available():
                    self.device = "cuda"
                elif torch.backends.mps.is_available():
                    self.device = "mps"
                else:
                    self.device = "cpu"
            
            self._model.model.to(self.device)
            logger.info(f"Model loaded on {self.device}")
            
        except ImportError:
            logger.warning("hf-midi-transcription not installed, trying direct load")
            self.use_package = False
            self._load_direct()
            
    def _load_direct(self):
        """직접 모델 로드 (패키지 없이)"""
        import torch
        from huggingface_hub import hf_hub_download

        logger.info(f"Direct loading model for {self.instrument}...")

        # 모델 웨이트 다운로드 (HuggingFace 파일명 매핑)
        MODEL_FILES = {
            "guitar": "guitar-gaps.pth",
            "guitar-fl": "guitar-fl.pth",
            "bass": "filobass_20000_iterations.pth",
            "saxophone": "filosax_25k.pth",
            "piano": "piano.pth"
        }
        checkpoint_name = MODEL_FILES.get(self.instrument, f"{self.instrument}-gaps.pth")
        
        try:
            checkpoint_path = hf_hub_download(
                repo_id=self.HF_MODEL_ID,
                filename=checkpoint_name
            )
            logger.info(f"Downloaded: {checkpoint_path}")
        except Exception as e:
            # safetensors 형식 시도
            try:
                checkpoint_path = hf_hub_download(
                    repo_id=self.HF_MODEL_ID,
                    filename=f"{self.instrument}_model.safetensors"
                )
            except:
                raise RuntimeError(f"Failed to download model: {e}")
        
        # Device 설정
        if self.device == "auto":
            if torch.cuda.is_available():
                self.device = "cuda"
            elif torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
            
        # 모델 아키텍처 로드 (Kong et al. High-Resolution Piano Transcription)
        # 참고: https://github.com/bytedance/piano_transcription
        self._model = self._build_model_architecture()
        
        # 웨이트 로드
        state_dict = torch.load(checkpoint_path, map_location=self.device)
        self._model.load_state_dict(state_dict, strict=False)
        self._model.to(self.device)
        self._model.eval()
        
        logger.info(f"Model loaded on {self.device}")
        
    def _build_model_architecture(self):
        """
        CRNN 모델 아키텍처 구성
        (Kong et al. High-Resolution Piano Transcription 기반)
        
        주의: 실제 구현은 hf-midi-transcription 패키지 참조 필요
        """
        import torch
        import torch.nn as nn
        
        # 간단한 placeholder 모델
        # 실제로는 piano_transcription_inference 패키지의 아키텍처 사용
        logger.warning("Using placeholder model architecture. Install hf-midi-transcription for full functionality.")
        
        class PlaceholderModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(1, 1, 1)
                
            def forward(self, x):
                return x
                
        return PlaceholderModel()
        
    def transcribe(
        self,
        audio_path: Union[str, Path],
        output_path: Optional[Union[str, Path]] = None
    ) -> Path:
        """
        오디오 파일을 MIDI로 변환 (GAPS 모델 사용)

        Args:
            audio_path: 입력 오디오 파일 (WAV 권장)
            output_path: 출력 MIDI 파일 경로

        Returns:
            생성된 MIDI 파일 경로
        """
        audio_path = Path(audio_path)

        if output_path is None:
            output_path = audio_path.with_suffix(".mid")
        else:
            output_path = Path(output_path)

        # GAPS 모델 시도 (hf_midi_transcription 패키지)
        try:
            self._transcribe_gaps(audio_path, output_path)
        except Exception as e:
            logger.warning(f"GAPS model failed: {e}, using basic-pitch fallback")
            self._transcribe_fallback(audio_path, output_path)

        logger.info(f"MIDI saved: {output_path}")
        return output_path

    def _transcribe_gaps(self, audio_path: Path, output_path: Path):
        """GAPS 모델로 MIDI 변환 (권장)"""
        try:
            from hf_midi_transcription import MidiTranscriptionModel

            device = get_device() if self.device == "auto" else self.device
            logger.info(f"Using GAPS model for {self.instrument} on {device}")

            model = MidiTranscriptionModel(
                device=device,
                instrument=self.instrument,
                batch_size=4  # 메모리 절약
            )

            model.transcribe(str(audio_path), str(output_path))

        except ImportError:
            raise RuntimeError("hf_midi_transcription not installed. Run: pip install git+https://github.com/xavriley/hf_midi_transcription.git")
        
    def _transcribe_fallback(self, audio_path: Path, output_path: Path):
        """
        GAPS 모델 로드 실패시 basic-pitch fallback
        """
        try:
            from basic_pitch.inference import predict_and_save
            from basic_pitch import ICASSP_2022_MODEL_PATH

            logger.warning("Using basic-pitch fallback (lower accuracy)")

            predict_and_save(
                [str(audio_path)],
                str(output_path.parent),
                save_midi=True,
                sonify_midi=False,
                save_model_outputs=False,
                save_notes=False,
                model_or_model_path=ICASSP_2022_MODEL_PATH
            )

            # basic-pitch는 다른 이름으로 저장 (파일명_basic_pitch.mid)
            expected_output = output_path.parent / f"{audio_path.stem}_basic_pitch.mid"
            if expected_output.exists() and expected_output != output_path:
                expected_output.rename(output_path)

        except ImportError:
            logger.error("Neither hf-midi-transcription nor basic-pitch available")
            raise RuntimeError("No MIDI transcription backend available. Install: pip install basic-pitch")
            
    def transcribe_array(
        self,
        audio: np.ndarray,
        sr: int = 16000,
        output_path: Optional[Union[str, Path]] = None
    ) -> Path:
        """
        오디오 배열을 MIDI로 변환
        
        Args:
            audio: numpy 오디오 배열
            sr: 샘플레이트
            output_path: 출력 MIDI 파일
            
        Returns:
            생성된 MIDI 파일 경로
        """
        import tempfile
        import soundfile as sf
        
        # 임시 파일로 저장
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            temp_path = Path(f.name)
            sf.write(temp_path, audio, sr)
            
        try:
            result = self.transcribe(temp_path, output_path)
        finally:
            temp_path.unlink()  # 임시 파일 삭제
            
        return result


# Alternative: basic-pitch wrapper (GAPS 모델 실패시)
class BasicPitchTracker:
    """basic-pitch 기반 트래커 (fallback)"""
    
    def __init__(self, device: str = "auto"):
        self.device = device
        
    def transcribe(self, audio_path: Path, output_path: Path) -> Path:
        """basic-pitch로 MIDI 변환"""
        try:
            from basic_pitch.inference import predict_and_save
            
            logger.info(f"Transcribing with basic-pitch: {audio_path}")
            
            predict_and_save(
                [str(audio_path)],
                str(output_path.parent),
                save_midi=True,
                sonify_midi=False,
                save_model_outputs=False,
                save_notes=False
            )
            
            return output_path
            
        except ImportError:
            raise RuntimeError("basic-pitch not installed. Run: pip install basic-pitch")


# CLI 테스트
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python pitch_tracker.py <audio_file> [output.mid]")
        sys.exit(1)
        
    logging.basicConfig(level=logging.INFO)
    
    audio_path = Path(sys.argv[1])
    output_path = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    
    tracker = PitchTracker(instrument="guitar")
    result = tracker.transcribe(audio_path, output_path)
    print(f"Output: {result}")
