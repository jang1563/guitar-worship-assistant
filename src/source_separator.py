"""
Source Separator - Demucs를 이용한 기타 트랙 분리

에러 핸들링 개선:
- 메모리 부족 감지 및 자동 청크 처리 전환
- 모델 로드 실패 처리
- 손상된 오디오 파일 처리
- GPU/CUDA 에러 처리
"""

import subprocess
from pathlib import Path
from typing import Optional, Dict
import logging
import numpy as np

from .exceptions import (
    SourceSeparationError,
    ModelLoadError,
    OutOfMemoryError,
    AudioProcessingError,
    classify_error
)
from .retry_utils import ProgressTracker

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


def check_gpu_memory(required_gb: float = 4.0) -> bool:
    """
    GPU 메모리 여유 확인

    Args:
        required_gb: 필요한 최소 메모리 (GB)

    Returns:
        True if 메모리 충분
    """
    try:
        import torch
        if torch.cuda.is_available():
            free_memory = torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated(0)
            return free_memory > required_gb * 1024 ** 3
        elif torch.backends.mps.is_available():
            # MPS는 메모리 확인이 제한적, 항상 True 반환
            return True
    except Exception:
        pass
    return True  # CPU의 경우


class SourceSeparator:
    """Demucs를 이용한 오디오 소스 분리"""
    
    # 사용 가능한 모델
    MODELS = {
        "htdemucs": "기본 4-stem (drums, bass, other, vocals)",
        "htdemucs_6s": "6-stem (drums, bass, guitar, piano, other, vocals) - 권장",
        "htdemucs_ft": "파인튜닝된 4-stem",
        "mdx_extra": "MDX 아키텍처 기반",
    }
    
    def __init__(
        self, 
        model: str = "htdemucs_6s",
        output_dir: Optional[Path] = None,
        device: str = "auto"
    ):
        """
        Args:
            model: Demucs 모델명 (htdemucs_6s 권장)
            output_dir: 출력 디렉토리
            device: cuda/cpu/auto
        """
        if model not in self.MODELS:
            logger.warning(f"Unknown model {model}, using htdemucs_6s")
            model = "htdemucs_6s"
            
        self.model = model
        self.output_dir = Path(output_dir) if output_dir else Path("./separated")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = device
        
    def separate(
        self,
        audio_path: Path,
        extract_guitar: bool = True
    ) -> Dict[str, Path]:
        """
        오디오 파일에서 스템 분리 (Python API 사용)

        Args:
            audio_path: 입력 오디오 파일
            extract_guitar: True면 기타 스템만 반환

        Returns:
            {'guitar': Path, 'vocals': Path, ...} 딕셔너리

        Raises:
            AudioProcessingError: 오디오 파일 처리 오류
            ModelLoadError: 모델 로드 실패
            OutOfMemoryError: 메모리 부족
        """
        import torch
        import soundfile as sf
        from demucs.audio import convert_audio
        import torchaudio

        audio_path = Path(audio_path)

        if not audio_path.exists():
            raise AudioProcessingError(str(audio_path), reason="파일을 찾을 수 없습니다")

        # 디바이스 설정
        if self.device == "auto":
            device = get_device()
        else:
            device = self.device

        logger.info(f"Separating: {audio_path}")
        logger.info(f"Model: {self.model}, Device: {device}")

        # 모델 로드 (에러 핸들링)
        try:
            from demucs.pretrained import get_model
            model = get_model(self.model)
            model.to(device)
            model.eval()
        except Exception as e:
            error_msg = str(e).lower()
            if 'download' in error_msg or 'connection' in error_msg:
                raise ModelLoadError(self.model, original_error=e)
            raise ModelLoadError(self.model, original_error=e)

        # 오디오 로드 (에러 핸들링)
        try:
            wav, sr = torchaudio.load(audio_path)
            wav = convert_audio(wav, sr, model.samplerate, model.audio_channels)
        except Exception as e:
            raise AudioProcessingError(str(audio_path), reason=f"오디오 로드 실패: {e}")

        # 배치 차원 추가
        try:
            wav = wav.unsqueeze(0).to(device)
        except RuntimeError as e:
            if 'out of memory' in str(e).lower():
                raise OutOfMemoryError(device, "청크 처리를 사용하세요 (use_chunked=True)")
            raise

        # 분리 실행 (메모리 에러 처리)
        logger.info("Running separation...")
        try:
            from demucs.apply import apply_model
            with torch.no_grad():
                sources = apply_model(model, wav, device=device, progress=True)
        except RuntimeError as e:
            error_msg = str(e).lower()
            if 'out of memory' in error_msg or 'cuda' in error_msg:
                # GPU 메모리 정리 시도
                if device == 'cuda':
                    torch.cuda.empty_cache()
                raise OutOfMemoryError(
                    device,
                    "메모리 부족. 청크 처리로 자동 전환됩니다."
                )
            raise SourceSeparationError(f"분리 실패: {e}", recoverable=False, original_error=e)

        # 출력 디렉토리 생성
        stem_dir = self.output_dir / self.model / audio_path.stem
        stem_dir.mkdir(parents=True, exist_ok=True)

        # 스템 저장 (soundfile 사용)
        stems = {}
        source_names = model.sources

        try:
            for i, name in enumerate(source_names):
                stem_path = stem_dir / f"{name}.wav"
                # [batch, sources, channels, samples] -> [channels, samples]
                stem_audio = sources[0, i].cpu().numpy()
                # soundfile은 [samples, channels] 형태 필요
                stem_audio = stem_audio.T
                sf.write(stem_path, stem_audio, model.samplerate)
                stems[name] = stem_path
                logger.info(f"  Saved stem: {name} -> {stem_path}")
        except Exception as e:
            raise SourceSeparationError(f"스템 저장 실패: {e}", recoverable=False, original_error=e)

        logger.info("Separation complete")
        return stems

    def separate_chunked(
        self,
        audio_path: Path,
        chunk_duration: float = 30.0,
        overlap: float = 1.0
    ) -> Dict[str, Path]:
        """
        긴 오디오를 청크 단위로 처리하여 메모리 최적화

        Args:
            audio_path: 입력 오디오 파일
            chunk_duration: 청크 길이 (초)
            overlap: 청크 간 오버랩 (초)

        Returns:
            {'guitar': Path, 'vocals': Path, ...} 딕셔너리
        """
        import torch
        import soundfile as sf
        from demucs.pretrained import get_model
        from demucs.apply import apply_model
        from demucs.audio import convert_audio
        import torchaudio

        audio_path = Path(audio_path)

        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        # 디바이스 설정
        if self.device == "auto":
            device = get_device()
        else:
            device = self.device

        logger.info(f"Separating (chunked): {audio_path}")
        logger.info(f"Model: {self.model}, Device: {device}")
        logger.info(f"Chunk: {chunk_duration}s, Overlap: {overlap}s")

        # 모델 로드
        model = get_model(self.model)
        model.to(device)
        model.eval()

        # 오디오 로드
        wav, sr = torchaudio.load(audio_path)
        wav = convert_audio(wav, sr, model.samplerate, model.audio_channels)

        # 청크 처리
        sample_rate = model.samplerate
        chunk_samples = int(chunk_duration * sample_rate)
        overlap_samples = int(overlap * sample_rate)
        total_samples = wav.shape[1]

        # 결과 저장용
        num_sources = len(model.sources)
        all_sources = torch.zeros(num_sources, wav.shape[0], total_samples)

        # 청크별 처리
        start = 0
        chunk_idx = 0
        while start < total_samples:
            end = min(start + chunk_samples, total_samples)

            logger.info(f"Processing chunk {chunk_idx + 1}: {start/sample_rate:.1f}s - {end/sample_rate:.1f}s")

            # 청크 추출
            chunk = wav[:, start:end].unsqueeze(0).to(device)

            # 분리
            with torch.no_grad():
                sources = apply_model(model, chunk, device=device, progress=False)

            # 결과 병합 (오버랩 크로스페이드)
            fade_in = overlap_samples if start > 0 else 0
            fade_out = overlap_samples if end < total_samples else 0

            for src_idx in range(num_sources):
                src_audio = sources[0, src_idx].cpu()

                if fade_in > 0:
                    # 페이드 인 적용
                    fade = torch.linspace(0, 1, fade_in)
                    src_audio[:, :fade_in] *= fade

                    # 이전 청크와 크로스페이드
                    all_sources[src_idx, :, start:start + fade_in] += src_audio[:, :fade_in]
                    all_sources[src_idx, :, start + fade_in:end] = src_audio[:, fade_in:]
                else:
                    all_sources[src_idx, :, start:end] = src_audio

            # 다음 청크
            start = end - overlap_samples
            chunk_idx += 1

            # GPU 메모리 정리
            if device != 'cpu':
                torch.cuda.empty_cache() if device == 'cuda' else None

        # 출력 디렉토리 생성
        stem_dir = self.output_dir / self.model / audio_path.stem
        stem_dir.mkdir(parents=True, exist_ok=True)

        # 스템 저장
        stems = {}
        source_names = model.sources

        for i, name in enumerate(source_names):
            stem_path = stem_dir / f"{name}.wav"
            stem_audio = all_sources[i].numpy().T
            sf.write(stem_path, stem_audio, sample_rate)
            stems[name] = stem_path
            logger.info(f"  Saved stem: {name} -> {stem_path}")

        logger.info(f"Chunked separation complete ({chunk_idx} chunks)")
        return stems

    def get_guitar(self, audio_path: Path, use_chunked: bool = None) -> Path:
        """
        기타 스템만 추출

        Args:
            audio_path: 입력 오디오
            use_chunked: 청크 처리 사용 여부 (None=자동 결정, 5분 이상 곡에서 자동 사용)

        Returns:
            기타 스템 파일 경로

        Raises:
            AudioProcessingError: 오디오 처리 오류
            SourceSeparationError: 분리 실패
        """
        import librosa

        audio_path = Path(audio_path)

        if not audio_path.exists():
            raise AudioProcessingError(str(audio_path), reason="파일을 찾을 수 없습니다")

        # 자동 청크 결정: 5분 이상 곡에서 청크 처리 사용
        if use_chunked is None:
            try:
                duration = librosa.get_duration(path=str(audio_path))
                use_chunked = duration > 300  # 5분 이상
                if use_chunked:
                    logger.info(f"Long audio detected ({duration/60:.1f} min), using chunked processing")

                # GPU 메모리 체크 (3분 이상 곡)
                if not use_chunked and duration > 180:
                    if not check_gpu_memory(required_gb=6.0):
                        logger.info("GPU memory low, switching to chunked processing")
                        use_chunked = True

            except Exception as e:
                logger.warning(f"Failed to get audio duration: {e}")
                use_chunked = False

        # 분리 시도 (메모리 에러 시 청크 처리로 폴백)
        try:
            if use_chunked:
                stems = self.separate_chunked(audio_path)
            else:
                stems = self.separate(audio_path)
        except OutOfMemoryError:
            logger.warning("Out of memory, switching to chunked processing...")
            # GPU 메모리 정리
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            # 청크 처리로 재시도
            stems = self.separate_chunked(audio_path)

        # htdemucs_6s는 'guitar' 스템 제공
        if "guitar" in stems:
            return stems["guitar"]

        # 다른 모델은 'other'에 기타가 포함됨
        if "other" in stems:
            logger.warning("Guitar stem not available, using 'other' stem")
            return stems["other"]

        raise SourceSeparationError(
            "기타 또는 other 스템을 찾을 수 없습니다. 모델을 확인하세요.",
            recoverable=False
        )


# 간단한 Python API (Demucs 직접 사용)
class DemucsAPI:
    """Demucs Python API 직접 사용 (subprocess 대신)"""
    
    def __init__(self, model: str = "htdemucs_6s", device: str = "auto"):
        self.model_name = model
        self.device = device
        self._model = None
        
    def load_model(self):
        """모델 로드 (lazy loading)"""
        if self._model is not None:
            return
            
        try:
            import torch
            from demucs.pretrained import get_model
            from demucs.apply import apply_model
            
            self._model = get_model(self.model_name)
            
            if self.device == "auto":
                if torch.cuda.is_available():
                    self.device = "cuda"
                elif torch.backends.mps.is_available():
                    self.device = "mps"
                else:
                    self.device = "cpu"
                
            self._model.to(self.device)
            logger.info(f"Loaded Demucs model: {self.model_name} on {self.device}")
            
        except ImportError:
            logger.error("Demucs not installed. Run: pip install demucs")
            raise
            
    def separate(self, audio_path: Path) -> Dict[str, Path]:
        """Python API로 분리"""
        import torch
        import torchaudio
        from demucs.apply import apply_model
        
        self.load_model()
        
        # 오디오 로드
        audio, sr = torchaudio.load(audio_path)
        
        # 모델 입력 형태로 변환
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
        audio = audio.unsqueeze(0)  # batch dimension
        
        # GPU로 이동
        audio = audio.to(self.device)
        
        # 분리 실행
        with torch.no_grad():
            sources = apply_model(self._model, audio, device=self.device)
            
        # 스템 저장
        output_dir = Path("./separated") / self.model_name / audio_path.stem
        output_dir.mkdir(parents=True, exist_ok=True)
        
        stems = {}
        source_names = self._model.sources
        
        for i, name in enumerate(source_names):
            stem_path = output_dir / f"{name}.wav"
            torchaudio.save(stem_path, sources[0, i].cpu(), sr)
            stems[name] = stem_path
            
        return stems


# CLI 테스트
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python source_separator.py <audio_file>")
        sys.exit(1)
        
    logging.basicConfig(level=logging.INFO)
    separator = SourceSeparator()
    stems = separator.separate(Path(sys.argv[1]))
    
    print("\nSeparated stems:")
    for name, path in stems.items():
        print(f"  {name}: {path}")
