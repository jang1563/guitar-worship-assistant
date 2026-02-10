"""
Tone Analyzer - 기타 톤 특성 분석 (v2.0)

고도화된 분석 기법:
- Spectral Flux: 디스토션/오버드라이브 감지
- MFCC: 음색 특성 분석
- Harmonic-to-Noise Ratio: 게인 스테이징 정밀 분석
- Zero Crossing Rate: 디스토션 정도 측정

이펙트 체인 감지:
- Chorus/Modulation: LFO 패턴 분석
- Compression: 다이나믹 레인지 분석
- Tremolo: 진폭 변조 감지
- Wah: 스펙트럼 피크 이동 감지
"""

from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, field
import logging
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class EffectChain:
    """감지된 이펙트 체인"""
    # Modulation
    has_chorus: bool = False
    chorus_rate_hz: float = 0.0
    chorus_depth: float = 0.0

    # Dynamics
    has_compression: bool = False
    compression_ratio: float = 1.0  # 1.0 = no compression

    # Tremolo
    has_tremolo: bool = False
    tremolo_rate_hz: float = 0.0
    tremolo_depth: float = 0.0

    # Filter
    has_wah: bool = False
    wah_center_freq: float = 0.0

    # Overdrive characteristics
    overdrive_amount: float = 0.0  # 0.0 - 1.0

    def to_dict(self) -> Dict[str, Any]:
        """딕셔너리로 변환"""
        return {
            'chorus': {'active': self.has_chorus, 'rate': self.chorus_rate_hz, 'depth': self.chorus_depth},
            'compression': {'active': self.has_compression, 'ratio': self.compression_ratio},
            'tremolo': {'active': self.has_tremolo, 'rate': self.tremolo_rate_hz, 'depth': self.tremolo_depth},
            'wah': {'active': self.has_wah, 'center_freq': self.wah_center_freq},
            'overdrive': self.overdrive_amount
        }


@dataclass
class ToneProfile:
    """톤 프로필 데이터 (v2.0)"""
    # 필수 필드 (기본값 없음)
    gain_category: str      # Clean, Edge, Crunch, High Gain
    eq_category: str        # Dark, Neutral, Bright, Presence
    has_reverb: bool
    reverb_intensity: float  # 0.0 - 1.0
    has_delay: bool

    # 선택적 필드 (기본값 있음)
    reverb_type: str = "unknown"  # room, plate, hall, spring
    delay_time_ms: Optional[float] = None
    delay_feedback: float = 0.0  # 0.0 - 1.0
    bpm: float = 120.0

    # 상세 수치
    rms_db: float = -20.0
    crest_factor_db: float = 10.0
    spectral_centroid_hz: float = 2000.0

    # v2.0 추가 분석
    spectral_flux: float = 0.0      # 디스토션 지표
    harmonic_ratio: float = 0.0     # 하모닉 비율 (clean=높음)
    zcr: float = 0.0                # Zero Crossing Rate
    mfcc_profile: List[float] = field(default_factory=list)  # MFCC 특성

    # 이펙트 체인
    effects: EffectChain = field(default_factory=EffectChain)

    # 스타일 추정
    style_estimate: str = "unknown"  # hillsong, bethel, traditional, modern
    confidence: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """딕셔너리로 변환"""
        return {
            'gain': self.gain_category,
            'eq': self.eq_category,
            'reverb': {
                'active': self.has_reverb,
                'intensity': self.reverb_intensity,
                'type': self.reverb_type
            },
            'delay': {
                'active': self.has_delay,
                'time_ms': self.delay_time_ms,
                'feedback': self.delay_feedback
            },
            'bpm': self.bpm,
            'effects': self.effects.to_dict(),
            'style': self.style_estimate,
            'confidence': self.confidence,
            'details': {
                'rms_db': self.rms_db,
                'crest_factor_db': self.crest_factor_db,
                'spectral_centroid_hz': self.spectral_centroid_hz,
                'spectral_flux': self.spectral_flux,
                'harmonic_ratio': self.harmonic_ratio,
                'zcr': self.zcr
            }
        }


class ToneAnalyzer:
    """기타 톤 분석기 v2.0"""

    # Gain 카테고리 임계값 (다중 지표 기반)
    GAIN_THRESHOLDS = {
        'clean': {'rms_max': -22, 'flux_max': 0.15, 'zcr_max': 0.1},
        'edge': {'rms_max': -16, 'flux_max': 0.3, 'zcr_max': 0.15},
        'crunch': {'rms_max': -10, 'flux_max': 0.5, 'zcr_max': 0.25},
        'high_gain': {'rms_max': 0, 'flux_max': 1.0, 'zcr_max': 1.0}
    }

    # EQ 카테고리 (Spectral Centroid + Rolloff 조합)
    EQ_THRESHOLDS = {
        'dark': {'centroid_max': 1500, 'rolloff_max': 3000},
        'neutral': {'centroid_max': 2500, 'rolloff_max': 5000},
        'bright': {'centroid_max': 4000, 'rolloff_max': 8000},
        'presence': {'centroid_max': 10000, 'rolloff_max': 15000}
    }

    # 예배 스타일 시그니처 (MFCC 기반)
    STYLE_SIGNATURES = {
        # === 해외 사역단체 ===
        'hillsong': {
            'gain': ['clean', 'edge'],
            'effects': {'reverb': True, 'delay': True, 'chorus': True},
            'eq': ['neutral', 'bright'],
            'reverb_intensity': [0.3, 0.6]
        },
        'bethel': {
            'gain': ['edge', 'crunch'],
            'effects': {'reverb': True, 'delay': True, 'chorus': False},
            'eq': ['bright', 'presence'],
            'reverb_intensity': [0.4, 0.7]
        },
        'traditional': {
            'gain': ['clean'],
            'effects': {'reverb': True, 'delay': False, 'chorus': False},
            'eq': ['dark', 'neutral'],
            'reverb_intensity': [0.2, 0.4]
        },
        'modern': {
            'gain': ['crunch', 'high_gain'],
            'effects': {'reverb': True, 'delay': True, 'chorus': False},
            'eq': ['bright', 'presence']
        },

        # === 한국 사역단체 ===
        'markers': {  # 마커스 워십 - edge + 코러스 + 풍성한 리버브
            'gain': ['edge'],  # 주로 edge 톤
            'effects': {'reverb': True, 'delay': True, 'chorus': True},
            'eq': ['neutral', 'bright'],
            'reverb_intensity': [0.4, 0.8],
            'delay_feedback': [0.3, 0.5]
        },
        'anointing': {  # 어노인팅 - clean/dark + 부드러운 리버브
            'gain': ['clean'],  # 확실히 클린 톤
            'effects': {'reverb': True, 'delay': True, 'chorus': False},
            'eq': ['dark', 'neutral'],  # 어두운 톤
            'reverb_intensity': [0.3, 0.5]
        },
        'welove': {  # 위러브 - edge/crunch + bright + 강한 공간감
            'gain': ['edge', 'crunch'],
            'effects': {'reverb': True, 'delay': True, 'chorus': True},
            'eq': ['bright', 'presence'],
            'reverb_intensity': [0.4, 0.7],
            'delay_feedback': [0.3, 0.6]
        },
        'ywam': {  # 예수전도단 - clean/전통적 + 미니멀 이펙트
            'gain': ['clean', 'edge'],
            'effects': {'reverb': True, 'delay': False, 'chorus': False},
            'eq': ['dark', 'neutral'],
            'reverb_intensity': [0.2, 0.4]
        },
        'teamlook': {  # 팀룩 - edge/crunch + 모던 + 딜레이
            'gain': ['edge', 'crunch'],
            'effects': {'reverb': True, 'delay': True, 'chorus': False},
            'eq': ['bright', 'presence'],
            'reverb_intensity': [0.3, 0.6]
        },
        'iworship': {  # 아이워십 - clean/edge + 코러스
            'gain': ['clean', 'edge'],
            'effects': {'reverb': True, 'delay': True, 'chorus': True},
            'eq': ['bright'],
            'reverb_intensity': [0.35, 0.6]
        },
        'gcn': {  # 경배와찬양 - edge + neutral + 전통적
            'gain': ['clean', 'edge'],
            'effects': {'reverb': True, 'delay': True, 'chorus': False},
            'eq': ['neutral'],
            'reverb_intensity': [0.3, 0.5]
        }
    }

    def __init__(self, sr: int = 44100):
        self.sr = sr

    def analyze(self, audio_path: Path) -> ToneProfile:
        """
        오디오 파일 분석 (v2.0)

        Args:
            audio_path: 오디오 파일 경로

        Returns:
            ToneProfile 객체
        """
        import librosa

        # 오디오 로드
        y, sr = librosa.load(audio_path, sr=self.sr, mono=True)

        logger.info(f"Analyzing: {audio_path}")

        # === 기본 분석 ===
        gain_info = self._analyze_gain_advanced(y, sr)
        eq_info = self._analyze_eq_advanced(y, sr)
        reverb_info = self._analyze_reverb_advanced(y, sr)
        delay_info = self._analyze_delay_advanced(y, sr)
        bpm = self._analyze_tempo(y, sr)

        # === 고급 분석 ===
        mfcc_profile = self._analyze_mfcc(y, sr)

        # === 이펙트 체인 감지 ===
        effects = self._detect_effect_chain(y, sr)

        # === 분류 ===
        gain_category = self._classify_gain_advanced(gain_info)
        eq_category = self._classify_eq_advanced(eq_info)

        # 프로필 생성
        profile = ToneProfile(
            gain_category=gain_category,
            eq_category=eq_category,
            has_reverb=reverb_info['has_reverb'],
            reverb_intensity=reverb_info['intensity'],
            reverb_type=reverb_info['type'],
            has_delay=delay_info['has_delay'],
            delay_time_ms=delay_info['delay_time_ms'],
            delay_feedback=delay_info['feedback'],
            bpm=bpm,
            rms_db=gain_info['rms_db'],
            crest_factor_db=gain_info['crest_factor_db'],
            spectral_centroid_hz=eq_info['spectral_centroid'],
            spectral_flux=gain_info['spectral_flux'],
            harmonic_ratio=gain_info['harmonic_ratio'],
            zcr=gain_info['zcr'],
            mfcc_profile=mfcc_profile,
            effects=effects
        )

        # 스타일 추정
        profile.style_estimate, profile.confidence = self._estimate_style(profile)

        logger.info(f"Tone Profile: {gain_category}, {eq_category}, "
                   f"reverb={reverb_info['has_reverb']}, delay={delay_info['has_delay']}, "
                   f"style={profile.style_estimate} ({profile.confidence:.0%})")

        return profile

    def _analyze_gain_advanced(self, y: np.ndarray, sr: int) -> Dict[str, float]:
        """고급 Gain 분석"""
        import librosa

        # RMS 계산
        rms = librosa.feature.rms(y=y)[0]
        rms_mean = np.mean(rms)
        rms_db = 20 * np.log10(rms_mean + 1e-10)

        # Crest Factor (Peak / RMS) - 다이나믹스 지표
        peak = np.max(np.abs(y))
        crest_factor = peak / (rms_mean + 1e-10)
        crest_factor_db = 20 * np.log10(crest_factor + 1e-10)

        # Spectral Flux - 디스토션/오버드라이브 지표
        S = np.abs(librosa.stft(y))
        spectral_flux = np.mean(np.sqrt(np.sum(np.diff(S, axis=1)**2, axis=0)))
        spectral_flux_norm = min(spectral_flux / 100, 1.0)  # 정규화

        # Zero Crossing Rate - 고주파 왜곡 지표
        zcr = librosa.feature.zero_crossing_rate(y)[0]
        zcr_mean = np.mean(zcr)

        # Harmonic-to-Noise Ratio 추정
        harmonic, percussive = librosa.effects.hpss(y)
        harmonic_energy = np.sum(harmonic**2)
        total_energy = np.sum(y**2) + 1e-10
        harmonic_ratio = harmonic_energy / total_energy

        return {
            'rms_db': rms_db,
            'crest_factor_db': crest_factor_db,
            'spectral_flux': spectral_flux_norm,
            'zcr': zcr_mean,
            'harmonic_ratio': harmonic_ratio
        }

    def _analyze_eq_advanced(self, y: np.ndarray, sr: int) -> Dict[str, float]:
        """고급 EQ 분석"""
        import librosa

        # Spectral Centroid (무게중심 주파수)
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        centroid_mean = np.mean(centroid)

        # Spectral Rolloff (에너지 85% 지점)
        rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)[0]
        rolloff_mean = np.mean(rolloff)

        # Spectral Bandwidth
        bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
        bandwidth_mean = np.mean(bandwidth)

        # Spectral Contrast (밴드별 에너지 차이)
        contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
        contrast_mean = np.mean(contrast, axis=1)

        # 저역/중역/고역 비율
        S = np.abs(librosa.stft(y))
        freqs = librosa.fft_frequencies(sr=sr)

        low_mask = freqs < 300
        mid_mask = (freqs >= 300) & (freqs < 2000)
        high_mask = freqs >= 2000

        total_energy = np.sum(S) + 1e-10
        low_ratio = np.sum(S[low_mask]) / total_energy
        mid_ratio = np.sum(S[mid_mask]) / total_energy
        high_ratio = np.sum(S[high_mask]) / total_energy

        return {
            'spectral_centroid': centroid_mean,
            'spectral_rolloff': rolloff_mean,
            'spectral_bandwidth': bandwidth_mean,
            'spectral_contrast': contrast_mean.tolist(),
            'low_ratio': low_ratio,
            'mid_ratio': mid_ratio,
            'high_ratio': high_ratio
        }

    def _analyze_reverb_advanced(self, y: np.ndarray, sr: int) -> Dict[str, Any]:
        """고급 리버브 분석 (v2.0 - 분리된 오디오에 최적화)"""
        import librosa

        # 샘플 길이 제한
        analysis_length = min(len(y), sr * 5)  # 최대 5초로 확장
        y_sample = y[:analysis_length]

        reverb_score = 0.0
        methods_used = []

        # === 방법 1: 자기상관 감쇠 (기존) ===
        autocorr = np.correlate(y_sample[:sr*3], y_sample[:sr*3], mode='full')
        autocorr = autocorr[len(autocorr)//2:]
        autocorr = autocorr / (autocorr[0] + 1e-10)

        # 더 관대한 감쇠 임계값 사용
        decay_threshold = 0.01  # 0.001에서 0.01로 완화 (-40dB)
        decay_idx = np.argmax(autocorr < decay_threshold)
        if decay_idx == 0:
            decay_idx = len(autocorr) - 1
        decay_time = decay_idx / sr

        if decay_time > 0.15:  # 0.2에서 0.15로 완화
            reverb_score += 0.4
            methods_used.append('autocorr')

        # === 방법 2: 스펙트럼 확산 (리버브는 주파수 스미어링 유발) ===
        try:
            spectral_bw = librosa.feature.spectral_bandwidth(y=y_sample, sr=sr)
            bw_std = np.std(spectral_bw)
            bw_mean = np.mean(spectral_bw)

            # 리버브가 있으면 bandwidth 변동이 적음 (일정한 확산)
            if bw_std / (bw_mean + 1e-10) < 0.5:  # 낮은 변동 계수
                reverb_score += 0.2
                methods_used.append('spectral_bw')
        except Exception:
            pass

        # === 방법 3: 에너지 감쇠 곡선 (노트 끝 분석) ===
        try:
            # RMS 에너지 계산
            rms = librosa.feature.rms(y=y_sample, frame_length=2048, hop_length=512)[0]

            # 에너지가 빠르게 떨어지지 않는 구간 찾기
            if len(rms) > 10:
                # 감쇠 기울기 분석
                decay_windows = []
                for i in range(len(rms) - 5):
                    if rms[i] > 0.1 * np.max(rms):  # 유의미한 에너지
                        decay_rate = (rms[i+5] / (rms[i] + 1e-10))
                        decay_windows.append(decay_rate)

                if decay_windows:
                    avg_decay = np.mean(decay_windows)
                    # 리버브가 있으면 감쇠가 느림 (decay_rate이 높음)
                    if avg_decay > 0.6:
                        reverb_score += 0.3
                        methods_used.append('energy_decay')
        except Exception:
            pass

        # === 방법 4: 고주파 대역 분석 (리버브는 고주파를 부드럽게 함) ===
        try:
            S = np.abs(librosa.stft(y_sample))
            freqs = librosa.fft_frequencies(sr=sr)

            # 8kHz 이상 고주파 대역
            high_freq_mask = freqs > 8000
            high_energy = np.mean(S[high_freq_mask, :])
            total_energy = np.mean(S) + 1e-10

            # 리버브가 있으면 고주파 비율이 낮음
            high_ratio = high_energy / total_energy
            if high_ratio < 0.15:  # 고주파가 15% 미만
                reverb_score += 0.2
                methods_used.append('high_freq')
        except Exception:
            pass

        # 최종 판정
        has_reverb = reverb_score >= 0.4  # 2개 이상의 방법에서 감지

        # 리버브 타입 추정
        if has_reverb:
            if decay_time < 0.4:
                reverb_type = "room"
            elif decay_time < 0.8:
                reverb_type = "plate"
            elif decay_time < 1.5:
                reverb_type = "hall"
            else:
                reverb_type = "cathedral"
        else:
            reverb_type = "none"

        # 강도 계산
        intensity = min(reverb_score, 1.0)

        return {
            'has_reverb': has_reverb,
            'intensity': intensity if has_reverb else 0.0,
            'decay_time': decay_time,
            'type': reverb_type,
            'detection_methods': methods_used
        }

    def _analyze_delay_advanced(self, y: np.ndarray, sr: int) -> Dict[str, Any]:
        """고급 딜레이 분석 (v2.0 - 분리된 오디오에 최적화)"""
        from scipy import signal
        import librosa

        # 50ms ~ 1000ms 범위로 확장 (더 짧고 긴 딜레이도 감지)
        min_delay_samples = int(0.05 * sr)
        max_delay_samples = int(1.0 * sr)

        if len(y) < max_delay_samples * 2:
            return {'has_delay': False, 'delay_time_ms': None, 'feedback': 0.0}

        delay_score = 0.0
        detected_delay_ms = None
        feedback = 0.0
        methods_used = []

        # === 방법 1: 엔벨로프 자기상관 (기존, 임계값 완화) ===
        try:
            envelope = np.abs(signal.hilbert(y[:sr * 3]))

            autocorr = np.correlate(envelope, envelope, mode='full')
            autocorr = autocorr[len(autocorr)//2:]
            autocorr = autocorr / (autocorr[0] + 1e-10)

            search_range = autocorr[min_delay_samples:max_delay_samples]

            # 더 관대한 피크 감지 파라미터
            peaks, properties = signal.find_peaks(
                search_range,
                height=0.05,  # 0.1에서 0.05로 완화 (5% 상관)
                distance=int(0.03 * sr),  # 30ms 간격으로 완화
                prominence=0.02  # 0.05에서 0.02로 완화
            )

            if len(peaks) > 0:
                best_peak_idx = np.argmax(properties['prominences'])
                delay_samples = peaks[best_peak_idx] + min_delay_samples
                detected_delay_ms = (delay_samples / sr) * 1000

                peak_height = search_range[peaks[best_peak_idx]]
                delay_score += 0.5 if peak_height > 0.1 else 0.3
                methods_used.append('envelope_autocorr')

                if len(peaks) > 1:
                    second_peak_height = search_range[peaks[1]]
                    feedback = min(second_peak_height / (peak_height + 1e-10), 0.9)
        except Exception:
            pass

        # === 방법 2: 스펙트럼 플럭스 패턴 (리듬 패턴 감지) ===
        try:
            # 온셋 강도 계산
            onset_env = librosa.onset.onset_strength(y=y[:sr*5], sr=sr)

            if len(onset_env) > 20:
                # 온셋 간격 분석
                onset_autocorr = np.correlate(onset_env, onset_env, mode='full')
                onset_autocorr = onset_autocorr[len(onset_autocorr)//2:]
                onset_autocorr = onset_autocorr / (onset_autocorr[0] + 1e-10)

                # 일정한 간격의 반복 패턴 찾기
                hop_length = 512
                frames_per_100ms = int(0.1 * sr / hop_length)
                frames_per_800ms = int(0.8 * sr / hop_length)

                if frames_per_800ms < len(onset_autocorr):
                    onset_range = onset_autocorr[frames_per_100ms:frames_per_800ms]
                    onset_peaks, _ = signal.find_peaks(onset_range, height=0.1, prominence=0.05)

                    if len(onset_peaks) > 0:
                        delay_score += 0.3
                        methods_used.append('onset_pattern')

                        if detected_delay_ms is None:
                            best_onset_peak = onset_peaks[np.argmax(onset_range[onset_peaks])]
                            detected_delay_ms = ((best_onset_peak + frames_per_100ms) * hop_length / sr) * 1000
        except Exception:
            pass

        # === 방법 3: 템포럴 블러 감지 (딜레이는 시간적 번짐 유발) ===
        try:
            # RMS 에너지의 스무딩 정도 분석
            rms = librosa.feature.rms(y=y[:sr*3], frame_length=1024, hop_length=256)[0]

            # 급격한 변화 vs 완만한 변화
            rms_diff = np.abs(np.diff(rms))
            smoothness = 1.0 - (np.mean(rms_diff) / (np.max(rms_diff) + 1e-10))

            # 딜레이가 있으면 변화가 더 완만함
            if smoothness > 0.7:
                delay_score += 0.2
                methods_used.append('temporal_blur')
        except Exception:
            pass

        # 최종 판정
        has_delay = delay_score >= 0.4

        # 기본값 설정
        if detected_delay_ms is None:
            detected_delay_ms = 0.0
        elif not has_delay:
            detected_delay_ms = None

        return {
            'has_delay': has_delay,
            'delay_time_ms': detected_delay_ms if has_delay else None,
            'feedback': feedback,
            'detection_methods': methods_used
        }

    def _analyze_mfcc(self, y: np.ndarray, sr: int) -> List[float]:
        """MFCC 분석 - 음색 특성"""
        import librosa

        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        mfcc_mean = np.mean(mfcc, axis=1)

        return mfcc_mean.tolist()

    def _analyze_tempo(self, y: np.ndarray, sr: int) -> float:
        """템포 분석"""
        import librosa

        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        return float(tempo) if not hasattr(tempo, '__len__') else float(tempo[0])

    def _detect_effect_chain(self, y: np.ndarray, sr: int) -> EffectChain:
        """이펙트 체인 감지"""
        effects = EffectChain()

        # === 코러스/모듈레이션 감지 ===
        effects.has_chorus, effects.chorus_rate_hz, effects.chorus_depth = \
            self._detect_chorus(y, sr)

        # === 컴프레서 감지 ===
        effects.has_compression, effects.compression_ratio = \
            self._detect_compression(y)

        # === 트레몰로 감지 ===
        effects.has_tremolo, effects.tremolo_rate_hz, effects.tremolo_depth = \
            self._detect_tremolo(y, sr)

        # === 와우 감지 ===
        effects.has_wah, effects.wah_center_freq = \
            self._detect_wah(y, sr)

        # === 오버드라이브 양 ===
        effects.overdrive_amount = self._estimate_overdrive(y, sr)

        return effects

    def _detect_chorus(self, y: np.ndarray, sr: int) -> Tuple[bool, float, float]:
        """코러스/모듈레이션 감지"""
        import librosa
        from scipy import signal

        # 스펙트로그램에서 시간에 따른 피치 변동 분석
        hop_length = 512
        S = np.abs(librosa.stft(y, hop_length=hop_length))

        # 스펙트럼 무게중심의 시간 변화
        centroid = librosa.feature.spectral_centroid(S=S, sr=sr)[0]

        # 저주파 변동 분석 (0.5 ~ 10 Hz = 코러스 LFO 범위)
        centroid_detrended = centroid - np.mean(centroid)

        # FFT로 LFO 주파수 찾기
        frame_rate = sr / hop_length
        fft_result = np.abs(np.fft.rfft(centroid_detrended))
        freqs = np.fft.rfftfreq(len(centroid_detrended), 1/frame_rate)

        # 0.5 ~ 10 Hz 범위
        lfo_mask = (freqs >= 0.5) & (freqs <= 10)
        if not np.any(lfo_mask):
            return False, 0.0, 0.0

        lfo_fft = fft_result[lfo_mask]
        lfo_freqs = freqs[lfo_mask]

        # 가장 강한 LFO 주파수
        if len(lfo_fft) > 0:
            max_idx = np.argmax(lfo_fft)
            lfo_rate = lfo_freqs[max_idx]
            lfo_strength = lfo_fft[max_idx] / (np.mean(fft_result) + 1e-10)

            # 강도가 임계값 이상이면 코러스 있음
            # 예배 기타의 코러스는 미묘할 수 있으므로 임계값을 낮춤
            if lfo_strength > 12.0 and 0.8 <= lfo_rate <= 6.0:
                # 코러스 LFO는 보통 0.8~6Hz 범위
                depth = min((lfo_strength - 12) / 40, 1.0)
                return True, lfo_rate, depth
            # 매우 미묘한 코러스도 감지 (예배 기타에서 흔함)
            elif lfo_strength > 6.0 and 1.0 <= lfo_rate <= 4.0:
                depth = min((lfo_strength - 6) / 50, 0.5)
                return True, lfo_rate, depth

        return False, 0.0, 0.0

    def _detect_compression(self, y: np.ndarray) -> Tuple[bool, float]:
        """컴프레서 감지"""
        import librosa

        # RMS 분석
        rms = librosa.feature.rms(y=y)[0]

        # 다이나믹 레인지 계산
        rms_db = 20 * np.log10(rms + 1e-10)
        dynamic_range = np.percentile(rms_db, 95) - np.percentile(rms_db, 5)

        # 일반적인 기타는 20dB 이상 다이나믹 레인지
        # 압축된 시그널은 10dB 이하
        if dynamic_range < 15:
            # 압축비 추정: 20dB / actual_range
            compression_ratio = 20 / (dynamic_range + 1)
            return True, min(compression_ratio, 10.0)

        return False, 1.0

    def _detect_tremolo(self, y: np.ndarray, sr: int) -> Tuple[bool, float, float]:
        """트레몰로 감지"""
        from scipy import signal

        # 엔벨로프 추출
        envelope = np.abs(signal.hilbert(y))

        # 저역 통과 필터링 (20Hz 이하)
        sos = signal.butter(4, 20, 'low', fs=sr, output='sos')
        envelope_lp = signal.sosfilt(sos, envelope)

        # 서브샘플링
        subsample_factor = sr // 100
        envelope_sub = envelope_lp[::subsample_factor]
        sub_sr = sr / subsample_factor

        # FFT로 트레몰로 주파수 찾기 (2 ~ 15 Hz)
        envelope_detrended = envelope_sub - np.mean(envelope_sub)
        fft_result = np.abs(np.fft.rfft(envelope_detrended))
        freqs = np.fft.rfftfreq(len(envelope_detrended), 1/sub_sr)

        trem_mask = (freqs >= 2) & (freqs <= 15)
        if not np.any(trem_mask):
            return False, 0.0, 0.0

        trem_fft = fft_result[trem_mask]
        trem_freqs = freqs[trem_mask]

        if len(trem_fft) > 0:
            max_idx = np.argmax(trem_fft)
            trem_rate = trem_freqs[max_idx]
            trem_strength = trem_fft[max_idx] / (np.mean(fft_result) + 1e-10)

            if trem_strength > 3.0:
                depth = min(trem_strength / 20, 1.0)
                return True, trem_rate, depth

        return False, 0.0, 0.0

    def _detect_wah(self, y: np.ndarray, sr: int) -> Tuple[bool, float]:
        """와우 페달 감지"""
        import librosa

        # 스펙트럼 피크 추적
        S = np.abs(librosa.stft(y))

        # 각 프레임에서 최대 에너지 주파수 찾기
        freqs = librosa.fft_frequencies(sr=sr)
        peak_freqs = freqs[np.argmax(S, axis=0)]

        # 400 ~ 2500 Hz 범위 필터링 (와우 범위)
        wah_range_mask = (peak_freqs >= 400) & (peak_freqs <= 2500)
        wah_freqs = peak_freqs[wah_range_mask]

        if len(wah_freqs) < 10:
            return False, 0.0

        # 주파수 변동 분석
        freq_std = np.std(wah_freqs)
        freq_range = np.max(wah_freqs) - np.min(wah_freqs)

        # 와우는 큰 주파수 스윕 특성
        if freq_range > 500 and freq_std > 200:
            center_freq = np.mean(wah_freqs)
            return True, center_freq

        return False, 0.0

    def _estimate_overdrive(self, y: np.ndarray, sr: int) -> float:
        """오버드라이브 양 추정"""
        import librosa

        # THD (Total Harmonic Distortion) 추정
        S = np.abs(librosa.stft(y))
        freqs = librosa.fft_frequencies(sr=sr)

        # 기본 주파수 범위 (80 ~ 1000 Hz)
        fundamental_mask = (freqs >= 80) & (freqs <= 1000)
        harmonic_mask = (freqs > 1000) & (freqs <= 8000)

        fundamental_energy = np.sum(S[fundamental_mask]**2)
        harmonic_energy = np.sum(S[harmonic_mask]**2)

        # THD 비율
        if fundamental_energy > 0:
            thd = harmonic_energy / fundamental_energy
            # 정규화 (0 ~ 1)
            overdrive = min(thd / 2, 1.0)
            return overdrive

        return 0.0

    def _classify_gain_advanced(self, gain_info: Dict[str, float]) -> str:
        """고급 Gain 분류 (v2.2 - 예배 기타 최적화)"""
        rms_db = gain_info['rms_db']
        flux = gain_info['spectral_flux']
        zcr = gain_info['zcr']
        harmonic_ratio = gain_info['harmonic_ratio']

        # 점수 기반 분류
        scores = {
            'clean': 0,
            'edge': 0,
            'crunch': 0,
            'high_gain': 0
        }

        # RMS 기반 점수 (예배 기타: -25 ~ -15 dB 범위가 일반적)
        if rms_db < -24:
            scores['clean'] += 3
        elif rms_db < -19:
            # 예배 기타의 전형적인 edge 영역
            scores['edge'] += 2.5
            scores['clean'] += 1
        elif rms_db < -13:
            scores['crunch'] += 2
            scores['edge'] += 1.5
        else:
            scores['high_gain'] += 3

        # Spectral Flux 기반 (예배 기타는 flux가 낮음)
        if flux < 0.12:
            scores['clean'] += 2
        elif flux < 0.22:
            # 예배 edge는 중간 flux
            scores['edge'] += 2.5
        elif flux < 0.40:
            scores['crunch'] += 2
            scores['edge'] += 0.5
        else:
            scores['high_gain'] += 2

        # ZCR 기반 (예배 기타는 ZCR이 낮음)
        if zcr < 0.05:
            scores['clean'] += 1.5
        elif zcr < 0.09:
            # 예배 edge 영역
            scores['edge'] += 2
        elif zcr < 0.15:
            scores['crunch'] += 1.5
        else:
            scores['high_gain'] += 1.5

        # Harmonic Ratio 기반 (예배 기타는 높은 하모닉 비율)
        if harmonic_ratio > 0.70:
            scores['clean'] += 2.5
        elif harmonic_ratio > 0.55:
            # 예배 edge도 높은 하모닉 비율 유지
            scores['edge'] += 2.5
        elif harmonic_ratio > 0.40:
            scores['crunch'] += 2
        else:
            scores['high_gain'] += 2

        return max(scores, key=scores.get)

    def _classify_eq_advanced(self, eq_info: Dict[str, float]) -> str:
        """고급 EQ 분류"""
        centroid = eq_info['spectral_centroid']
        rolloff = eq_info['spectral_rolloff']
        high_ratio = eq_info['high_ratio']

        # 복합 점수
        if centroid < 1500 and rolloff < 4000:
            return 'dark'
        elif centroid < 2500 and high_ratio < 0.3:
            return 'neutral'
        elif centroid < 4000:
            return 'bright'
        else:
            return 'presence'

    def _estimate_style(self, profile: ToneProfile) -> Tuple[str, float]:
        """예배 스타일 추정 (v3.0 - 한국 사역단체별 고유 특성)"""
        scores = {}

        # 한국 스타일 목록
        korean_styles = ['markers', 'anointing', 'welove', 'ywam', 'teamlook', 'iworship', 'gcn']

        for style, signature in self.STYLE_SIGNATURES.items():
            score = 0
            max_score = 0

            # === 기본 매칭 ===

            # Gain 매칭 (가중치: 3) - 중요도 증가
            max_score += 3
            if profile.gain_category in signature['gain']:
                score += 3
            elif profile.gain_category == 'edge' and 'clean' in signature['gain']:
                # edge와 clean은 가까우므로 부분 점수
                score += 1

            # EQ 매칭 (가중치: 2)
            max_score += 2
            if profile.eq_category in signature['eq']:
                score += 2
            else:
                # 비슷한 EQ 카테고리면 부분 점수
                eq_neighbors = {
                    'dark': ['neutral'],
                    'neutral': ['dark', 'bright'],
                    'bright': ['neutral', 'presence'],
                    'presence': ['bright']
                }
                if profile.eq_category in eq_neighbors and \
                   any(eq in signature['eq'] for eq in eq_neighbors.get(profile.eq_category, [])):
                    score += 1

            # Effects 매칭 (가중치: 각 1.5)
            for effect, expected in signature['effects'].items():
                max_score += 1.5
                if effect == 'reverb':
                    if profile.has_reverb == expected:
                        score += 1.5
                elif effect == 'delay':
                    if profile.has_delay == expected:
                        score += 1.5
                elif effect == 'chorus':
                    if profile.effects.has_chorus == expected:
                        score += 1.5

            # === 한국 스타일별 고유 특성 (max_score에 포함) ===

            if style in korean_styles:
                # 각 스타일별 차별화 포인트 (가중치: 4.5 - 더 세분화된 점수)
                max_score += 4.5

                if style == 'markers':
                    # 마커스: edge + 풍성한 공간계 + 앰비언트 사운드
                    # 핵심 특징: edge + 코러스 + 리버브 조합
                    if profile.gain_category == 'edge' and profile.effects.has_chorus:
                        score += 3.0  # 마커스의 핵심: edge + 코러스 (강력한 시그니처)
                    elif profile.gain_category == 'edge' and profile.reverb_intensity >= 0.4:
                        score += 2.0  # edge + 풍성한 리버브
                    if profile.has_reverb and profile.has_delay:
                        score += 1.0  # 공간감 이펙트 조합
                    if profile.harmonic_ratio > 0.55:
                        score += 0.5  # 깔끔한 톤 (높은 하모닉)

                elif style == 'anointing':
                    # 어노인팅: clean/dark + 부드러운 사운드 + 코러스 없음
                    # 특징: 매우 클린한 톤, 어두운 EQ, 하모닉 풍부
                    if profile.gain_category == 'clean' and profile.eq_category in ['dark', 'neutral']:
                        score += 2
                    if profile.gain_category == 'clean' and not profile.effects.has_chorus:
                        score += 1.5
                    if profile.harmonic_ratio > 0.65:  # 높은 하모닉 = 클린 톤
                        score += 1.0

                elif style == 'welove':
                    # 위러브: edge/crunch + bright + 강한 공간감
                    # 특징: 다이나믹한 사운드, 강한 딜레이, 코러스 사용
                    if profile.gain_category in ['edge', 'crunch'] and profile.eq_category in ['bright', 'presence']:
                        score += 2
                    if profile.gain_category == 'crunch':
                        score += 1.0
                    if profile.effects.has_chorus and profile.has_delay:
                        score += 1.0  # 코러스 + 딜레이 조합
                    if profile.delay_feedback > 0.3:
                        score += 0.5

                elif style == 'ywam':
                    # 예수전도단: clean/traditional + 미니멀 이펙트
                    # 특징: 클린 톤, 낮은 리버브, 딜레이 적음
                    if profile.gain_category == 'clean' and not profile.has_delay:
                        score += 2
                    if profile.gain_category == 'clean' and profile.eq_category in ['dark', 'neutral']:
                        score += 1.5
                    if not profile.effects.has_chorus and profile.reverb_intensity < 0.4:
                        score += 1.0

                elif style == 'teamlook':
                    # 팀룩: crunch 중심 + presence EQ + 드라이한 사운드
                    # 특징: 낮은 리버브 강도, 코러스 없음, crunch/edge gain
                    if profile.gain_category == 'crunch':
                        score += 1.5  # 팀룩은 crunch 선호
                    if profile.eq_category in ['bright', 'presence'] and profile.gain_category != 'clean':
                        score += 1.0  # 밝고 강렬한 톤
                    if not profile.effects.has_chorus and profile.reverb_intensity < 0.4:
                        score += 1.0  # 드라이한 사운드 (코러스 없음 + 낮은 리버브)
                    if profile.reverb_type == 'room':
                        score += 0.5  # room 리버브 선호

                elif style == 'iworship':
                    # 아이워십: clean/edge + 코러스 + 모던 앰비언트
                    # 특징: 코러스 + 리버브 조합, 밝은 톤
                    if profile.gain_category in ['clean', 'edge'] and profile.effects.has_chorus:
                        score += 2
                    if profile.eq_category == 'bright' and profile.reverb_intensity >= 0.35:
                        score += 1.5
                    if profile.reverb_type in ['glitz', 'hall']:
                        score += 1.0

                elif style == 'gcn':
                    # 경배와찬양: edge + neutral + 전통적
                    # 특징: 코러스 없음, neutral EQ, 전통적 사운드
                    if profile.gain_category in ['clean', 'edge'] and not profile.effects.has_chorus:
                        score += 2
                    if profile.eq_category == 'neutral':
                        score += 1.5
                    if 0.3 <= profile.reverb_intensity <= 0.5:
                        score += 1.0  # 적당한 리버브

            # === 리버브/딜레이 강도 매칭 (있는 경우만) ===
            if 'reverb_intensity' in signature and profile.has_reverb:
                max_score += 1
                min_intensity, max_intensity = signature['reverb_intensity']
                if min_intensity <= profile.reverb_intensity <= max_intensity:
                    score += 1
                elif abs(profile.reverb_intensity - (min_intensity + max_intensity) / 2) < 0.2:
                    score += 0.5

            if 'delay_feedback' in signature and profile.has_delay:
                max_score += 1
                min_fb, max_fb = signature['delay_feedback']
                if min_fb <= profile.delay_feedback <= max_fb:
                    score += 1

            # 정규화된 점수 계산 (최대 1.0)
            scores[style] = min(1.0, score / max_score) if max_score > 0 else 0

        # 상위 스타일들 정렬
        sorted_styles = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        best_style, best_score = sorted_styles[0]

        # 한국 스타일 우선순위 (구체적인 것부터)
        korean_priority = ['markers', 'anointing', 'welove', 'ywam', 'teamlook', 'iworship', 'gcn']

        # 점수가 비슷한 경우 (10% 이내) 한국 스타일 우선
        if len(sorted_styles) > 1:
            # 상위 5개 스타일 중 점수 차이가 10% 이내인 것들
            top_candidates = [(s, sc) for s, sc in sorted_styles[:5] if best_score - sc < 0.10]

            if len(top_candidates) > 1:
                # 한국 스타일 중 가장 높은 점수를 가진 것 선택
                for priority_style in korean_priority:
                    for candidate, candidate_score in top_candidates:
                        if candidate == priority_style:
                            best_style = candidate
                            best_score = candidate_score
                            return best_style, min(1.0, best_score)

        return best_style, min(1.0, best_score)


# CLI 테스트
if __name__ == "__main__":
    import sys
    import librosa

    if len(sys.argv) < 2:
        print("Usage: python tone_analyzer.py <audio_file>")
        sys.exit(1)

    logging.basicConfig(level=logging.INFO)

    analyzer = ToneAnalyzer()
    profile = analyzer.analyze(Path(sys.argv[1]))

    print("\n" + "=" * 50)
    print("🎸 Tone Profile v2.0")
    print("=" * 50)

    print(f"\n📊 기본 분석:")
    print(f"   Gain: {profile.gain_category}")
    print(f"   EQ: {profile.eq_category}")
    print(f"   BPM: {profile.bpm:.0f}")

    print(f"\n🔊 공간계 이펙트:")
    print(f"   Reverb: {'✓' if profile.has_reverb else '✗'} "
          f"({profile.reverb_type}, {profile.reverb_intensity:.0%})")
    print(f"   Delay: {'✓' if profile.has_delay else '✗'}"
          + (f" ({profile.delay_time_ms:.0f}ms, FB: {profile.delay_feedback:.0%})"
             if profile.delay_time_ms else ""))

    print(f"\n🎛️ 이펙트 체인:")
    print(f"   Chorus: {'✓' if profile.effects.has_chorus else '✗'}"
          + (f" ({profile.effects.chorus_rate_hz:.1f}Hz)" if profile.effects.has_chorus else ""))
    print(f"   Compression: {'✓' if profile.effects.has_compression else '✗'}"
          + (f" (ratio: {profile.effects.compression_ratio:.1f}:1)" if profile.effects.has_compression else ""))
    print(f"   Tremolo: {'✓' if profile.effects.has_tremolo else '✗'}"
          + (f" ({profile.effects.tremolo_rate_hz:.1f}Hz)" if profile.effects.has_tremolo else ""))
    print(f"   Wah: {'✓' if profile.effects.has_wah else '✗'}")
    print(f"   Overdrive: {profile.effects.overdrive_amount:.0%}")

    print(f"\n🎵 스타일 추정:")
    print(f"   {profile.style_estimate.upper()} (신뢰도: {profile.confidence:.0%})")

    print(f"\n📈 상세 수치:")
    print(f"   RMS: {profile.rms_db:.1f} dB")
    print(f"   Crest Factor: {profile.crest_factor_db:.1f} dB")
    print(f"   Spectral Centroid: {profile.spectral_centroid_hz:.0f} Hz")
    print(f"   Spectral Flux: {profile.spectral_flux:.3f}")
    print(f"   Harmonic Ratio: {profile.harmonic_ratio:.2f}")
    print(f"   ZCR: {profile.zcr:.4f}")
