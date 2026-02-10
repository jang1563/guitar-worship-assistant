# Guitar Worship Assistant - Claude Code 개발 지침서

## 프로젝트 개요
YouTube 영상에서 기타 트랙을 추출하여 TAB 악보를 생성하고, POD Go 프리셋을 추천하는 한국 CCM 예배 기타리스트용 도구.

## 핵심 기술 스택
- **Audio Extraction**: yt-dlp (YouTube → WAV)
- **Source Separation**: Demucs htdemucs_6s (밴드 → 기타 분리)
- **Pitch → MIDI**: hf-midi-transcription (Xavier Riley's GAPS 모델, 기타 특화)
- **MIDI → TAB**: music21 + pyguitarpro (운지법 최적화)
- **Tone Analysis**: librosa (톤 특성 분석)
- **Output**: Guitar Pro 5 (.gp5), PDF, POD Go 프리셋 가이드

## 개발 우선순위
1. **Phase 1**: 기본 파이프라인 (YouTube → 기타 분리 → MIDI)
2. **Phase 2**: TAB 생성 (MIDI → 운지법 최적화 → GP5)
3. **Phase 3**: 톤 분석 + POD Go 매핑
4. **Phase 4**: UI 통합 (Gradio/CLI)

## 개발 환경 요구사항

### Conda 환경 (필수)
```bash
# 반드시 이 conda 환경 사용
source /Users/jak4013/miniconda3-arm64/etc/profile.d/conda.sh
conda activate guitar-worship

# 또는 단축 명령
source /Users/jak4013/miniconda3-arm64/etc/profile.d/conda.sh && conda activate guitar-worship
```

### Python 버전
- **권장**: Python 3.10 또는 3.11
- PyTorch가 공식 지원하는 안정 버전 사용 필수
- Python 3.14 등 최신 실험 버전은 호환성 문제 발생 가능

### GPU 지원
| 환경 | 백엔드 | 비고 |
|------|--------|------|
| Apple Silicon (M1/M2/M3) | MPS | `torch.backends.mps` |
| NVIDIA GPU | CUDA | `torch.cuda` |
| CPU Only | CPU | 느리지만 작동 |

## 핵심 파일 구조
```
guitar-worship-assistant/
├── CLAUDE.md              # 이 파일
├── pyproject.toml         # 패키지 설정
├── requirements.txt       # 의존성
├── src/
│   ├── __init__.py
│   ├── audio_extractor.py    # YouTube → WAV
│   ├── source_separator.py   # Demucs 기타 분리 (MPS 지원)
│   ├── pitch_tracker.py      # GAPS 모델 MIDI 변환 (MPS 지원)
│   ├── tab_generator.py      # MIDI → TAB (핵심!)
│   ├── tone_analyzer.py      # 톤 분석
│   └── preset_matcher.py     # POD Go 매핑
├── scripts/
│   ├── test_pipeline.py      # 전체 파이프라인 테스트
│   └── test_gaps_model.py    # GAPS 모델 단독 테스트
├── models/                   # 다운로드된 모델 캐시
├── outputs/                  # 생성된 파일
└── tests/                    # 유닛 테스트
```

### TODO (미구현)
- `chord_detector.py` - 코드 인식 모듈
- `cli.py` - CLI 인터페이스

## GAPS 모델 사용법

### 설치
```bash
# GitHub에서 직접 설치
pip install git+https://github.com/xavriley/hf_midi_transcription.git

# 또는 의존성만 설치 후 직접 구현
pip install torch torchaudio librosa huggingface_hub safetensors pretty_midi
```

### 기본 사용
```python
from hf_midi_transcription import MidiTranscriptionModel

# 기타 모델 로드 (HuggingFace에서 자동 다운로드)
model = MidiTranscriptionModel.from_pretrained(
    "xavriley/midi-transcription-models", 
    instrument="guitar"
)

# 오디오 → MIDI
model.transcribe("guitar.wav", "output.mid")
```

### 만약 패키지 설치 실패시 대안
```python
# 직접 모델 로드 (pitch_tracker.py 참고)
from huggingface_hub import hf_hub_download

checkpoint = hf_hub_download(
    repo_id="xavriley/midi-transcription-models",
    filename="guitar_model.pth"
)
# 이후 모델 아키텍처 직접 구현 필요
```

## TAB 생성 알고리즘 (핵심)

### 운지법 최적화 비용 함수
```python
def fingering_cost(prev_pos, curr_pos):
    """
    prev_pos: (string, fret) 이전 위치
    curr_pos: (string, fret) 현재 위치
    
    비용 요소:
    1. 포지션 이동 거리: abs(curr_fret - prev_fret)
    2. 줄 이동: abs(curr_string - prev_string)
    3. 스트레치 페널티: fret > 4 구간에서 4프렛 이상 스트레치
    4. 오픈 코드 보너스: 예배곡에서 오픈 코드 선호
    """
    fret_dist = abs(curr_pos[1] - prev_pos[1])
    string_dist = abs(curr_pos[0] - prev_pos[0])
    
    cost = fret_dist * 1.0 + string_dist * 0.5
    
    # 스트레치 페널티
    if curr_pos[1] > 4 and fret_dist > 4:
        cost += 2.0
    
    # 오픈 코드 보너스
    if curr_pos[1] == 0:
        cost -= 0.3
        
    return cost
```

### MIDI 노트 → 가능한 포지션들
```python
STANDARD_TUNING = [40, 45, 50, 55, 59, 64]  # E2, A2, D3, G3, B3, E4

def get_possible_positions(midi_note, max_fret=19):
    """주어진 MIDI 노트를 연주할 수 있는 모든 (string, fret) 반환"""
    positions = []
    for string_idx, open_pitch in enumerate(STANDARD_TUNING):
        fret = midi_note - open_pitch
        if 0 <= fret <= max_fret:
            positions.append((string_idx, fret))
    return positions
```

## POD Go 톤 매핑 (Phase 3)

### 톤 카테고리
| 카테고리 | RMS Range | Crest Factor | 추천 앰프 |
|---------|-----------|--------------|----------|
| Clean | < -20dB | > 12dB | US Deluxe Nrm |
| Edge | -20 ~ -12dB | 8-12dB | Litigator |
| Crunch | -12 ~ -6dB | 4-8dB | Matchstick Ch1 |
| High Gain | > -6dB | < 4dB | Cali Rectifire |

### 분석 특성
```python
def analyze_tone(audio, sr=44100):
    # Gain level
    rms = librosa.feature.rms(y=audio)
    crest_factor = np.max(np.abs(audio)) / np.mean(rms)
    
    # EQ characteristics  
    spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)
    
    # Spatial effects
    # ... (reverb/delay 감지)
    
    return {
        'gain_category': classify_gain(rms, crest_factor),
        'eq_category': classify_eq(spectral_centroid),
        'has_reverb': detect_reverb(audio),
        'delay_time': detect_delay(audio)
    }
```

## 테스트 방법

### 1. GAPS 모델 테스트
```bash
python scripts/test_gaps_model.py --input sample_guitar.wav --output test.mid
```

### 2. 전체 파이프라인 테스트
```bash
python scripts/test_pipeline.py --url "https://youtube.com/watch?v=..." --output outputs/
```

### 3. 정확도 평가
- 한국 CCM 10곡 테스트셋 준비
- Ground truth TAB과 비교 (수동 채보 또는 공식 악보)
- F1 스코어 측정 (목표: 75%+)

## 개발 시 주의사항

1. **GPU 사용**: Demucs와 GAPS 모델 모두 GPU 권장
   - **macOS (Apple Silicon)**: MPS 백엔드 사용
   - **NVIDIA GPU**: CUDA 백엔드 사용
   ```python
   # 디바이스 자동 감지 (MPS/CUDA/CPU)
   def get_device():
       import torch
       if torch.cuda.is_available():
           return "cuda"
       elif torch.backends.mps.is_available():
           return "mps"  # Apple Silicon
       else:
           return "cpu"

   device = get_device()
   ```

2. **메모리 관리**: 긴 곡은 청크 단위로 처리
   ```python
   CHUNK_DURATION = 30  # seconds
   ```

3. **에러 핸들링**: YouTube 다운로드 실패, 분리 실패 등 graceful handling

4. **캐싱**: 분리된 오디오, MIDI 결과 캐싱으로 재처리 방지

## 참고 자료

- GAPS 논문: https://arxiv.org/abs/2408.08653
- HuggingFace 모델: https://huggingface.co/xavriley/midi-transcription-models
- GitHub 코드: https://github.com/xavriley/hf_midi_transcription
- Demucs: https://github.com/facebookresearch/demucs
- GuitarSet: https://guitarset.weebly.com/

## 성공 기준

| 지표 | 목표 | 측정 방법 |
|------|------|----------|
| TAB 피치 정확도 | F1 ≥ 0.75 | mir_eval |
| 운지법 실용성 | 4.0/5.0+ | 기타리스트 패널 |
| 처리 시간 | < 5분/3분곡 | GPU 기준 |
| 코드 인식 | 70%+ | 수동 검증 |
