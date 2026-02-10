# Guitar Worship Assistant 🎸⛪

YouTube 영상에서 기타 트랙을 추출하여 TAB 악보를 생성하고, POD Go 프리셋을 추천하는 한국 CCM 예배 기타리스트용 도구.

## 주요 기능

- 🎬 **YouTube → 오디오 추출** (yt-dlp)
- 🎚️ **소스 분리** - 밴드에서 기타 트랙만 분리 (Demucs htdemucs_6s)
- 🎼 **자동 채보** - GAPS 기타 특화 모델로 MIDI 변환 (85-90% 정확도)
- 📜 **TAB 생성** - 운지법 최적화 알고리즘 적용
- 🎛️ **톤 분석** - Gain/EQ/Reverb/Delay 특성 분석
- 🔧 **POD Go 프리셋 추천** - 분석된 톤에 맞는 세팅 가이드

## 빠른 시작

### 1. 설치

```bash
# 저장소 클론
git clone https://github.com/yourusername/guitar-worship-assistant.git
cd guitar-worship-assistant

# 의존성 설치
pip install -r requirements.txt

# GAPS 모델 패키지 설치 (권장)
pip install git+https://github.com/xavriley/hf_midi_transcription.git
```

### 2. 사용법

```bash
# YouTube URL에서 전체 파이프라인 실행
python scripts/test_pipeline.py --url "https://youtube.com/watch?v=..."

# 로컬 파일 처리
python scripts/test_pipeline.py --file my_song.wav

# 카포 2프렛으로 TAB 생성
python scripts/test_pipeline.py --url "..." --capo 2

# 이미 분리된 기타 트랙 처리
python scripts/test_pipeline.py --file guitar_only.wav --skip-separation
```

### 3. 출력 파일

```
outputs/
├── original.wav          # 원본 오디오
├── separated/
│   └── htdemucs_6s/
│       └── original/
│           ├── guitar.wav    # 분리된 기타 트랙
│           ├── vocals.wav
│           └── ...
├── transcription.mid     # MIDI 파일
├── tab.gp5              # Guitar Pro 5 파일
├── tab.xml              # MusicXML 파일
└── pod_go_preset.txt    # POD Go 세팅 가이드
```

## 모듈 구조

```
src/
├── audio_extractor.py    # YouTube → WAV
├── source_separator.py   # Demucs 기타 분리
├── pitch_tracker.py      # GAPS 모델 MIDI 변환
├── tab_generator.py      # MIDI → TAB (운지법 최적화)
├── tone_analyzer.py      # 톤 특성 분석
└── preset_matcher.py     # POD Go 프리셋 매칭
```

## 기술 스택

| 단계 | 기술 | 정확도/성능 |
|------|------|------------|
| 오디오 추출 | yt-dlp | 99% |
| 소스 분리 | Demucs htdemucs_6s | SDR 75-85% |
| MIDI 변환 | GAPS 모델 (Xavier Riley) | F1 85-90% |
| TAB 생성 | 동적 프로그래밍 운지법 최적화 | 목표 75%+ |
| 톤 분석 | librosa | 카테고리 수준 |

## GAPS 모델 정보

- **논문**: [GAPS: A Large and Diverse Classical Guitar Dataset](https://arxiv.org/abs/2408.08653)
- **HuggingFace**: [xavriley/midi-transcription-models](https://huggingface.co/xavriley/midi-transcription-models)
- **저자**: Xavier Riley, Zixun Guo, Drew Edwards, Simon Dixon (QMUL)
- **성능**: GuitarSet F1 88-90% (State-of-the-art)

## 경쟁 제품 대비 장점

| 특징 | Guitar Worship | Moises | Guitar2Tabs | Songsterr AI |
|------|----------------|--------|-------------|--------------|
| 가격 | 무료 | $15/월 | $50/월 | $10/월 |
| TAB 생성 | ✅ | ❌ | ✅ | ✅ |
| 소스 분리 | ✅ | ✅ | ❌ (약함) | ❌ |
| POD Go 연동 | ✅ | ❌ | ❌ | ❌ |
| 한국 CCM 최적화 | ✅ | ❌ | ❌ | ❌ |
| 로컬 실행 | ✅ | ❌ | ❌ | ❌ |

## 개발 로드맵

- [x] Phase 1: 기본 파이프라인 (YouTube → 분리 → MIDI)
- [x] Phase 2: TAB 생성 (운지법 최적화)
- [x] Phase 3: 톤 분석 + POD Go 매핑
- [ ] Phase 4: UI 통합 (Gradio)
- [ ] Phase 5: .pgp 프리셋 직접 생성 (실험적)

## 요구사항

- Python 3.10+
- GPU 권장 (Demucs, GAPS 모델)
- 8GB+ RAM

## 라이선스

MIT License

## 기여

Pull Request 환영합니다! 특히 다음 영역:

- 한국 CCM 테스트 데이터셋
- 운지법 최적화 알고리즘 개선
- POD Go 프리셋 라이브러리

## 참고 자료

- [GAPS Paper](https://arxiv.org/abs/2408.08653)
- [Demucs](https://github.com/facebookresearch/demucs)
- [GuitarSet](https://guitarset.weebly.com/)
- [POD Go Manual](https://line6.com/support/manuals/podgo)
