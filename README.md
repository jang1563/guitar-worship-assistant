# Guitar Worship Assistant 🎸⛪

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![GitHub](https://img.shields.io/badge/GitHub-jang1563-181717?logo=github)](https://github.com/jang1563/guitar-worship-assistant)

**YouTube 영상에서 기타 트랙을 추출하여 TAB 악보를 생성하고, POD Go 프리셋을 추천하는 한국 CCM 예배 기타리스트용 도구**

[📖 Documentation](https://jang1563.github.io/guitar-worship-assistant/) | [🎬 Demo](#demo) | [🚀 Quick Start](#빠른-시작)

---

## 주요 기능

| 기능 | 설명 | 기술 |
|------|------|------|
| 🎬 **오디오 추출** | YouTube에서 고품질 오디오 다운로드 | yt-dlp |
| 🎸 **소스 분리** | 밴드에서 기타 트랙만 분리 | Demucs htdemucs_6s |
| 🎼 **자동 채보** | MIDI 변환 (85-90% 정확도) | GAPS Model |
| 📜 **TAB 생성** | 운지법 최적화 (DP 알고리즘) | music21 |
| 🎹 **코드 인식** | 25/170개 코드 감지 | BTC Model |
| 🎛️ **톤 분석** | 한국 예배 스타일 감지 | librosa |
| 📦 **프리셋 생성** | POD Go .hlx 파일 생성 | - |

## 지원하는 예배 스타일 🇰🇷

- **마커스 워십** - Edge + Chorus + 앰비언트
- **어노인팅** - Clean + 따뜻한 톤
- **위러브** - Edge/Crunch + 강한 공간감
- **예수전도단** - Clean + 전통적
- **팀룩** - Crunch + 모던
- **아이워십** - Edge + 코러스
- **경배와찬양** - Edge + Neutral

## 빠른 시작

### 1. 설치

```bash
# 저장소 클론
git clone https://github.com/jang1563/guitar-worship-assistant.git
cd guitar-worship-assistant

# Conda 환경 생성 (권장)
conda create -n guitar-worship python=3.11
conda activate guitar-worship

# 의존성 설치
pip install -e .

# GAPS 모델 패키지 설치
pip install git+https://github.com/xavriley/hf_midi_transcription.git
```

### 2. CLI 사용법

```bash
# 전체 파이프라인 실행
gwa analyze "https://youtube.com/watch?v=..." -o ./output

# 톤 분석만
gwa tone guitar.wav

# TAB 생성만
gwa tab song.mp3 --capo 2 --format gp5

# POD Go 프리셋 생성
gwa preset guitar.wav --hlx
gwa preset --style markers --hlx

# 코드 분석
gwa chords song.wav

# 지원 스타일 목록
gwa styles
```

### 3. 출력 파일

```
outputs/
├── audio/
│   ├── original.wav          # 원본 오디오
│   └── separated/
│       └── htdemucs_6s/
│           └── original/
│               └── guitar.wav    # 분리된 기타 트랙
├── midi/
│   └── transcription.mid     # MIDI 파일
├── tab/
│   ├── original_tab.txt      # ASCII TAB
│   ├── original_tab.html     # HTML 악보
│   └── original.gp5          # Guitar Pro 5
├── chords.lab                # 코드 진행
├── pod_go_preset.txt         # 프리셋 가이드
└── CCM_Markers_Edge.hlx      # POD Go 프리셋
```

## Demo

### 테스트 결과: 여호와의 집 (마커스 워십)

| 항목 | 결과 |
|------|------|
| **노트 감지** | 1,371개 |
| **코드 감지** | 148개 |
| **스타일** | MARKERS (94% 신뢰도) |
| **Gain** | Edge |
| **Effects** | Reverb ✓, Delay ✓, Chorus ✓ |
| **처리 시간** | 69초 |

## 모듈 구조

```
src/
├── cli.py              # CLI 인터페이스 (gwa 명령)
├── audio_extractor.py  # YouTube → WAV
├── source_separator.py # Demucs 기타 분리
├── pitch_tracker.py    # GAPS 모델 MIDI 변환
├── tab_generator.py    # MIDI → TAB (운지법 최적화)
├── chord_detector.py   # BTC 모델 코드 인식
├── tone_analyzer.py    # 톤 특성 분석
├── preset_matcher.py   # POD Go 프리셋 매칭
└── sheet_renderer.py   # VexFlow HTML 렌더링
```

## 기술 스택

| 단계 | 기술 | 정확도/성능 |
|------|------|------------|
| 오디오 추출 | yt-dlp | 99% |
| 소스 분리 | Demucs htdemucs_6s | SDR 75-85% |
| MIDI 변환 | GAPS 모델 (Xavier Riley) | F1 85-90% |
| 코드 인식 | BTC Transformer | 80-87% |
| TAB 생성 | 동적 프로그래밍 | - |
| 톤 분석 | librosa + custom | 94%+ |

## 요구사항

- **Python**: 3.10+ (3.11 권장)
- **GPU**: MPS (Apple Silicon) / CUDA 권장
- **RAM**: 8GB+
- **Disk**: 2GB+ (모델 캐시)

## 개발 로드맵

- [x] Phase 1: 기본 파이프라인 (YouTube → 분리 → MIDI)
- [x] Phase 2: TAB 생성 (운지법 최적화)
- [x] Phase 3: 톤 분석 + POD Go 매핑
- [x] Phase 4: CLI 인터페이스
- [ ] Phase 5: Web UI (Gradio)
- [ ] Phase 6: 실시간 분석

## 경쟁 제품 대비 장점

| 특징 | Guitar Worship | Moises | Guitar2Tabs | Songsterr AI |
|------|----------------|--------|-------------|--------------|
| 가격 | **무료** | $15/월 | $50/월 | $10/월 |
| TAB 생성 | ✅ | ❌ | ✅ | ✅ |
| 소스 분리 | ✅ | ✅ | ❌ | ❌ |
| POD Go 연동 | ✅ | ❌ | ❌ | ❌ |
| 한국 CCM 최적화 | ✅ | ❌ | ❌ | ❌ |
| 로컬 실행 | ✅ | ❌ | ❌ | ❌ |

## 라이선스

MIT License

## 기여

Pull Request 환영합니다! 특히 다음 영역:

- 한국 CCM 테스트 데이터셋
- 운지법 최적화 알고리즘 개선
- POD Go 프리셋 라이브러리

## 참고 자료

- [GAPS Paper](https://arxiv.org/abs/2408.08653)
- [BTC Chord Model](https://github.com/jayg996/BTC-ISMIR19)
- [Demucs](https://github.com/facebookresearch/demucs)
- [GuitarSet](https://guitarset.weebly.com/)

---

Made with ❤️ for Korean CCM Worship Guitarists
