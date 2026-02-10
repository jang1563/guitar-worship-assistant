"""
Lyrics Loader - 가사 로딩 유틸리티

LRC, SRT, 텍스트 파일에서 가사를 로드하고 마디에 매핑
YouTube 자막 추출 지원
"""

from pathlib import Path
from typing import List, Dict, Optional
import re
import logging

logger = logging.getLogger(__name__)


def load_lrc(lrc_path: Path) -> List[Dict]:
    """
    LRC (가사 파일) 로드

    LRC 형식: [mm:ss.xx] 가사

    Returns:
        [{'time': 초, 'text': '가사'}, ...]
    """
    lyrics = []
    lrc_path = Path(lrc_path)

    with open(lrc_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            # [mm:ss.xx] 형식 파싱
            match = re.match(r'\[(\d+):(\d+)\.(\d+)\]\s*(.*)', line)
            if match:
                minutes = int(match.group(1))
                seconds = int(match.group(2))
                centiseconds = int(match.group(3))
                text = match.group(4).strip()

                time_sec = minutes * 60 + seconds + centiseconds / 100
                if text:
                    lyrics.append({'time': time_sec, 'text': text})

    logger.info(f"Loaded {len(lyrics)} lyrics from LRC: {lrc_path}")
    return lyrics


def load_srt(srt_path: Path) -> List[Dict]:
    """
    SRT (자막 파일) 로드

    SRT 형식:
    1
    00:00:01,000 --> 00:00:04,000
    가사 텍스트

    Returns:
        [{'time': 초, 'text': '가사'}, ...]
    """
    lyrics = []
    srt_path = Path(srt_path)

    with open(srt_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # SRT 블록 파싱
    blocks = re.split(r'\n\n+', content.strip())

    for block in blocks:
        lines = block.strip().split('\n')
        if len(lines) >= 3:
            # 시간 파싱
            time_match = re.match(
                r'(\d+):(\d+):(\d+),(\d+)\s*-->\s*(\d+):(\d+):(\d+),(\d+)',
                lines[1]
            )
            if time_match:
                hours = int(time_match.group(1))
                minutes = int(time_match.group(2))
                seconds = int(time_match.group(3))
                ms = int(time_match.group(4))

                time_sec = hours * 3600 + minutes * 60 + seconds + ms / 1000
                text = ' '.join(lines[2:]).strip()

                if text:
                    lyrics.append({'time': time_sec, 'text': text})

    logger.info(f"Loaded {len(lyrics)} lyrics from SRT: {srt_path}")
    return lyrics


def load_text_by_measure(txt_path: Path) -> List[Dict]:
    """
    마디별 가사 텍스트 파일 로드

    형식 (한 줄에 하나의 마디):
    마디1가사
    마디2가사
    ...

    또는:
    [1] 마디1가사
    [2] 마디2가사
    ...

    Returns:
        [{'measure': 마디번호, 'text': '가사'}, ...]
    """
    lyrics = []
    txt_path = Path(txt_path)

    with open(txt_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue

            # [숫자] 형식 체크
            match = re.match(r'\[(\d+)\]\s*(.*)', line)
            if match:
                measure = int(match.group(1)) - 1  # 0-indexed
                text = match.group(2).strip()
            else:
                measure = i
                text = line

            if text:
                lyrics.append({'measure': measure, 'text': text})

    logger.info(f"Loaded {len(lyrics)} lyrics from text: {txt_path}")
    return lyrics


def load_timed_text(txt_path: Path) -> List[Dict]:
    """
    시간 기반 가사 텍스트 파일 로드

    형식:
    0:00 가사1
    0:30 가사2
    1:15 가사3
    ...

    Returns:
        [{'time': 초, 'text': '가사'}, ...]
    """
    lyrics = []
    txt_path = Path(txt_path)

    with open(txt_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            # m:ss 또는 mm:ss 형식 파싱
            match = re.match(r'(\d+):(\d+)\s+(.*)', line)
            if match:
                minutes = int(match.group(1))
                seconds = int(match.group(2))
                text = match.group(3).strip()

                time_sec = minutes * 60 + seconds
                if text:
                    lyrics.append({'time': time_sec, 'text': text})

    logger.info(f"Loaded {len(lyrics)} lyrics from timed text: {txt_path}")
    return lyrics


def get_youtube_captions(video_url: str, lang: str = 'ko', auto_translate: bool = True) -> List[Dict]:
    """
    YouTube 동영상에서 자막 추출

    Args:
        video_url: YouTube URL
        lang: 언어 코드 (기본: ko)
        auto_translate: 해당 언어 자막이 없을 경우 자동 번역 사용 (기본: True)

    Returns:
        [{'time': 초, 'text': '가사'}, ...]
    """
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
    except ImportError:
        logger.warning("youtube_transcript_api not installed. Run: pip install youtube-transcript-api")
        return []

    # 비디오 ID 추출
    video_id = None
    if 'v=' in video_url:
        video_id = video_url.split('v=')[1].split('&')[0]
    elif 'youtu.be/' in video_url:
        video_id = video_url.split('youtu.be/')[1].split('?')[0]

    if not video_id:
        logger.error(f"Cannot extract video ID from: {video_url}")
        return []

    try:
        # 새 API (v1.2+): 인스턴스 생성 필요
        ytt = YouTubeTranscriptApi()

        # 먼저 사용 가능한 자막 목록 확인
        transcript_list = None
        try:
            transcript_list = ytt.list(video_id)
            available_langs = [t.language_code for t in transcript_list]
            logger.info(f"Available transcripts: {available_langs}")
        except Exception as e:
            logger.warning(f"Could not list transcripts: {e}")

        # 자막 가져오기 시도
        captions = None
        source_lang = None

        # 1. 요청한 언어 직접 시도 (ko, ko-KR 등)
        lang_variants = [lang, f"{lang}-KR", f"{lang}-kr"]
        for try_lang in lang_variants:
            try:
                fetched = ytt.fetch(video_id, languages=[try_lang])
                captions = list(fetched)
                source_lang = try_lang
                logger.info(f"Fetched {try_lang} transcript directly")
                break
            except Exception as e:
                logger.debug(f"Could not fetch {try_lang} transcript: {e}")

        # 2. 자동 번역 시도 (요청 언어 자막이 없는 경우)
        if not captions and auto_translate and transcript_list:
            # 번역 가능한 자막 찾기 (수동 자막 우선, 영어 우선)
            translatable = None

            # 영어 자막을 우선 찾기
            for transcript in transcript_list:
                if transcript.language_code in ['en', 'en-US', 'en-GB']:
                    translatable = transcript
                    break

            # 영어가 없으면 다른 자막 사용
            if not translatable:
                for transcript in transcript_list:
                    if not transcript.is_generated:  # 수동 자막 우선
                        translatable = transcript
                        break
                if not translatable and transcript_list:
                    translatable = list(transcript_list)[0]

            if translatable:
                try:
                    # 자막을 요청 언어로 번역
                    translated = translatable.translate(lang)
                    fetched = translated.fetch()
                    captions = list(fetched)
                    source_lang = f"{translatable.language_code}→{lang}"
                    logger.info(f"Translated {translatable.language_code} transcript to {lang}")
                except Exception as e:
                    logger.warning(f"Could not translate to {lang}: {e}")

        # 3. 원본 언어 자막 시도 (번역 실패 시)
        if not captions:
            # 영어 시도
            try:
                fetched = ytt.fetch(video_id, languages=['en', 'en-US', 'en-GB'])
                captions = list(fetched)
                source_lang = 'en'
                logger.info("Fetched English transcript (fallback)")
            except Exception as e:
                logger.debug(f"Could not fetch English transcript: {e}")

        # 4. 아무 자막이나 시도
        if not captions and transcript_list:
            for transcript in transcript_list:
                try:
                    fetched = transcript.fetch()
                    captions = list(fetched)
                    source_lang = transcript.language_code
                    logger.info(f"Fetched {transcript.language_code} transcript (last resort)")
                    break
                except:
                    continue

        if not captions:
            logger.warning("No captions found for this video")
            return []

        # 자막 데이터 변환
        lyrics = []
        for item in captions:
            # FetchedTranscriptSnippet 객체에서 데이터 추출
            if hasattr(item, 'start'):
                start = item.start
                text = item.text if hasattr(item, 'text') else str(item)
            elif isinstance(item, dict):
                start = item.get('start', 0)
                text = item.get('text', '')
            else:
                continue

            if text and text.strip():
                lyrics.append({'time': start, 'text': text.strip()})

        # 5. 로컬 번역 (Google Translate) - 요청 언어가 아닌 경우
        if lyrics and source_lang and lang not in source_lang:
            try:
                lyrics = translate_lyrics_local(lyrics, target_lang=lang)
                source_lang = f"{source_lang}→{lang}(GT)"
                logger.info(f"Translated to {lang} using Google Translate")
            except Exception as e:
                logger.warning(f"Google Translate failed: {e}")

        logger.info(f"Loaded {len(lyrics)} captions from YouTube (source: {source_lang})")
        return lyrics

    except Exception as e:
        logger.error(f"Failed to get YouTube captions: {e}")
        import traceback
        traceback.print_exc()

    return []


def translate_lyrics_local(
    lyrics: List[Dict],
    target_lang: str = 'ko',
    source_lang: str = 'auto'
) -> List[Dict]:
    """
    deep-translator를 사용하여 가사를 로컬에서 번역

    Args:
        lyrics: [{'time': 초, 'text': '가사'}, ...]
        target_lang: 대상 언어 코드 (기본: ko)
        source_lang: 소스 언어 코드 (기본: auto - 자동 감지)

    Returns:
        번역된 가사 리스트
    """
    try:
        from deep_translator import GoogleTranslator
    except ImportError:
        logger.warning("deep-translator not installed. Run: pip install deep-translator")
        return lyrics

    translated_lyrics = []

    # 배치 번역을 위해 텍스트 모으기
    texts = [lyric.get('text', '') for lyric in lyrics]

    try:
        # 빈 문자열 필터링
        valid_indices = [i for i, t in enumerate(texts) if t.strip()]
        valid_texts = [texts[i] for i in valid_indices]

        if valid_texts:
            # deep-translator는 배치 번역 지원
            translator = GoogleTranslator(source=source_lang, target=target_lang)

            # 한 번에 번역 (줄바꿈으로 합쳐서)
            batch_size = 30  # deep-translator 제한 고려
            translations = []

            for i in range(0, len(valid_texts), batch_size):
                batch = valid_texts[i:i + batch_size]
                combined = '\n'.join(batch)
                try:
                    result = translator.translate(combined)
                    translated_batch = result.split('\n')
                    translations.extend(translated_batch)
                except Exception as e:
                    logger.warning(f"Batch {i//batch_size + 1} translation failed: {e}")
                    # 개별 번역 폴백
                    for text in batch:
                        try:
                            result = translator.translate(text)
                            translations.append(result)
                        except:
                            translations.append(text)

            # 결과 매핑
            trans_idx = 0
            for i, lyric in enumerate(lyrics):
                new_lyric = lyric.copy()
                if i in valid_indices and trans_idx < len(translations):
                    new_lyric['text'] = translations[trans_idx].strip()
                    new_lyric['original_text'] = lyric.get('text', '')
                    trans_idx += 1
                translated_lyrics.append(new_lyric)

            logger.info(f"Translated {len(valid_texts)} lyrics to {target_lang}")
            return translated_lyrics

    except Exception as e:
        logger.warning(f"Translation failed: {e}")

        # 개별 번역 폴백
        translator = GoogleTranslator(source=source_lang, target=target_lang)
        for lyric in lyrics:
            new_lyric = lyric.copy()
            text = lyric.get('text', '')
            if text.strip():
                try:
                    result = translator.translate(text)
                    new_lyric['text'] = result
                    new_lyric['original_text'] = text
                except Exception as e2:
                    logger.debug(f"Translation failed for '{text[:20]}...': {e2}")
            translated_lyrics.append(new_lyric)

        return translated_lyrics

    return lyrics


def convert_time_to_measure(
    lyrics: List[Dict],
    tempo: float,
    beats_per_measure: int = 4
) -> List[Dict]:
    """
    시간 기반 가사를 마디 기반으로 변환

    Args:
        lyrics: [{'time': 초, 'text': '가사'}, ...]
        tempo: BPM
        beats_per_measure: 마디당 박자 수

    Returns:
        [{'measure': 마디번호, 'text': '가사', 'time': 초}, ...]
    """
    beat_duration = 60.0 / tempo
    measure_duration = beat_duration * beats_per_measure

    result = []
    for lyric in lyrics:
        if 'time' in lyric:
            measure = int(lyric['time'] / measure_duration)
            result.append({
                'measure': measure,
                'text': lyric['text'],
                'time': lyric['time']
            })
        elif 'measure' in lyric:
            result.append(lyric)

    return result


def load_auto(file_path: Path) -> List[Dict]:
    """
    파일 확장자에 따라 자동으로 가사 로드

    Args:
        file_path: 가사 파일 경로

    Returns:
        가사 리스트
    """
    file_path = Path(file_path)
    ext = file_path.suffix.lower()

    if ext == '.lrc':
        return load_lrc(file_path)
    elif ext == '.srt':
        return load_srt(file_path)
    elif ext == '.txt':
        # 첫 줄 확인하여 형식 판단
        with open(file_path, 'r', encoding='utf-8') as f:
            first_line = f.readline().strip()

        if re.match(r'\d+:\d+', first_line):
            return load_timed_text(file_path)
        else:
            return load_text_by_measure(file_path)
    else:
        logger.warning(f"Unknown lyrics format: {ext}")
        return []


# CLI 테스트
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python lyrics_loader.py <lyrics_file>")
        print("       python lyrics_loader.py --youtube <url>")
        sys.exit(1)

    logging.basicConfig(level=logging.INFO)

    if sys.argv[1] == '--youtube':
        if len(sys.argv) < 3:
            print("Please provide YouTube URL")
            sys.exit(1)
        lyrics = get_youtube_captions(sys.argv[2])
    else:
        lyrics = load_auto(Path(sys.argv[1]))

    print(f"\nLoaded {len(lyrics)} lyrics entries:")
    for i, l in enumerate(lyrics[:10]):
        if 'time' in l:
            print(f"  {l['time']:6.1f}s: {l['text']}")
        else:
            print(f"  [{l['measure']+1}]: {l['text']}")

    if len(lyrics) > 10:
        print(f"  ... and {len(lyrics) - 10} more")
