"""
Preset Matcher - POD Go 프리셋 추천 v2.0

기능:
- 확장된 앰프/캡 모델 라이브러리
- 스타일별 프리셋 (Hillsong, Bethel, Traditional, Modern)
- 이펙트 체인 자동 매칭 (Chorus, Comp, Tremolo, Wah 등)
- POD Go .hlx 프리셋 파일 생성
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field, asdict
from pathlib import Path
import json
import logging
import uuid
from datetime import datetime

from .tone_analyzer import ToneProfile, EffectChain

logger = logging.getLogger(__name__)


@dataclass
class EffectBlock:
    """이펙트 블록 설정"""
    type: str           # 이펙트 타입 (e.g., "Distortion", "Modulation")
    model: str          # POD Go 모델 이름
    enabled: bool = True
    params: Dict[str, float] = field(default_factory=dict)


@dataclass
class PodGoPreset:
    """POD Go 프리셋 설정 v2.0"""
    name: str
    amp_model: str
    amp_model_id: str    # POD Go 내부 ID
    cab_model: str
    cab_model_id: str

    # Amp 세팅
    drive: float = 5.0
    bass: float = 5.0
    mid: float = 5.0
    treble: float = 5.0
    presence: float = 5.0
    channel_volume: float = 5.0
    master: float = 5.0
    sag: float = 5.0
    hum: float = 0.0
    ripple: float = 5.0
    bias: float = 5.0
    bias_x: float = 5.0

    # Effects
    reverb_type: Optional[str] = None
    reverb_model_id: Optional[str] = None
    reverb_mix: float = 0.0
    reverb_decay: float = 0.0
    reverb_predelay: float = 0.0

    delay_type: Optional[str] = None
    delay_model_id: Optional[str] = None
    delay_time_ms: float = 0.0
    delay_mix: float = 0.0
    delay_feedback: float = 0.0
    delay_note_sync: bool = True

    # 추가 이펙트 블록
    effect_blocks: List[EffectBlock] = field(default_factory=list)

    # 메타데이터
    style: str = "unknown"
    description: str = ""
    author: str = "Guitar Worship Assistant"
    created: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        """딕셔너리로 변환"""
        return {
            'name': self.name,
            'amp': {
                'model': self.amp_model,
                'model_id': self.amp_model_id,
                'drive': self.drive,
                'bass': self.bass,
                'mid': self.mid,
                'treble': self.treble,
                'presence': self.presence,
                'channel_volume': self.channel_volume,
                'master': self.master
            },
            'cab': {
                'model': self.cab_model,
                'model_id': self.cab_model_id
            },
            'reverb': {
                'type': self.reverb_type,
                'model_id': self.reverb_model_id,
                'mix': self.reverb_mix,
                'decay': self.reverb_decay,
                'predelay': self.reverb_predelay
            } if self.reverb_type else None,
            'delay': {
                'type': self.delay_type,
                'model_id': self.delay_model_id,
                'time_ms': self.delay_time_ms,
                'mix': self.delay_mix,
                'feedback': self.delay_feedback,
                'note_sync': self.delay_note_sync
            } if self.delay_type else None,
            'effects': [asdict(block) for block in self.effect_blocks],
            'meta': {
                'style': self.style,
                'description': self.description,
                'author': self.author,
                'created': self.created
            }
        }


class PresetMatcher:
    """POD Go 프리셋 매칭 v2.0"""

    # === 확장된 앰프 모델 라이브러리 ===
    AMP_MODELS = {
        # Clean 계열
        'clean': [
            {
                'name': 'US Deluxe Nrm',
                'id': 'HD2_AmpDeluxeRvbNrm',
                'based_on': 'Fender Deluxe Reverb (Normal)',
                'character': 'Warm, clean, chimey',
                'style': ['hillsong', 'traditional', 'bethel']
            },
            {
                'name': 'US Double Nrm',
                'id': 'HD2_AmpTwinRvbNrm',
                'based_on': 'Fender Twin Reverb',
                'character': 'Crisp, headroom, sparkle',
                'style': ['hillsong', 'modern']
            },
            {
                'name': 'Jazz Rivet 120',
                'id': 'HD2_AmpJazzRivet',
                'based_on': 'Roland JC-120',
                'character': 'Ultra clean, chorus built-in',
                'style': ['hillsong']
            }
        ],
        # Edge 계열
        'edge': [
            {
                'name': 'Litigator',
                'id': 'HD2_AmpLitigator',
                'based_on': 'Dumble Overdrive Special',
                'character': 'Touch-sensitive, edge of breakup',
                'style': ['hillsong', 'bethel', 'modern']
            },
            {
                'name': 'Fullerton Nrm',
                'id': 'HD2_AmpFullertonNrm',
                'based_on': 'Fender Bassman',
                'character': 'Warm edge, blues tone',
                'style': ['traditional']
            },
            {
                'name': 'Voltage Queen',
                'id': 'HD2_AmpVoltageQueen',
                'based_on': 'Silvertone 1484',
                'character': 'Vintage warmth, early breakup',
                'style': ['traditional', 'bethel']
            }
        ],
        # Crunch 계열
        'crunch': [
            {
                'name': 'Matchstick Ch1',
                'id': 'HD2_AmpMatchstickCh1',
                'based_on': 'Matchless DC30 Ch1',
                'character': 'British crunch, AC30-like',
                'style': ['hillsong', 'bethel', 'modern']
            },
            {
                'name': 'Brit Plexi Brt',
                'id': 'HD2_AmpBritPlexiBrt',
                'based_on': 'Marshall Super Lead 100',
                'character': 'Classic British crunch',
                'style': ['modern', 'traditional']
            },
            {
                'name': 'Essex A30',
                'id': 'HD2_AmpEssexA30',
                'based_on': 'Vox AC30 Top Boost',
                'character': 'Chimey crunch, jangly',
                'style': ['hillsong', 'bethel']
            },
            {
                'name': 'Derailed Ingrid',
                'id': 'HD2_AmpDerailedIngrid',
                'based_on': 'Trainwreck Express',
                'character': 'Touch-sensitive crunch, singing sustain',
                'style': ['bethel', 'modern']
            }
        ],
        # High Gain 계열
        'high_gain': [
            {
                'name': 'Cali Rectifire',
                'id': 'HD2_AmpCaliRectifire',
                'based_on': 'Mesa Boogie Dual Rectifier',
                'character': 'Modern high gain',
                'style': ['modern']
            },
            {
                'name': 'Placater Dirty',
                'id': 'HD2_AmpPlacaterDirty',
                'based_on': 'Friedman BE-100',
                'character': 'Tight, aggressive high gain',
                'style': ['modern']
            },
            {
                'name': 'Revv Gen Purple',
                'id': 'HD2_AmpRevvPurple',
                'based_on': 'Revv Generator 120',
                'character': 'Modern versatile high gain',
                'style': ['modern']
            }
        ]
    }

    # 캐비닛 모델
    CAB_MODELS = {
        'clean': [
            {'name': '1x12 US Deluxe', 'id': 'HD2_Cab1x12USDeluxe'},
            {'name': '1x12 Celest 12H', 'id': 'HD2_Cab1x12Celest12H'},
            {'name': '2x12 Double C12N', 'id': 'HD2_Cab2x12DoubleC12N'}
        ],
        'edge': [
            {'name': '1x12 Cali IV', 'id': 'HD2_Cab1x12CaliIV'},
            {'name': '1x12 Field Coil', 'id': 'HD2_Cab1x12FieldCoil'},
            {'name': '2x12 Blue Bell', 'id': 'HD2_Cab2x12BlueBell'}
        ],
        'crunch': [
            {'name': '2x12 Match H30', 'id': 'HD2_Cab2x12MatchH30'},
            {'name': '2x12 Blue Bell', 'id': 'HD2_Cab2x12BlueBell'},
            {'name': '4x12 Greenback 25', 'id': 'HD2_Cab4x12Greenback25'}
        ],
        'high_gain': [
            {'name': '4x12 Cali V30', 'id': 'HD2_Cab4x12CaliV30'},
            {'name': '4x12 XXL V30', 'id': 'HD2_Cab4x12XXLV30'},
            {'name': '4x12 Uber V30', 'id': 'HD2_Cab4x12UberV30'}
        ]
    }

    # 리버브 모델
    REVERB_MODELS = {
        'room': {'name': 'Room', 'id': 'HD2_ReverbRoom'},
        'plate': {'name': 'Plate', 'id': 'HD2_ReverbPlate'},
        'hall': {'name': 'Hall', 'id': 'HD2_ReverbHall'},
        'spring': {'name': 'Spring', 'id': 'HD2_ReverbSpring'},
        'glitz': {'name': 'Glitz', 'id': 'HD2_ReverbGlitz'},
        'ganymede': {'name': 'Ganymede', 'id': 'HD2_ReverbGanymede'},
        'searchlights': {'name': 'Searchlights', 'id': 'HD2_ReverbSearchlights'},
        'double_tank': {'name': 'Double Tank', 'id': 'HD2_ReverbDoubleTank'}
    }

    # 딜레이 모델
    DELAY_MODELS = {
        'simple': {'name': 'Simple Delay', 'id': 'HD2_DelaySimple'},
        'transistor': {'name': 'Transistor Tape', 'id': 'HD2_DelayTransistorTape'},
        'vintage_digital': {'name': 'Vintage Digital', 'id': 'HD2_DelayVintageDigital'},
        'mod_chorus': {'name': 'Mod/Chorus Echo', 'id': 'HD2_DelayModChorusEcho'},
        'dual': {'name': 'Dual Delay', 'id': 'HD2_DelayDual'},
        'multi_pass': {'name': 'Multi Pass', 'id': 'HD2_DelayMultiPass'},
        'elephant_man': {'name': 'Elephant Man', 'id': 'HD2_DelayElephantMan'},
        'adriatic': {'name': 'Adriatic Delay', 'id': 'HD2_DelayAdriatic'}
    }

    # 모듈레이션 모델
    MODULATION_MODELS = {
        'chorus': {'name': 'Chorus', 'id': 'HD2_ChorusPlastiChorus'},
        'trinity': {'name': 'Trinity Chorus', 'id': 'HD2_ChorusTrinity'},
        'dimension': {'name': '70s Chorus', 'id': 'HD2_Chorus70s'},
        'flanger': {'name': 'Harmonic Flanger', 'id': 'HD2_FlangerHarmonic'},
        'tremolo': {'name': 'Optical Trem', 'id': 'HD2_TremoloOptical'},
        'harmonic_trem': {'name': 'Harmonic Tremolo', 'id': 'HD2_TremoloHarmonic'}
    }

    # 컴프레서 모델
    COMPRESSOR_MODELS = {
        'la_studio': {'name': 'LA Studio Comp', 'id': 'HD2_CompLAStudio'},
        'deluxe_comp': {'name': 'Deluxe Comp', 'id': 'HD2_CompDeluxe'},
        'red_squeeze': {'name': 'Red Squeeze', 'id': 'HD2_CompRedSqueeze'},
        'kinky_comp': {'name': 'Kinky Comp', 'id': 'HD2_CompKinky'}
    }

    # 드라이브/디스토션 모델
    DRIVE_MODELS = {
        'scream_808': {'name': 'Scream 808', 'id': 'HD2_DistScream808'},
        'teemah': {'name': 'Teemah!', 'id': 'HD2_DistTeemah'},
        'klon': {'name': 'Minotaur', 'id': 'HD2_DistMinotaur'},
        'timmy': {'name': 'Timmy', 'id': 'HD2_DistTimmy'},
        'king_of_tone': {'name': 'Stupor OD', 'id': 'HD2_DistStuporOD'},
        'blues_driver': {'name': 'Valve Driver', 'id': 'HD2_DistValveDriver'}
    }

    # 스타일별 프리셋 템플릿
    STYLE_TEMPLATES = {
        # === 해외 사역단체 ===
        'hillsong': {
            'description': 'Hillsong / Young & Free 스타일 - 앰비언트, 모듈레이션 풍부',
            'amp_preference': ['Litigator', 'US Deluxe Nrm', 'Essex A30'],
            'reverb': {'type': 'hall', 'mix': 35, 'decay': 6.0, 'predelay': 50},
            'delay': {'type': 'dual', 'mix': 25, 'feedback': 35, 'note': 'dotted_8th'},
            'effects': ['chorus', 'compression'],
            'eq': {'bass': 5.0, 'mid': 5.5, 'treble': 5.5, 'presence': 6.0}
        },
        'bethel': {
            'description': 'Bethel Music 스타일 - 에지/크런치, 다이나믹',
            'amp_preference': ['Derailed Ingrid', 'Matchstick Ch1', 'Litigator'],
            'reverb': {'type': 'plate', 'mix': 25, 'decay': 4.0, 'predelay': 30},
            'delay': {'type': 'simple', 'mix': 20, 'feedback': 30, 'note': '8th'},
            'effects': ['compression', 'drive'],
            'eq': {'bass': 5.5, 'mid': 6.0, 'treble': 6.0, 'presence': 6.5}
        },
        'traditional': {
            'description': '전통 CCM 스타일 - 클린, 따뜻한 톤',
            'amp_preference': ['US Deluxe Nrm', 'Fullerton Nrm', 'Voltage Queen'],
            'reverb': {'type': 'spring', 'mix': 20, 'decay': 3.5, 'predelay': 20},
            'delay': {'type': 'simple', 'mix': 15, 'feedback': 25, 'note': 'quarter'},
            'effects': ['compression'],
            'eq': {'bass': 5.5, 'mid': 5.0, 'treble': 4.5, 'presence': 4.5}
        },
        'modern': {
            'description': '모던 워십 스타일 - 크런치/하이게인, 강렬한',
            'amp_preference': ['Placater Dirty', 'Cali Rectifire', 'Matchstick Ch1'],
            'reverb': {'type': 'hall', 'mix': 20, 'decay': 4.5, 'predelay': 40},
            'delay': {'type': 'dual', 'mix': 20, 'feedback': 30, 'note': 'dotted_8th'},
            'effects': ['compression', 'drive'],
            'eq': {'bass': 6.0, 'mid': 5.5, 'treble': 6.5, 'presence': 7.0}
        },

        # === 한국 사역단체 스타일 ===
        'markers': {
            'description': '마커스 워십 스타일 - 앰비언트, 공간감, 깔끔한 클린/에지',
            'amp_preference': ['US Deluxe Nrm', 'Litigator', 'Jazz Rivet 120'],
            'reverb': {'type': 'hall', 'mix': 40, 'decay': 7.0, 'predelay': 60},
            'delay': {'type': 'dual', 'mix': 30, 'feedback': 40, 'note': 'dotted_8th'},
            'effects': ['chorus', 'compression'],
            'eq': {'bass': 4.5, 'mid': 5.0, 'treble': 6.0, 'presence': 6.5},
            'signature_songs': ['여호와의 집으로 올라가', '주님의 기쁨', '새벽을 깨우리라']
        },
        'anointing': {
            'description': '어노인팅 스타일 - 따뜻하고 감성적인 클린, 부드러운 리버브',
            'amp_preference': ['US Deluxe Nrm', 'Fullerton Nrm', 'US Double Nrm'],
            'reverb': {'type': 'plate', 'mix': 30, 'decay': 5.0, 'predelay': 40},
            'delay': {'type': 'simple', 'mix': 20, 'feedback': 30, 'note': '8th'},
            'effects': ['compression'],
            'eq': {'bass': 5.5, 'mid': 5.5, 'treble': 5.0, 'presence': 5.0},
            'signature_songs': ['소원', '기도', '은혜 아니면']
        },
        'welove': {
            'description': '위러브 스타일 - 현대적 다이나믹, 에지에서 크런치까지',
            'amp_preference': ['Litigator', 'Matchstick Ch1', 'Derailed Ingrid'],
            'reverb': {'type': 'hall', 'mix': 30, 'decay': 5.5, 'predelay': 45},
            'delay': {'type': 'dual', 'mix': 25, 'feedback': 35, 'note': 'dotted_8th'},
            'effects': ['chorus', 'compression', 'drive'],
            'eq': {'bass': 5.0, 'mid': 6.0, 'treble': 6.5, 'presence': 6.5},
            'signature_songs': ['위러브', '전진하라', '예수 그 이름']
        },
        'ywam': {
            'description': '예수전도단 스타일 - 전통적 CCM, 깔끔하고 따뜻한 클린',
            'amp_preference': ['US Deluxe Nrm', 'Voltage Queen', 'Fullerton Nrm'],
            'reverb': {'type': 'spring', 'mix': 25, 'decay': 4.0, 'predelay': 25},
            'delay': {'type': 'simple', 'mix': 15, 'feedback': 25, 'note': 'quarter'},
            'effects': ['compression'],
            'eq': {'bass': 5.5, 'mid': 5.5, 'treble': 5.0, 'presence': 4.5},
            'signature_songs': ['홀리 그라운드', '날 붙드소서', '천국']
        },
        'teamlook': {
            'description': '팀룩 워십 스타일 - 에너제틱, 에지/크런치, 모던 사운드',
            'amp_preference': ['Matchstick Ch1', 'Litigator', 'Essex A30'],
            'reverb': {'type': 'hall', 'mix': 25, 'decay': 4.5, 'predelay': 40},
            'delay': {'type': 'dual', 'mix': 25, 'feedback': 35, 'note': 'dotted_8th'},
            'effects': ['compression', 'drive'],
            'eq': {'bass': 5.5, 'mid': 6.0, 'treble': 6.5, 'presence': 7.0},
            'signature_songs': ['주님은 좋은 분', '예배합니다', '나의 하나님']
        },
        'iworship': {
            'description': '아이워십 스타일 - 젊고 트렌디, 앰비언트/모던',
            'amp_preference': ['Litigator', 'US Double Nrm', 'Matchstick Ch1'],
            'reverb': {'type': 'glitz', 'mix': 35, 'decay': 6.0, 'predelay': 55},
            'delay': {'type': 'dual', 'mix': 30, 'feedback': 40, 'note': 'dotted_8th'},
            'effects': ['chorus', 'compression'],
            'eq': {'bass': 4.5, 'mid': 5.5, 'treble': 6.5, 'presence': 6.5},
            'signature_songs': ['예수 나의 첫사랑', '하나님을 찬양', '내 영혼아']
        },
        'gcn': {
            'description': 'GCN 스타일 - 경배와찬양, 전통과 현대의 조화',
            'amp_preference': ['US Deluxe Nrm', 'Litigator', 'Fullerton Nrm'],
            'reverb': {'type': 'plate', 'mix': 28, 'decay': 4.5, 'predelay': 35},
            'delay': {'type': 'simple', 'mix': 20, 'feedback': 30, 'note': '8th'},
            'effects': ['compression'],
            'eq': {'bass': 5.0, 'mid': 5.5, 'treble': 5.5, 'presence': 5.5},
            'signature_songs': ['주 품에 품으소서', '주 안에 있는 나에게', '감사함으로']
        },
        'ccd': {
            'description': '씨씨엠 동산 스타일 - 트래디셔널 CCM, 부드럽고 안정적',
            'amp_preference': ['US Deluxe Nrm', 'Fullerton Nrm', 'Voltage Queen'],
            'reverb': {'type': 'room', 'mix': 22, 'decay': 3.5, 'predelay': 25},
            'delay': {'type': 'simple', 'mix': 15, 'feedback': 20, 'note': 'quarter'},
            'effects': ['compression'],
            'eq': {'bass': 5.5, 'mid': 5.0, 'treble': 4.5, 'presence': 4.5},
            'signature_songs': ['주의 음성을 내가 들으니', '저 높은 곳을 향하여', '주 예수보다 더 귀한 것은 없네']
        }
    }

    def __init__(self):
        self.worship_mode = True

    def match(self, profile: ToneProfile) -> PodGoPreset:
        """
        톤 프로필에 맞는 POD Go 프리셋 생성 (v2.0)

        Args:
            profile: ToneProfile 객체 (v2.0)

        Returns:
            PodGoPreset 객체
        """
        gain_cat = profile.gain_category
        eq_cat = profile.eq_category
        style = getattr(profile, 'style_estimate', 'hillsong')

        # 스타일 템플릿 가져오기
        template = self.STYLE_TEMPLATES.get(style, self.STYLE_TEMPLATES['hillsong'])

        # 앰프 선택 (스타일 + 게인 카테고리 기반)
        amp_info = self._select_amp(gain_cat, style, template)

        # 캡 선택
        cab_info = self._select_cab(gain_cat, style)

        # EQ 세팅 계산
        eq_settings = self._calculate_eq(eq_cat, gain_cat, template)

        # 리버브 세팅
        reverb_settings = self._calculate_reverb_v2(
            profile.has_reverb,
            profile.reverb_intensity,
            getattr(profile, 'reverb_type', 'plate'),
            template
        )

        # 딜레이 세팅
        delay_settings = self._calculate_delay_v2(
            profile.has_delay,
            profile.delay_time_ms,
            getattr(profile, 'delay_feedback', 0.3),
            profile.bpm,
            template
        )

        # 이펙트 블록 생성
        effect_blocks = self._create_effect_blocks(profile, template)

        preset = PodGoPreset(
            name=f"CCM_{style.title()}_{gain_cat.title()}",
            amp_model=amp_info['name'],
            amp_model_id=amp_info['id'],
            cab_model=cab_info['name'],
            cab_model_id=cab_info['id'],
            drive=eq_settings['drive'],
            bass=eq_settings['bass'],
            mid=eq_settings['mid'],
            treble=eq_settings['treble'],
            presence=eq_settings['presence'],
            channel_volume=eq_settings['volume'],
            reverb_type=reverb_settings['type'],
            reverb_model_id=reverb_settings.get('model_id'),
            reverb_mix=reverb_settings['mix'],
            reverb_decay=reverb_settings['decay'],
            reverb_predelay=reverb_settings.get('predelay', 0),
            delay_type=delay_settings['type'],
            delay_model_id=delay_settings.get('model_id'),
            delay_time_ms=delay_settings['time_ms'],
            delay_mix=delay_settings['mix'],
            delay_feedback=delay_settings['feedback'],
            effect_blocks=effect_blocks,
            style=style,
            description=template['description']
        )

        return preset

    def _select_amp(self, gain_cat: str, style: str, template: Dict) -> Dict:
        """스타일과 게인에 맞는 앰프 선택"""
        amp_list = self.AMP_MODELS.get(gain_cat, self.AMP_MODELS['edge'])

        # 스타일 우선순위로 앰프 선택
        for amp in amp_list:
            if style in amp.get('style', []):
                return amp

        # 템플릿 선호도 확인
        preferred_amps = template.get('amp_preference', [])
        for pref in preferred_amps:
            for amp in amp_list:
                if amp['name'] == pref:
                    return amp

        # 기본값
        return amp_list[0]

    def _select_cab(self, gain_cat: str, style: str) -> Dict:
        """게인에 맞는 캐비닛 선택"""
        cab_list = self.CAB_MODELS.get(gain_cat, self.CAB_MODELS['edge'])
        return cab_list[0]  # 기본 첫 번째 선택

    def _calculate_eq(self, eq_cat: str, gain_cat: str, template: Dict) -> Dict[str, float]:
        """EQ 세팅 계산"""
        base_eq = template.get('eq', {})

        settings = {
            'drive': 3.0,
            'bass': base_eq.get('bass', 5.0),
            'mid': base_eq.get('mid', 5.0),
            'treble': base_eq.get('treble', 5.0),
            'presence': base_eq.get('presence', 5.0),
            'volume': 5.0
        }

        # Gain 카테고리별 드라이브
        drive_map = {
            'clean': 2.0,
            'edge': 4.5,
            'crunch': 6.0,
            'high_gain': 7.5
        }
        settings['drive'] = drive_map.get(gain_cat, 4.5)

        # EQ 카테고리 조정
        if eq_cat == 'dark':
            settings['treble'] = max(settings['treble'] - 1.5, 3.0)
            settings['presence'] = max(settings['presence'] - 1.0, 3.0)
            settings['bass'] = min(settings['bass'] + 0.5, 7.0)
        elif eq_cat == 'bright':
            settings['treble'] = min(settings['treble'] + 1.0, 8.0)
            settings['presence'] = min(settings['presence'] + 1.0, 8.0)
            settings['bass'] = max(settings['bass'] - 0.5, 3.0)
        elif eq_cat == 'presence':
            settings['treble'] = min(settings['treble'] + 1.5, 8.0)
            settings['presence'] = min(settings['presence'] + 2.0, 9.0)

        return settings

    def _calculate_reverb_v2(
        self,
        has_reverb: bool,
        intensity: float,
        reverb_type: str,
        template: Dict
    ) -> Dict[str, Any]:
        """리버브 세팅 계산 v2"""
        if not has_reverb:
            return {'type': None, 'mix': 0.0, 'decay': 0.0}

        template_reverb = template.get('reverb', {})

        # 타입 매핑
        type_map = {
            'room': 'room',
            'plate': 'plate',
            'hall': 'hall',
            'spring': 'spring',
            'cathedral': 'hall',
            'none': 'room',
            'unknown': template_reverb.get('type', 'plate')
        }
        rev_type = type_map.get(reverb_type, 'plate')
        rev_model = self.REVERB_MODELS.get(rev_type, self.REVERB_MODELS['plate'])

        # 강도 기반 믹스 계산
        base_mix = template_reverb.get('mix', 25)
        mix = base_mix * (0.5 + intensity)  # intensity 0~1 → 0.5~1.5 배
        mix = min(mix, 60)  # 최대 60%

        return {
            'type': rev_model['name'],
            'model_id': rev_model['id'],
            'mix': mix,
            'decay': template_reverb.get('decay', 4.0) * (0.7 + intensity * 0.6),
            'predelay': template_reverb.get('predelay', 30)
        }

    def _calculate_delay_v2(
        self,
        has_delay: bool,
        delay_time_ms: Optional[float],
        delay_feedback: float,
        bpm: float,
        template: Dict
    ) -> Dict[str, Any]:
        """딜레이 세팅 계산 v2"""
        if not has_delay:
            return {'type': None, 'time_ms': 0.0, 'mix': 0.0, 'feedback': 0.0}

        template_delay = template.get('delay', {})
        beat_ms = 60000 / bpm

        # 노트 분할 계산
        note_divisions = {
            'quarter': beat_ms,
            '8th': beat_ms / 2,
            'dotted_8th': beat_ms * 0.75,
            '16th': beat_ms / 4,
            'triplet': beat_ms / 3
        }

        preferred_note = template_delay.get('note', 'dotted_8th')

        if delay_time_ms is None:
            delay_time_ms = note_divisions.get(preferred_note, beat_ms * 0.75)
        else:
            # 가장 가까운 노트 분할 찾기
            closest = min(note_divisions.items(),
                         key=lambda x: abs(x[1] - delay_time_ms))
            delay_time_ms = closest[1]

        # 딜레이 타입 선택
        delay_type = template_delay.get('type', 'simple')
        delay_model = self.DELAY_MODELS.get(delay_type, self.DELAY_MODELS['simple'])

        return {
            'type': delay_model['name'],
            'model_id': delay_model['id'],
            'time_ms': delay_time_ms,
            'mix': template_delay.get('mix', 20),
            'feedback': delay_feedback * 100 if delay_feedback < 1 else delay_feedback
        }

    def _create_effect_blocks(self, profile: ToneProfile, template: Dict) -> List[EffectBlock]:
        """이펙트 블록 생성"""
        blocks = []
        effects = getattr(profile, 'effects', EffectChain())
        template_effects = template.get('effects', [])

        # 컴프레서
        if 'compression' in template_effects or effects.has_compression:
            comp_model = self.COMPRESSOR_MODELS['la_studio']
            ratio = effects.compression_ratio if effects.has_compression else 3.0
            blocks.append(EffectBlock(
                type='Compressor',
                model=comp_model['name'],
                enabled=True,
                params={
                    'peak_reduction': min(ratio, 6.0),
                    'level': 0.0,
                    'mix': 100.0
                }
            ))

        # 드라이브 (오버드라이브 양에 따라)
        if 'drive' in template_effects or effects.overdrive_amount > 0.3:
            drive_model = self.DRIVE_MODELS['teemah']
            blocks.append(EffectBlock(
                type='Distortion',
                model=drive_model['name'],
                enabled=True,
                params={
                    'drive': effects.overdrive_amount * 10,
                    'tone': 5.0,
                    'level': 5.0
                }
            ))

        # 코러스
        if 'chorus' in template_effects or effects.has_chorus:
            chorus_model = self.MODULATION_MODELS['trinity']
            blocks.append(EffectBlock(
                type='Modulation',
                model=chorus_model['name'],
                enabled=True,
                params={
                    'speed': effects.chorus_rate_hz if effects.has_chorus else 1.0,
                    'depth': effects.chorus_depth * 10 if effects.has_chorus else 5.0,
                    'mix': 50.0
                }
            ))

        # 트레몰로
        if effects.has_tremolo:
            trem_model = self.MODULATION_MODELS['tremolo']
            blocks.append(EffectBlock(
                type='Modulation',
                model=trem_model['name'],
                enabled=True,
                params={
                    'speed': effects.tremolo_rate_hz,
                    'intensity': effects.tremolo_depth * 10,
                    'spread': 5.0
                }
            ))

        return blocks

    def to_hlx(self, preset: PodGoPreset, output_path: Path) -> Path:
        """
        POD Go .hlx 프리셋 파일 생성

        Args:
            preset: PodGoPreset 객체
            output_path: 출력 파일 경로 (.hlx)

        Returns:
            생성된 파일 경로
        """
        import numpy as np

        output_path = Path(output_path)
        if not output_path.suffix == '.hlx':
            output_path = output_path.with_suffix('.hlx')

        # HLX 파일 구조 생성
        hlx_data = self._create_hlx_structure(preset)

        # numpy 타입을 Python 네이티브 타입으로 변환
        def convert_numpy(obj):
            if isinstance(obj, dict):
                return {k: convert_numpy(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy(v) for v in obj]
            elif isinstance(obj, (np.integer, np.int64, np.int32)):
                return int(obj)
            elif isinstance(obj, (np.floating, np.float64, np.float32)):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj

        hlx_data = convert_numpy(hlx_data)

        # JSON으로 저장
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(hlx_data, f, indent=2, ensure_ascii=False)

        logger.info(f"HLX preset saved: {output_path}")
        return output_path

    def _create_hlx_structure(self, preset: PodGoPreset) -> Dict:
        """POD Go HLX 파일 구조 생성"""
        # POD Go Edit 호환 HLX 구조
        hlx = {
            "schema": "L6Preset",
            "version": 6,
            "data": {
                "meta": {
                    "name": preset.name,
                    "application": "HX Edit",
                    "build_sha": "generated",
                    "modifieddate": int(datetime.now().timestamp()),
                    "giession_id": str(uuid.uuid4()).replace("-", ""),
                    "author": preset.author
                },
                "device": 2162951,  # POD Go device ID
                "device_version": 50659328,
                "tone": {
                    "dsp0": self._create_dsp_block(preset),
                    "global": {
                        "@pedalstate": 2,
                        "@variax_lockctrls": 0,
                        "@variax_magmode": 1,
                        "@variax_model": 0,
                        "@variax_str1level": 1,
                        "@variax_str2level": 1,
                        "@variax_str3level": 1,
                        "@variax_str4level": 1,
                        "@variax_str5level": 1,
                        "@variax_str6level": 1,
                        "@variax_toneknob": -0.1,
                        "@variax_volumeknob": -0.1
                    },
                    "controller": {}
                }
            }
        }

        return hlx

    def _create_dsp_block(self, preset: PodGoPreset) -> Dict:
        """DSP 블록 생성"""
        dsp = {
            "@model": "HD2_AppDSPFlowPodGo",
            "@position": 0
        }

        block_index = 0

        # 컴프레서 블록
        for effect in preset.effect_blocks:
            if effect.type == 'Compressor':
                dsp[f"block{block_index}"] = {
                    "@model": "HD2_CompLAStudio",
                    "@path": 0,
                    "@position": block_index,
                    "@type": 0,
                    "Level": effect.params.get('level', 0),
                    "Mix": effect.params.get('mix', 100) / 100,
                    "PeakReduc": effect.params.get('peak_reduction', 3)
                }
                block_index += 1

        # 드라이브 블록
        for effect in preset.effect_blocks:
            if effect.type == 'Distortion':
                dsp[f"block{block_index}"] = {
                    "@model": "HD2_DistTeemah",
                    "@path": 0,
                    "@position": block_index,
                    "@type": 0,
                    "Drive": effect.params.get('drive', 5) / 10,
                    "Tone": effect.params.get('tone', 5) / 10,
                    "Level": effect.params.get('level', 5) / 10
                }
                block_index += 1

        # 앰프 블록
        dsp[f"block{block_index}"] = {
            "@model": preset.amp_model_id,
            "@path": 0,
            "@position": block_index,
            "@type": 1,
            "Bass": preset.bass / 10,
            "Mid": preset.mid / 10,
            "Treble": preset.treble / 10,
            "Presence": preset.presence / 10,
            "Drive": preset.drive / 10,
            "ChVol": preset.channel_volume / 10,
            "Master": preset.master / 10,
            "Sag": preset.sag / 10,
            "Hum": preset.hum / 10,
            "Ripple": preset.ripple / 10,
            "Bias": preset.bias / 10,
            "BiasX": preset.bias_x / 10
        }
        block_index += 1

        # 캐비닛 블록
        dsp[f"block{block_index}"] = {
            "@model": preset.cab_model_id,
            "@path": 0,
            "@position": block_index,
            "@type": 2,
            "Level": 0,
            "LowCut": 80,
            "HighCut": 12000,
            "EarlyReflections": 0
        }
        block_index += 1

        # 모듈레이션 블록 (코러스/트레몰로)
        for effect in preset.effect_blocks:
            if effect.type == 'Modulation':
                if 'Chorus' in effect.model:
                    dsp[f"block{block_index}"] = {
                        "@model": "HD2_ChorusTrinity",
                        "@path": 0,
                        "@position": block_index,
                        "@type": 0,
                        "Speed": effect.params.get('speed', 1.0),
                        "Depth": effect.params.get('depth', 5) / 10,
                        "Mix": effect.params.get('mix', 50) / 100,
                        "Mode": 1
                    }
                else:  # Tremolo
                    dsp[f"block{block_index}"] = {
                        "@model": "HD2_TremoloOptical",
                        "@path": 0,
                        "@position": block_index,
                        "@type": 0,
                        "Speed": effect.params.get('speed', 5),
                        "Intensity": effect.params.get('intensity', 5) / 10,
                        "Spread": effect.params.get('spread', 5) / 10
                    }
                block_index += 1

        # 딜레이 블록
        if preset.delay_type:
            dsp[f"block{block_index}"] = {
                "@model": preset.delay_model_id or "HD2_DelaySimple",
                "@path": 0,
                "@position": block_index,
                "@type": 7,
                "Time": preset.delay_time_ms / 1000,  # 초 단위
                "Feedback": preset.delay_feedback / 100,
                "Mix": preset.delay_mix / 100,
                "Level": 0,
                "Tempo": True
            }
            block_index += 1

        # 리버브 블록
        if preset.reverb_type:
            dsp[f"block{block_index}"] = {
                "@model": preset.reverb_model_id or "HD2_ReverbPlate",
                "@path": 0,
                "@position": block_index,
                "@type": 7,
                "Decay": preset.reverb_decay / 10,
                "Mix": preset.reverb_mix / 100,
                "Predelay": preset.reverb_predelay / 1000,
                "Level": 0,
                "LowCut": 80,
                "HighCut": 8000
            }
            block_index += 1

        return dsp

    def to_text(self, preset: PodGoPreset) -> str:
        """프리셋을 텍스트 가이드로 출력"""
        lines = [
            f"{'=' * 50}",
            f"🎸 POD Go Preset: {preset.name}",
            f"{'=' * 50}",
            f"Style: {preset.style.upper()}",
            f"Description: {preset.description}",
            "",
            "━━━ AMP ━━━",
            f"  Model: {preset.amp_model}",
            f"  Drive: {preset.drive:.1f}",
            f"  Bass: {preset.bass:.1f}  Mid: {preset.mid:.1f}  Treble: {preset.treble:.1f}",
            f"  Presence: {preset.presence:.1f}  Ch Vol: {preset.channel_volume:.1f}",
            "",
            "━━━ CAB ━━━",
            f"  Model: {preset.cab_model}",
        ]

        if preset.effect_blocks:
            lines.append("")
            lines.append("━━━ EFFECTS ━━━")
            for block in preset.effect_blocks:
                status = "✓" if block.enabled else "✗"
                lines.append(f"  [{status}] {block.type}: {block.model}")
                for param, value in block.params.items():
                    lines.append(f"      {param}: {value:.1f}")

        if preset.delay_type:
            lines.extend([
                "",
                "━━━ DELAY ━━━",
                f"  Type: {preset.delay_type}",
                f"  Time: {preset.delay_time_ms:.0f}ms",
                f"  Mix: {preset.delay_mix:.0f}%  Feedback: {preset.delay_feedback:.0f}%",
            ])

        if preset.reverb_type:
            lines.extend([
                "",
                "━━━ REVERB ━━━",
                f"  Type: {preset.reverb_type}",
                f"  Mix: {preset.reverb_mix:.0f}%  Decay: {preset.reverb_decay:.1f}",
                f"  Predelay: {preset.reverb_predelay:.0f}ms",
            ])

        lines.extend([
            "",
            f"{'=' * 50}",
            f"Author: {preset.author}",
            f"Created: {preset.created[:10]}"
        ])

        return '\n'.join(lines)

    def get_style_presets(self, style: str) -> List[PodGoPreset]:
        """특정 스타일의 프리셋 세트 반환"""
        if style not in self.STYLE_TEMPLATES:
            style = 'hillsong'

        template = self.STYLE_TEMPLATES[style]
        presets = []

        # 각 게인 레벨별 프리셋 생성
        for gain in ['clean', 'edge', 'crunch']:
            # 가상 프로필 생성
            mock_profile = ToneProfile(
                gain_category=gain,
                eq_category='neutral',
                has_reverb=True,
                reverb_intensity=0.5,
                has_delay=True,
                style_estimate=style,
                confidence=1.0
            )
            mock_profile.effects = EffectChain()

            preset = self.match(mock_profile)
            preset.name = f"{style.title()}_{gain.title()}"
            presets.append(preset)

        return presets

    def get_worship_presets(self) -> List[PodGoPreset]:
        """모든 예배 스타일의 기본 프리셋 반환"""
        all_presets = []
        for style in self.STYLE_TEMPLATES.keys():
            all_presets.extend(self.get_style_presets(style))
        return all_presets


# CLI 테스트
if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO)

    if len(sys.argv) > 1:
        # 오디오 파일에서 분석
        from .tone_analyzer import ToneAnalyzer

        analyzer = ToneAnalyzer()
        profile = analyzer.analyze(Path(sys.argv[1]))

        matcher = PresetMatcher()
        preset = matcher.match(profile)

        print(matcher.to_text(preset))

        # HLX 파일 생성
        if len(sys.argv) > 2:
            output = Path(sys.argv[2])
        else:
            output = Path(f"{preset.name}.hlx")

        matcher.to_hlx(preset, output)
        print(f"\n✓ HLX file saved: {output}")
    else:
        # 스타일별 프리셋 출력
        matcher = PresetMatcher()

        for style in ['hillsong', 'bethel', 'traditional', 'modern']:
            print(f"\n{'#' * 60}")
            print(f"# {style.upper()} STYLE PRESETS")
            print(f"{'#' * 60}")

            presets = matcher.get_style_presets(style)
            for preset in presets:
                print(matcher.to_text(preset))
                print()
