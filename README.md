# 강화학습 첫걸음 — 보상에서 기억까지

**정답을 알려 주지 않아도, 해 보고 받은 보상만으로 배우는 기계** — 강화학습을 처음 공부하는 분을 위한 한국어 강의 자료입니다. 강아지 훈련과 봄날의 초원길(겨울에는 얼어붙은 빙판길) 이야기에서 출발해, 강화학습의 기본 개념을 손계산으로 하나씩 익힙니다. 이어서 실제 아타리 게임 화면을 다루는 법을 배우고, 마지막에는 "한 번 잘된 일을 기억하는" 에이전트 MFEC를 논문과 코드로 끝까지 읽습니다.

> **웹사이트에서 읽기** → **[minbang.github.io/RL-STUDY](https://minbang.github.io/RL-STUDY/)**  
> 목차와 검색, 수식 표시를 갖춘 읽기용 사이트입니다. 본문을 드래그하면 **형광펜**으로 칠할 수 있습니다(칠한 곳은 지금 쓰는 브라우저에만 저장됩니다).
>
> **PDF로 내려받기** → [통합본(강의 전체)](https://minbang.github.io/RL-STUDY/pdf/RL-STUDY-full.pdf) · [1막](https://minbang.github.io/RL-STUDY/pdf/act1-foundations.pdf) · [2막](https://minbang.github.io/RL-STUDY/pdf/act2-episodic-control.pdf)  
> 표지와 저자 소개, 쪽 번호가 붙은 차례, 책갈피를 넣어 한 권씩 묶었습니다. 통합본에는 용어 사전도 부록으로 들어 있습니다. 장 하나만 받으려면 웹사이트에서 장 제목 옆의 'PDF' 버튼을 누르세요.

> **자매 강의**: 『[딥러닝으로 배우는 자연어 처리](https://github.com/MinBang/LLM-STUDY)』(LLM-STUDY). 수학이 낯설면 그 강의의 [0막](https://github.com/MinBang/LLM-STUDY/tree/main/act0-math)(벡터, 확률, 미분 등)을 함께 펼쳐 보세요.
>
> **누구나 자유롭게 쓸 수 있도록 공개한 자료입니다.** 글과 그림은 CC BY 4.0, 코드는 MIT 라이선스를 따릅니다. 이 자료는 **Anthropic의 AI인 Claude**(Claude Code)로 만들었습니다. 자세한 내용은 아래 [공개와 라이선스](#공개와-라이선스), [Claude로 만든 자료입니다](#claude로-만든-자료입니다)를 참고하세요.

![강의 지도. 1막 기초 여섯 장(1.1 강화학습이란, 1.2 초원길 이야기, 1.3 개념 정리, 1.4 몬테카를로와 Q-학습, 1.5 미끄러운 길, 1.6 아타리)에서 2막 에피소드 기억(2.1 MFEC, 2.2 NEC 준비 중), 3막 가치 근사(3.1 DQN, 3.2 Double DQN 준비 중), 4막 정책 경사(4.1 A2C, 4.2 A3C 준비 중)로 갈라진다](images/fig01_course_map.png)

## 이 강의가 던지는 질문 — 몇 판 만에 배우는가

사람은 처음 보는 게임도 몇 판이면 요령을 익힙니다. 2015년, 아타리 게임에서 사람 수준에 이른 강화학습 프로그램 DQN은 게임 하나를 배우는 데 수천만 프레임, 사람으로 치면 수백 시간을 썼습니다. 이 강의는 이 차이가 어디서 오는지, 어떻게 줄일 수 있는지를 따라갑니다.

**1막**은 뒤의 모든 막이 함께 쓰는 바탕이고, **이야기를 먼저, 이름은 나중에** 붙입니다. 먼저 배경지식 없이 강아지 보리의 이야기를 따라갑니다. 봄날의 초원길에서 보리는 처음에 아무렇게나 걷다가, 판이 끝날 때마다 점수표를 고치고 가끔은 새 방향도 시험해 보며 가장 짧은 길을 스스로 찾아냅니다. 그다음 그 장면들에 강화학습의 정식 이름과 수식을 붙입니다. 예를 들어 보리의 점수표는 '가치 함수'가 됩니다. 이어서 1.2의 방법처럼 판이 끝나야 배우는 방법(몬테카를로)과, 판이 길어질 때를 위해 한 걸음마다 배우는 방법(Q-학습)을 익힙니다. 겨울에 초원이 얼어 미끄러운 빙판길이 되면, 같은 방향으로 내디뎌도 결과가 달라지는 환경(확률적 환경)을 다룹니다. 마지막으로 실제 게임 화면을 학습 무대(환경)로 다루는 법을 익힙니다.

**2막**의 MFEC는 "한 번 잘된 일을 기억해 두면 훨씬 빨리 배운다"는 생각으로 이 질문에 답합니다. 1.2에서 보리가 쓴 '가장 좋은 기록'도 바로 이 생각입니다. 그리고 이 생각이 언제 통하지 않는지도 함께 봅니다.

1.2부터 매 장은 그 장의 방법으로 같은 4×4 격자를 건너 보고 기록표에 줄을 더합니다. 보리가 출발 칸에서 간식을 든 주인에게 가는 16칸짜리 길이고, 군데군데 구덩이가 있습니다. 1.2~1.4는 봄날의 초원길(내디딘 대로 한 칸 가는 결정론적 환경), 1.5부터는 같은 초원이 얼어붙은 겨울의 빙판길(옆으로 미끄러지기도 하는 확률적 환경)입니다. 표의 '지도를 아는가'는 어느 칸에서 어느 방향으로 가면 어디에 닿는지를 미리 아는지를 뜻합니다. 지도를 알면 한 판도 걸어 보지 않고 계산만으로 가장 좋은 길을 구할 수 있습니다(가치 반복). 아래는 2.1까지 마친 기록표입니다.

| 방법 | 지도를 아는가 | 봄 초원길(결정론적): 몇 판 만에 길을 익히나(중앙값) | 겨울 빙판길(확률적): 성공률 | 장 |
|---|---|---|---|---|
| 무작위로 걷기 | 쓰지 않음 | 익히지 못함(성공률 1.4%, 처음 성공까지 중앙값 48판) | 1.4% | 1.2 / 1.5 |
| 가장 좋은 기록(1.2의 방법) | 모른다 | 45판(처음 성공한 바로 그 판) | 4.1% | 1.2·1.4 / 1.5 |
| 가치 반복으로 구한 최적 정책 | 안다 | 해 볼 필요 없음(계산, 6걸음·100%) | 74.3% | 1.3 / 1.5 |
| 몬테카를로(평균) | 모른다 | 58.5판 | 65.6% | 1.4 / 1.5 |
| Q-학습 | 모른다 | 108.5판 | 74.6% | 1.4 / 1.5 |

봄 초원길의 판 수는 1.4에서 같은 조건(할인율 0.99, 탐험 확률 ε = 0.1, 200번 되풀이)으로 잰 중앙값이고, 겨울 빙판길의 성공률은 1만 판을 학습한 뒤의 값입니다(무작위 씨앗 5개로 실험한 평균). '가장 좋은 기록'은 한 번 잘된 결과를 그대로 믿는 규칙이라, 봄에는 가장 빠르고 겨울에는 운 좋았던 기록에 속습니다. 숫자는 모두 이 저장소의 `rlstudy` 꾸러미로 계산했고, 장마다 숫자를 다시 만드는 명령을 남겨 두었습니다.

## 그림으로 미리 보기

| | |
|---|---|
| [![봄날의 초원길에서 보리가 300판 뒤에 만든 점수표와, 그 점수를 따라 걸은 6걸음 길](act1-foundations/ch02-spring-meadow/images/fig15_scores_final.png)](act1-foundations/ch02-spring-meadow/README.md) | [![가치 반복이 진행되며 목표에서부터 가치가 퍼져 나가 최적 정책이 된다](act1-foundations/ch03-rl-concepts/images/fig10_value_iteration.png)](act1-foundations/ch03-rl-concepts/README.md) |
| **1.2** 보리가 스스로 찾은 길 — 점수표를 따라 걷기(탐욕 정책) | **1.3** 지도를 알면 바로 계산한다 — 가치 반복 |
| [![아타리 화면을 흑백으로 바꾸고 두 프레임의 최댓값을 84×84로 줄이는 전처리](act1-foundations/ch06-atari-environment/images/fig05_preprocessing_pipeline.png)](act1-foundations/ch06-atari-environment/README.md) | [![가장 좋은 기록(MFEC의 규칙)은 미끄럽지 않은 봄 초원길을 가장 빨리 익히지만, 미끄러운 겨울 빙판길에서는 운 좋았던 기억에 속는다](act2-episodic-control/ch01-mfec/images/fig07_frozenlake_mfec.png)](act2-episodic-control/ch01-mfec/README.md) |
| **1.6** 게임 화면을 숫자 7,056개로 — 전처리 | **2.1** 한 번 잘된 일을 기억하기 — 빠르지만 운에 속는다 |

그림을 누르면 해당 장으로 이동합니다.

## 장 목록

### 1막. 강화학습의 기초 — [막 소개](act1-foundations/README.md)

| 장 | 제목 | 이 장에서 배우는 것 |
|---|---|---|
| 1.1 | [강화학습이란 — 보상으로 배우는 기계](act1-foundations/ch01-what-is-rl/README.md) | 보리의 '앉아' 훈련, 지도학습·비지도학습·강화학습의 차이, 강화학습이 해낸 일 |
| 1.2 | [봄날의 초원길 — 보리가 스스로 길을 찾기까지](act1-foundations/ch02-spring-meadow/README.md) | 배경지식 없이 이야기로: 무작위로 걷기, 한 판 정산, 점수표, 탐욕 정책, 할인율, 탐험과 활용, ε 줄이기, 최적 정책 |
| 1.3 | [이야기에 이름 붙이기 — MDP와 벨만 방정식](act1-foundations/ch03-rl-concepts/README.md) | 1.2의 장면에 붙이는 정식 이름과 수식: 확률 변수로 본 강화학습 문제, 마르코프 결정 과정(MDP)의 다섯 요소, 기대 리턴과 가치 함수 V·Q, V와 Q의 관계에서 유도하는 벨만 기대·최적 방정식, 동적 계획법(정책 반복, 가치 반복), 모델을 모를 때의 강화학습과 가치 기반·정책 기반, ε-탐욕, Gymnasium 코드 |
| 1.4 | [판이 길어지면 — 몬테카를로와 Q-학습](act1-foundations/ch04-monte-carlo-and-td/README.md) | 판이 끝나야 배우는 문제, 몬테카를로와 점진적 평균, 시간차 학습, Q 표를 손으로 채우는 Q-학습 |
| 1.5 | [미끄러운 빙판길 — 확률이 섞인 환경](act1-foundations/ch05-stochastic-lake/README.md) | 결정론적 환경과 확률적 환경, 전이 확률, 기댓값과 확률적 벨만 방정식, 학습률과 평균 내며 배우기 |
| 1.6 | [아타리 오락실 — 게임 화면을 환경으로](act1-foundations/ch06-atari-environment/README.md) | 아타리 실험대 ALE와 Gymnasium 코드, 프레임 건너뛰기와 끈적한 행동, 최대 풀링, 84×84 전처리, 목숨과 에피소드 |

### 2막. 에피소드 기억 계보 — [막 소개](act2-episodic-control/README.md)

| 장 | 제목 | 이 장에서 배우는 것 |
|---|---|---|
| 2.1 | [MFEC — 한 번 잘된 일을 기억하는 에이전트](act2-episodic-control/ch01-mfec/README.md) | 비슷한 기억 찾기(k-최근접 이웃), 화면 줄이기(무작위 투영), 행동마다 가장 좋은 기록을 적는 기억 표(Q^EC), 짧은 구현과 [episodic-control](https://github.com/MinBang/episodic-control) 저장소 읽기, Ms. Pac-Man 학습 |
| 2.2 | NEC(준비 중) | 신경망으로 배우는 화면 표현(임베딩)과 미분할 수 있는 기억 |

### 준비 중인 계보

- **3막. 가치 근사 계보**: 3.1 DQN, 3.2 Double DQN — 신경망으로 가치를 일반화하기
- **4막. 정책 경사 계보**: 4.1 A2C, 4.2 A3C — 정책을 직접 고치기

## 실행 환경

```bash
pip install -r requirements.txt       # numpy, matplotlib, koreanize-matplotlib, pillow, gymnasium, ale-py
python act1-foundations/ch03-rl-concepts/images/make_figures.py       # 장의 그림을 다시 그리고 숫자를 다시 계산
```

- Python 3.10 이상, CPU만으로 충분합니다. 아타리 게임 ROM은 `ale-py`에 들어 있습니다.
- `rlstudy/`: 장들이 함께 쓰는 작은 꾸러미입니다. 4×4 격자 환경과 표로 푸는 알고리즘(`frozenlake.py`), 1.2 이야기 속 보리의 배우는 법(`meadow.py`), 아타리 전처리(`atari.py`), 최근접 이웃과 무작위 투영(`knn.py`), 짧은 MFEC(`mfec.py`)가 들어 있습니다. `bandit.py`(간식 통 실험)는 옛 1.1의 실험으로 남겨 두었습니다.
- 실습 노트북: 1.2 폴더의 `01_build_meadow_story.ipynb`(이야기와 개념을 코드로), 1.4 폴더의 `02_build_mc_and_q_learning.ipynb`(몬테카를로와 Q-학습). `pip install jupyter` 뒤 열어 차례로 실행합니다.
- 장마다 `images/make_figures.py`가 그 장의 그림을 그리고 본문의 숫자를 다시 계산합니다. 시간이 오래 걸리는 계산(2.1의 Ms. Pac-Man 학습 등)은 결과 파일을 함께 두었습니다.
- 웹사이트와 PDF: `pip install -r tools/requirements-site.txt` 뒤 `python tools/build_site.py`(사이트) → `python tools/build_pdf.py`(PDF, Node.js와 Playwright 필요) → `python tools/build_site.py`(PDF 내려받기 버튼을 붙여 다시).

## 공개와 라이선스

이 강의는 누구나 강화학습을 원리부터 배울 수 있도록 **공공의 목적으로 공개한 자료**입니다. 학생, 개발자, 연구자, 교사 누구나 무료로 읽고 실습할 수 있고, 학교 수업이나 사내 교육, 스터디 교재로 써도 됩니다.

| 대상 | 라이선스 | 전문 |
|---|---|---|
| **글과 그림**: 모든 문서(.md), 그림(.png) | [크리에이티브 커먼즈 저작자표시 4.0 국제(CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/deed.ko) | [LICENSE-CC-BY-4.0](LICENSE-CC-BY-4.0) |
| **코드**: `rlstudy/`, 그림을 그리는 `make_figures.py` | MIT 라이선스 | [LICENSE](LICENSE) |

두 라이선스 모두 출처를 밝히기만 하면 복제, 수정, 재배포, 상업적 이용까지 자유롭게 허락합니다. 옮겨 쓰거나 고쳐 쓸 때는 다음처럼 출처를 밝혀 주세요.

> 출처: 『강화학습 첫걸음 — 보상에서 기억까지』, MinBang, https://github.com/MinBang/RL-STUDY (CC BY 4.0)

아타리 게임 ROM과 에뮬레이터(ALE, `ale-py`), Gymnasium은 이 라이선스에 포함되지 않으며 각자의 라이선스를 따릅니다. 그림에 실린 게임 화면도 마찬가지입니다.

## Claude로 만든 자료입니다

이 강의는 **Anthropic의 AI인 Claude**를 개발 도구 **Claude Code**에서 활용해 만들었습니다. 대상 독자와 막·장 구성, 다룰 알고리즘(MFEC) 같은 큰 방향은 저장소 운영자가 정하고 결과를 검토했습니다. 장 설계와 본문, 비유와 그림, `rlstudy` 꾸러미와 실험은 Claude가 작성했습니다.

- **검증 방법**: 본문의 숫자는 모두 `rlstudy`와 장마다 둔 `make_figures.py`를 실제로 실행해 얻었고, 본문의 코드와 출력은 실행한 그대로 옮겼습니다. 짧은 MFEC 구현은 episodic-control 저장소의 기억 구조와 같은 값을 내는지 대조했습니다. 수식 표시 오류와 끊어진 링크는 도구로 점검했습니다.
- **한계**: AI가 작성한 자료이므로 틀린 설명이나 어색한 문장이 있을 수 있습니다. 논문 링크 일부는 작성 환경에서 직접 열어 보지 못했습니다. 잘못된 곳을 발견하면 [이슈](https://github.com/MinBang/RL-STUDY/issues)로 알려 주세요.

## 저장소 구조

```
RL-STUDY/
├── README.md                 이 문서
├── GLOSSARY.md               용어 사전
├── STYLE_GUIDE.md            집필 가이드
├── requirements.txt
├── images/                   강의 지도와 장마다 붙이는 이정표(milestones/)
├── tools/                    웹사이트(build_site.py)와 PDF(build_pdf.py)를 만드는 도구
├── docs/                     만들어 둔 웹사이트(GitHub Pages가 이 폴더를 보여 준다)
├── pdf/                      장·막·통합본 PDF
├── rlstudy/                  장들이 함께 쓰는 코드(4×4 격자, 초원길 이야기, 간식 통, 아타리, 최근접 이웃, MFEC)
├── act1-foundations/         1막. 강화학습의 기초(1.1~1.6)
│   └── chNN-.../             README.md(본문), images/(그림과 make_figures.py)
└── act2-episodic-control/    2막. 에피소드 기억 계보
    └── ch01-mfec/            2.1 MFEC
```
