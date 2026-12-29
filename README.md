# VLA-Orin

Jetson AGX Orin 64GB에서 VLA 모델 π0.5(`pi05_libero`)를 돌려 지연, 에너지, 정확도를 분석한 실험의 코드와 원자료입니다.
모델 추론은 Orin에서, LIBERO 시뮬레이션은 별도 서버(CPU)에서 실행합니다. 두 장비는 websocket으로 통신합니다.

전체 결과: **[RESULTS.md](RESULTS.md)** · 원자료 설명: [results/README.md](results/README.md)

## 주요 결과

기준 설정은 BF16, 디노이징 10스텝(N=10), 추론마다 동작 5개 실행(R=5)입니다. 성공률은 LIBERO-Spatial 100회 기준입니다.

| 항목 | 결과 |
|---|---|
| 원본(openpi JAX)과의 일치 | 정규화 MAE 0.0018, 그리퍼 부호 뒤집힘 0/250 |
| 추론 한 번 | 169 ms, 10.2 J |
| 병목 | 프리픽스 LLM 90 ms(53%). 비전 29 ms, 액션 전문가 50 ms |
| 디노이징 10 → 1스텝 | 169 → 127 ms(1.34배), 성공률 100% |
| 프리픽스 KV를 두 번에 한 번만 갱신 | 성공률 82% |
| 프리픽스 LLM W8A8 | 90 → 58 ms, 성공률 75% |
| 프리픽스 LLM W4A16 (모의 양자화) | 성공률 99% |
| 프리픽스 KV INT4 (모의 양자화) | 성공률 100% |

읽을 때 주의할 점:

- 시뮬레이터는 추론이 끝날 때까지 기다립니다. 따라서 성공률에는 지연의 영향이 들어 있지 않습니다.
- W4A16과 KV 양자화는 값만 반올림한 모의 실험이라 속도를 재지 않았습니다. W8A8은 실제 INT8 커널입니다.
- 지연 비율은 FlashRT 기준입니다. openpi를 Orin에서 돌려 비교하지는 않았습니다.
- 조건당 100회이므로 몇 %p 차이는 구분할 수 없습니다.

## 폴더 구조

| 경로 | 내용 |
|---|---|
| `board/` | Orin에서 실행: 설치, 추론 런타임(`policy.py`, `serve.py`, `mp.py`), 측정 스크립트 |
| `server/` | 시뮬레이션 서버에서 실행: 환경 설치, 체크포인트 변환, 보드 배포, LIBERO 클라이언트, 실험 목록(`jobs/`) |
| `analysis/` | 원자료를 읽어 `RESULTS.md`를 만드는 스크립트 |
| `results/` | 폐루프 기록, 보드 측정값, 기준 관측 131개 |
| `third_party/` | 실험에 쓴 버전으로 고정한 서브모듈 |

### 런타임

| 구성 | 버전 |
|---|---|
| 추론 엔진 | [FlashRT](https://github.com/flashrt-project/FlashRT) `f2f04db` (수정 없이 사용) |
| 가중치, 기준 구현 | [openpi](https://github.com/Physical-Intelligence/openpi) `215abfb` |
| 커널 빌드용 헤더 | CUTLASS v4.4.2 |
| 보드 | L4T R36.4.4(JetPack 6), Python 3.10, torch 2.8.0(cu126), cuDNN 9.3.0, MAXN |
| 시뮬레이터 | LIBERO `f78abd6`, robosuite 1.4.1, MuJoCo 3.2.3, OSMesa |

`board/policy.py`는 FlashRT를 openpi의 `pi05_libero` 설정과 같은 입력 형식(프롬프트에 상태값 없음, 고정 노이즈)으로 부르는 부분입니다.
`board/mp.py`는 FlashRT 소스를 고치지 않고 실행 중에 부분별, 스텝별 정밀도를 바꿉니다.

## 재현 방법

준비물: AGX Orin 64GB(JetPack 6, CUDA 12.6), Linux 서버(conda, 디스크 약 50 GB), 서버에서 보드로의 SSH 키 로그인.

```bash
git clone https://github.com/mkjsym/VLA-Orin.git && cd VLA-Orin
git submodule update --init                                      # FlashRT, openpi, CUTLASS
git -C third_party/openpi submodule update --init third_party/libero
cp config.env.example config.env                                 # 보드 주소를 적는다

# 1. 서버: 환경과 체크포인트 (공식 JAX 가중치를 받아 BF16 safetensors로 변환)
bash server/setup_server.sh
bash server/prepare_checkpoint.sh

# 2. 보드: 코드와 엔진 배포, 환경 설치(~/vla 아래, apt 사용 안 함), 커널 빌드
bash server/deploy_board.sh runtime code ckpt ref
ssh <board> 'bash ~/vla/tools/setup_board.sh && bash ~/vla/tools/build_flashrt.sh'

# 3. 원본과 같은 동작이 나오는지 확인
ssh <board> '. ~/vla/env.sh; cd ~/vla/results; python ~/vla/tools/parity.py --ref ref50 --out parity_bf16_s10.json'

# 4. 폐루프 성공률: jobs0이 기준 설정, jobs1~4가 나머지 조건
OUT=results_new bash server/campaign.sh server/jobs/jobs0.txt
```

`campaign.sh`는 출력 폴더(`OUT`, 기본값 `results`)에 이미 기록된 에피소드를 건너뜁니다. 새로 측정하려면 위처럼 다른 폴더를 지정하세요.

FlashRT는 켜질 때마다 행렬곱 알고리즘을 자동으로 고르므로, 서버를 다시 켜면 출력이 조금 달라질 수 있습니다. 관측 50개를 프로세스 4개에서 비교했을 때 동작의 평균 차이는 약 0.0001이었습니다(W8A8 프리픽스 LLM의 오차는 같은 척도로 0.06). 이 때문에 같은 에피소드라도 끝나는 스텝 수가 기록과 다를 수 있습니다.

정책 서버(`board/serve.py`)에는 인증이 없습니다. 신뢰할 수 있는 내부망 주소(`ORIN_HOST`)에만 열어 두세요.

### 실험별 스크립트

| 실험 | 보드에서 실행 | 폐루프 |
|---|---|---|
| 원본과의 일치 | `parity.py` | |
| 1. 지연, 전력, 메모리 분해 | `stages.py`, `sudo bash exp1_power.sh`, `exp1_nsys.sh`, `exp1_mem.py` | |
| 2. 디노이징 스텝, 실행 동작 수 | `stages.py --steps N` | `jobs0`, `jobs1`, `jobs2`, `jobs4` |
| 3. 시간적 재사용 | `exp3_temporal.py`, `reuse_check.py` | `jobs1`(`reuse_every`), `jobs2`(프레임 저장) |
| 4. 혼합 정밀도 | `exp4_mp.py` | `jobs3` |

지연과 전력은 클럭을 고정하고 쟀습니다. `sudo bash ~/vla/tools/clocks.sh save` 후 `max`, 끝나면 `restore`를 실행하세요.

결과 문서 다시 만들기: `python analysis/make_results_md.py` (numpy만 필요)

## 저장소에 없는 것

- **모델 가중치:** 크기와 라이선스 때문에 넣지 않았습니다. `prepare_checkpoint.sh`가 공식 배포처에서 받습니다.
- **실험 3의 프레임 덤프(약 890 MB):** `jobs2.txt`의 첫 줄로 다시 만들 수 있습니다. 여기서 계산한 값은 `results/board/exp3.json`에 있습니다.

## 외부 구성 요소의 라이선스

FlashRT와 openpi는 Apache-2.0, CUTLASS는 BSD-3-Clause, LIBERO는 MIT입니다. π0.5 가중치에는 Gemma 이용 약관이 함께 적용됩니다(openpi의 `LICENSE_GEMMA.txt` 참고).
