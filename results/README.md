# 원자료

`RESULTS.md`의 결과 표는 이 폴더의 파일에서 계산합니다.

## 폐루프 기록: `<조건>/t<태스크>.jsonl`

에피소드마다 한 줄입니다. 주요 항목은 `success`, `steps`(제어 스텝 수), `replans`(추론 횟수), `infer_ms`(추론별 지연)입니다.
`rtt_ms_p50`과 `wall_s`에는 클라이언트 10개가 보드 하나를 나눠 쓰며 기다린 시간이 들어 있어 지연 지표로 쓸 수 없습니다.

| 폴더 | 조건 |
|---|---|
| `cl_bf16_s<N>` | Spatial, BF16, 디노이징 N스텝, R=5 |
| `*_r10` | 추론마다 동작 10개 실행 |
| `cl_bf16_s10_reuse2` | 프리픽스 KV를 두 번에 한 번만 갱신 |
| `cl_int8_s10` | 프리픽스 LLM과 액션 전문가 W8A8 |
| `l10_*` | LIBERO-10 |
| `mp_<부분>_<정밀도>` | 혼합 정밀도. 정의는 `board/mp_specs.json` |
| `ref_jax_rollout` | openpi JAX 기준(서버 CPU), 10회 |
| `trace_bf16_s10` | 실험 3의 프레임을 저장한 실행, 30회 |

## 보드 측정: `board/`

| 파일 | 만든 스크립트 |
|---|---|
| `parity_<설정>.json` | `parity.py --ref ref50`. `int8enc`는 `FVK_PI05_RTX_INT8_ENCODER_ONLY=1` |
| `stages_<설정>.json` | `stages.py`: 단계별 지연. `vis8`은 `FVK_PI05_RTX_INT8_VISION=1`, `q_*`는 `vis8`과 같은 때 다시 잰 기준값 |
| `exp1/power_<설정>.json` | `exp1_power.sh`: 단계별 전력, 에너지, 사용률 |
| `nsys_{graph,nograph}.json` | `exp1_nsys.sh`: CUDA graph 사용 여부에 따른 커널 시간 |
| `mem.json` | `exp1_mem.py` (`10 bf16`, `1 bf16`, `10 int8`) |
| `exp3.json` | `exp3_temporal.py`: 연속 프레임의 특징, KV, 동작 변화 |
| `exp4.json` | `exp4_mp.py ref100 exp4.json`: 정밀도 조합별 동작 오차 |

## 기준 관측: `ref_obs/<suite>_<task>_<episode>_<추론 순번>.npz`

openpi JAX 서버가 받은 입력(`image`, `wrist`, `state`, `prompt`, `noise`)과 출력(`raw`, `actions`)입니다.
`ref50.txt`는 일치 확인에 쓴 50개, `ref100.txt`는 실험 4에 쓴 108개의 목록입니다.
