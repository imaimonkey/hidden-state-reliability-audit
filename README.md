# Hidden-State Reliability Audit

이 저장소는 zero-shot 수학 추론에서 hidden-state 기반 reliability 신호가
엄격한 통제 아래서 실제 운영 가치로 이어지는지를 검증하는 독립 실험 코드베이스다.

핵심 문장은 다음이다.

`Many hidden-state reliability gains in zero-shot mathematical reasoning weaken substantially once we control for matched scalar confidence, matched self-consistency budgets, and frozen transfer.`

이 프로젝트는 새 hidden-state method나 새 routing algorithm을 제안하지 않는다.
목표는 기존 계열의 강한 주장, 예를 들어 "hidden states know when the model is right"가
matched-scalar, matched-budget, frozen-transfer 조건에서도 얼마나 유지되는지 재평가하는 것이다.

## 논문 프레이밍

주요 입장은 `evaluation and critique`다. hidden-state signal 자체가 존재하는지와,
그 signal이 실제 adaptive-compute policy에서 scalar confidence baseline을 안정적으로 이기는지는
분리해서 본다.

주장 범위는 아래처럼 제한한다.

- 같은 scalar confidence 구간 안에서도 hidden-state 기반 분리 신호는 일부 남을 수 있다.
- 하지만 predictive uplift가 곧 operational routing uplift를 의미하지는 않는다.
- best scalar trigger와 동일한 self-consistency 예산에서 비교하면 hidden/provenance policy의 이득은 약해질 수 있다.
- in-domain에서 보이는 신호도 frozen dataset/model transfer에서는 쉽게 붕괴할 수 있다.
- 따라서 결론은 "hidden-state reliability가 항상 작동한다"가 아니라, 어떤 통제 후에도 무엇이 남는지를 정량화하는 것이다.

## 핵심 질문

1. hidden-state signal은 `same scalar confidence` 통제 안에서도 정답/오답을 분리하는가?
2. scalar-only predictor보다 scalar+hidden predictor가 AUC, accuracy, calibration에서 얼마나 개선되는가?
3. 그 predictive gain이 self-consistency routing gain으로 이어지는가?
4. 동일 평균 호출 수 또는 동일 frontier 예산에서 best scalar trigger를 이기는가?
5. source run에서 학습한 router/threshold를 고정한 채 dataset transfer와 model transfer를 하면 이득이 유지되는가?

## 실험 설계

공식 core matrix는 zero-shot 조건만 사용한다.

- models:
  - `meta-llama/Meta-Llama-3.1-8B-Instruct`
  - `Qwen/Qwen2.5-7B-Instruct`
- datasets:
  - `openai/gsm8k`
  - `math-ai/math500`
- seeds: `11`, `22`, `42`
- total core runs: `2 models x 2 datasets x 3 seeds = 12`

모든 run은 같은 파이프라인을 지난다.

1. `collect`: greedy CoT 응답, 정답 여부, final/mid anchor hidden state, scalar confidence를 수집한다.
2. `decompose`: scalar confidence로 설명되는 hidden variation을 residualize한 뒤 PCA provenance basis를 만든다.
3. `within-bin`: 동일 scalar confidence bin 안에서 hidden/PCA cluster별 accuracy separation을 측정한다.
4. `predictive`: scalar-only 모델과 scalar+provenance 모델의 AUC, accuracy, ECE, log-loss를 비교한다.
5. `decode`: provenance trigger, hidden probe, scalar trigger, random trigger, always self-consistency를 같은 budget axis에서 비교한다.
6. `transfer`: source에서 학습한 router/threshold를 고정하고 dataset/model target run에 적용한다.

## 통제 조건

이 프로젝트에서 중요한 비교 단위는 raw accuracy가 아니라 통제된 차이다.

- `matched scalar confidence`: scalar margin, entropy, answer probability가 유사한 구간 안에서 hidden-state separation을 본다.
- `matched self-consistency budget`: trigger policy가 평균적으로 쓰는 추가 sampling 호출 수를 scalar trigger와 맞춘다.
- `best scalar baseline`: 단일 scalar 하나가 아니라 margin, entropy, answer probability trigger 중 가장 강한 scalar baseline과 비교한다.
- `frozen transfer`: target run에서 threshold나 router를 다시 튜닝하지 않고 source 기준을 그대로 적용한다.

## 주요 산출 지표

논문 판단은 아래 지표를 함께 본다.

- within-bin `delta_acc_mean`
- predictive `AUC gain`, `accuracy gain`, `ECE gain`, `log-loss gain`
- trigger routing gain over greedy baseline
- trigger routing gain over best scalar trigger
- matched-budget frontier gain over best scalar
- average calls ratio versus always self-consistency
- frozen transfer predictive gain and routing gain
- per-error-type AUC 및 provenance/scalar disagreement slice

## 디렉터리 구조

- `HIDDEN_STATE_RELIABILITY_AUDIT.md`: 논문 주장과 해석 원칙
- `HIDDEN_STATE_RELIABILITY_AUDIT.yaml`: project-level experiment spec
- `provenance_gsm8k/configs/proof_protocol_reliability_audit_core.yaml`: 12-run core matrix
- `provenance_gsm8k/configs/proof_protocol_reliability_audit_transfer.yaml`: frozen transfer protocol
- `provenance_gsm8k/src/collect`: hidden state와 scalar confidence 수집
- `provenance_gsm8k/src/decompose`: PCA/residualized basis와 supervised probe
- `provenance_gsm8k/src/analysis`: within-bin, predictive, mechanistic, transfer 분석
- `provenance_gsm8k/src/decode`: self-consistency routing ablation
- `scripts`: Slurm/local 실행 wrapper와 report builder

생성 산출물은 `provenance_gsm8k/outputs`, `results`, `logs` 아래에 쓰이며 Git에는 포함하지 않는다.

## 설치

```bash
cd /path/to/hidden-state-reliability-audit
uv venv .venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt
```

## 공식 실행

준비 상태와 현재 aggregate report를 갱신한다.

```bash
bash run_reliability_audit_prep.sh
```

전체 audit batch를 Slurm으로 제출한다. 기본 동작은 기존 complete artifact가 있는 run을 건너뛰고 필요한 run만 이어서 실행한다.

```bash
bash submit_reliability_audit_all.sh
```

동일한 실행을 action별로 나눠서 호출할 수 있다.

```bash
AUDIT_ACTION=plan bash run_reliability_audit.sh
AUDIT_ACTION=core bash run_reliability_audit.sh
AUDIT_ACTION=transfer bash run_reliability_audit.sh
AUDIT_ACTION=report bash run_reliability_audit.sh
AUDIT_ACTION=all bash run_reliability_audit.sh
```

로컬에서 강제 실행할 때는 아래처럼 호출한다.

```bash
AUDIT_RUN_LOCAL=1 AUDIT_ACTION=all bash run_reliability_audit.sh
```

## 결과 해석 원칙

이 저장소의 report는 hidden-state signal과 operational value를 같은 것으로 취급하지 않는다.

- predictive uplift가 있어도 best scalar 대비 routing uplift가 없으면 `signal survives, policy does not`로 해석한다.
- baseline 대비 adaptive-compute gain이 있어도 scalar trigger가 같은 budget에서 같은 gain을 내면 hidden-state claim은 약해진다.
- transfer에서 routing gain이 사라지면 in-domain tuning artifact 가능성을 우선 검토한다.
- `provenance beats scalar everywhere` 같은 전면적 주장은 이 프로젝트의 목표가 아니다.

최종 논문 방향은 robust hidden-state method 소개가 아니라, 강한 hidden-state reliability 주장이 어떤 통제 후에 얼마나 약해지는지를 보여주는 감사/audit 논문이다.
