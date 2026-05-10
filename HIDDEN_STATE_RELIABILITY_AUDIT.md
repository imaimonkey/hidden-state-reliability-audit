# Hidden-State Reliability Audit

핵심 질문은 새 hidden-state method를 제안하는 것이 아니라, 기존 계열의 주장들이
엄격한 통제 아래서 얼마나 유지되는지 평가하는 것이다.

고정 문장:

`Many hidden-state reliability gains in zero-shot mathematical reasoning weaken substantially once we control for matched scalar confidence, matched self-consistency budgets, and frozen transfer.`

## 목표

- `hidden states know when the model is right` 같은 강한 일반론 대신
  실제로 재현되는 범위를 좁힌다.
- predictive gain, within-bin separation, matched-budget routing, frozen transfer를
  한 패키지로 다시 평가한다.
- `signal exists`와 `operational value exists`를 분리해서 본다.

## 주요 가설

- 같은 scalar confidence strata 안에서도 hidden-state signal은 어느 정도 남는다.
- 하지만 그 signal이 best scalar baseline을 일관되게 이기는 operational policy로
  이어지지는 않을 수 있다.
- frozen transfer에서는 in-domain보다 더 쉽게 붕괴한다.
- hidden probe가 provenance/PCA 계열보다 자주 더 강한 상한선이 될 수 있다.

## 패키지 구성

- core matrix: GSM8K + MATH-500, 2 models x 3 seeds
- transfer suite: dataset transfer + model transfer
- final report: claim별 유지/붕괴 비율, weak slice, contradiction slice

## 최종 산출물

- `results/reliability_audit/core`
- `results/reliability_audit/transfer`
- `results/reliability_audit/report/reliability_audit_report.md`

## 해석 원칙

- `predictive uplift`와 `routing uplift`를 분리한다.
- `provenance beats scalar everywhere` 같은 문장은 금지한다.
- 핵심 결론은 새 method 소개가 아니라 `what survives robust controls`다.
