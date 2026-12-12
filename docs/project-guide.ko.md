# Keras 회귀 모델 — 프로젝트 가이드

[문서 인덱스](README.md) | [English](project-guide.en.md) | 한국어 | [日本語](project-guide.ja.md)

## 1. 프로젝트 개요

이 프로젝트는 TensorFlow와 Keras를 사용하여 콘크리트 압축 강도를 예측합니다. IBM/CognitiveClass의 딥러닝 실습에서 시작했으며, 노트북 중심의 예제를 재사용 가능한 Python 명령줄 프로젝트로 재구성했습니다.

## 2. 데이터셋

이 프로젝트는 IBM CognitiveClass 콘크리트 강도 데이터셋을 사용합니다.

### 입력 변수

- Cement
- Blast furnace slag
- Fly ash
- Water
- Superplasticizer
- Coarse aggregate
- Fine aggregate
- Age

### 목표 변수

- 콘크리트 압축 강도

두 모델은 같은 난수 시드(42)로 데이터를 동일하게 분할합니다. 훈련 데이터의 평균과 표준편차로 훈련 데이터와 검증 데이터를 모두 표준화합니다. 같은 에포크에서 검증 평균 제곱 오차(MSE)를 비교합니다. 값이 작을수록 예측 오차가 작습니다.

## 3. 모델 구조

프로젝트는 두 개의 피드포워드 회귀 모델 구조를 제공합니다.

### 기본 모델

```text
8 inputs
  -> Dense(50, ReLU)
  -> Dense(50, ReLU)
  -> Dense(1)
```

### 심층 모델

```text
8 inputs
  -> Dense(50, ReLU)
  -> Dense(50, ReLU)
  -> Dense(50, ReLU)
  -> Dense(50, ReLU)
  -> Dense(50, ReLU)
  -> Dense(1)
```

두 모델 모두 다음을 사용합니다.

- TensorFlow/Keras `Sequential`
- 은닉층 ReLU 활성화 함수
- 연속값 회귀를 위한 하나의 선형 출력 뉴런
- Adam 옵티마이저
- 평균제곱오차(MSE) 손실 함수

모델 구조는 `build_model()`을 통해 매개변수화되어 있으므로 학습 파이프라인 전체를 다시 작성하지 않고도 깊이를 변경할 수 있습니다.

## 4. 로컬 설정

```bash
pipenv install -r requirements.txt
```

### 기본 모델 학습

```bash
pipenv run python regression_models.py --model base --epochs 100 --val-split 0.3
```

### 심층 모델 학습

```bash
pipenv run python regression_models.py --model deep --epochs 100 --val-split 0.3
```

### 배치 크기 지정

```bash
pipenv run python regression_models.py --batch-size 32
```

### 시각화 생성

```bash
pipenv run python visualize_data.py --output-dir figures
```

시각화 스크립트는 히스토그램, 상관관계 히트맵, 입력 변수와 강도 간의 산점도를 생성합니다.
