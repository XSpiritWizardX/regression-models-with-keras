# Keras 回帰モデル — プロジェクトガイド

[ドキュメント索引](README.md) | [English](project-guide.en.md) | [한국어](project-guide.ko.md) | 日本語

## 1. プロジェクト概要

このプロジェクトは TensorFlow と Keras を使用してコンクリートの圧縮強度を予測します。IBM/CognitiveClass のディープラーニング演習を出発点とし、ノートブック形式のサンプルを再利用可能な Python コマンドラインプロジェクトへ再構成しました。

## 2. データセット

IBM CognitiveClass のコンクリート強度データセットを使用します。

### 入力変数

- Cement
- Blast furnace slag
- Fly ash
- Water
- Superplasticizer
- Coarse aggregate
- Fine aggregate
- Age

### 目的変数

- コンクリート圧縮強度

両モデルで同じ乱数シード（42）を使い、同じ学習データと検証データに分割します。学習データだけから求めた平均と標準偏差で両方を標準化します。同じエポックで検証データの平均二乗誤差（MSE）を比較します。値が小さいほど予測誤差が小さいことを示します。

## 3. モデルアーキテクチャ

2 種類のフィードフォワード回帰モデルを用意しています。

### Base model

```text
8 inputs
  -> Dense(50, ReLU)
  -> Dense(50, ReLU)
  -> Dense(1)
```

### Deep model

```text
8 inputs
  -> Dense(50, ReLU)
  -> Dense(50, ReLU)
  -> Dense(50, ReLU)
  -> Dense(50, ReLU)
  -> Dense(50, ReLU)
  -> Dense(1)
```

両モデルで共通して使用する要素:

- TensorFlow/Keras `Sequential`
- 隠れ層の ReLU 活性化関数
- 連続値回帰用の線形出力ニューロン 1 個
- Adam オプティマイザ
- 平均二乗誤差（MSE）損失

アーキテクチャは `build_model()` を通じてパラメータ化されているため、学習パイプラインを書き直さずにモデルの深さを変更できます。

## 4. ローカルセットアップ

```bash
pipenv install -r requirements.txt
```

### Base model の学習

```bash
pipenv run python regression_models.py --model base --epochs 100 --val-split 0.3
```

### Deep model の学習

```bash
pipenv run python regression_models.py --model deep --epochs 100 --val-split 0.3
```

### バッチサイズの指定

```bash
pipenv run python regression_models.py --batch-size 32
```

### 可視化の生成

```bash
pipenv run python visualize_data.py --output-dir figures
```

可視化スクリプトは、ヒストグラム、相関ヒートマップ、各入力変数と Strength の散布図を生成します。
