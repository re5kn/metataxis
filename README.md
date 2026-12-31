# メタタクシス

音楽は「何を、どれだけ強く制約するか」で書ける、という理論を、計算と音で確かめるリポジトリです。クセナキスの『形式化された音楽』を出発点に Claude が組み立てた提案で、クセナキス自身の説ではありません。

作曲家は制約だけを決め、制約していないことは最も偏りのない偶然にゆだねます。式は一つだけです。

```math
P(x) = \frac{1}{Z}\,\mu(x)\,\exp\Bigl(-\sum_i \lambda_i\,\varphi_i(x)\Bigr)
```

x は音の並び方、φ は制約が量るもの、λ は制約の強さ、μ は何も制約しないときの確率です。

## いまあるもの

| 段 | 内容 | 結果 |
| --- | --- | --- |
| 1 土台 | [六つの手法の導出と『GENDY3』](docs/derivations.md) | 六つとも式から出る。『GENDY3』は、歩みの道筋としてなら式に乗る |
| 2 相 | [溶ける音階](docs/melting.md) | 声部が一人ずつなら変わり目のない溶け方、引き合うなら突然の溶け方になる。聞き比べは1人が15組中14組を正しく並べ、基準を満たした |
| 3 変容 | [音階から別の音階へ移る道](docs/passages.md) | 両端だけを決めた道は、すぐ溶け、最後に急に固まる。1人の聞き比べでは、ほかの道より自然とは聞こえず、三つ目の賭けはこの設定では外れ。『ボレロ』の緊張はこれから |
| 4 階層 | [粒の結びつき](docs/grains.md) | 粒はまったく同じで、並べ方だけが違う雲ができた。1人の聞き比べでは12問中10問正解で、違いは聞き分けられた |
| 4 階層 | [場面の並べ方](docs/scenes.md) | 1人の聞き比べでは15組中10組で、強さの順に並べられず、五つ目の賭けはこの設定では外れ |
| 5 戦略 | [指揮者のいない合奏](docs/ensemble.md) | 強さを変えず、聞く範囲を広げるだけで、46人の拍がそろう |
| 6 統合 | [『Syntaxis』](docs/syntaxis.md) | 六つの部門をすべて使った3分12秒の曲。出来を耳で決めるのはこれから |

段とは別に、同じ式で鳴るアシッドベースの曲 [『Texis』](docs/texis.md) があります。ブラウザで鳴らしながら、制約の強さをレバーで動かせます（`web/texis/`）。

『ボレロ』で緊張の定義を試す仕事（二つ目の賭け）が残っています。

## 動かし方

```sh
pip install -e ".[test]"
python -m metataxis check        # 第1段の数値を表示
python -m metataxis melt out     # 第2段の音（WAV）を out/ に書き出す
python -m metataxis passage out  # 第3段の音を out/ に書き出す
python -m metataxis grains out   # 第4段の音（粒）を out/ に書き出す
python -m metataxis scenes out   # 第4段の音（場面）を out/ に書き出す
python -m metataxis ensemble out # 第5段の音を out/ に書き出す
python -m metataxis syntaxis out # 第6段の曲を out/ に書き出す
pytest
```

## 構成

- `law.py`：中心の式。確率、自由、緊張の計算と、平均から強さを求める `fit`
- `methods.py`：六つの手法
- `gendy.py`：『GENDY3』の折れ点の歩き方
- `sieve.py`：ふるい
- `melt.py`：溶ける音階
- `passage.py`：音階から別の音階へ移る道
- `grains.py`：粒の結びつき
- `scenes.py`：場面の並べ方
- `ensemble.py`：指揮者のいない合奏
- `syntaxis.py`：一曲『Syntaxis』
- `synth.py`：音の列を WAV にする
