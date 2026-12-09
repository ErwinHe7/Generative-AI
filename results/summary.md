Test set: 2372 headlines ({'bearish': 345, 'bullish': 475, 'neutral': 1552}), device: cuda

| Method | Accuracy | Macro-F1 | Bearish F1 | Bullish F1 | Neutral F1 | ms / headline |
|---|---:|---:|---:|---:|---:|---:|
| knn_baseline | 0.800 | 0.687 | 0.521 | 0.656 | 0.883 | 1.9 |
| zero_shot | 0.221 | 0.223 | 0.310 | 0.357 | 0.004 | 6.8 |
| few_shot_rag | 0.244 | 0.248 | 0.304 | 0.268 | 0.173 | 19.4 |
| fine_tuned | 0.916 | 0.891 | 0.856 | 0.878 | 0.941 | 12.2 |
