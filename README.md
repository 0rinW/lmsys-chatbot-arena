# READ ME FILE

Leak free `StratifiedGroupKFold` pipeline, combining pairwise features, LightGBM, Bradley-Terry-Davidson (BTD) cross modal skill distillation

## file execution order
1. `python src/inspect_data.py` - audit schema
2. `python src/baseline.py` - 5 fold TF-IDF training + structural linear baseline with Swap-TTA (`OOF: 1.04471`).
3. `python src/features_lgbm.py` - extract prompt alignment features & train 5 fold LightGBM (`OOF: 1.01491`).
4. `python src/novelty_bt.py` - fit BTD latent ratings, distill text only skill predictors, train symmetric meta stack, export `models/error_analysis.txt` (`OOF: 1.01368`).
