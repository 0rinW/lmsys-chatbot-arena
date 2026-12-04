import json
import pandas as pd
import torch

# 1. Hardware check
print("=== HARDWARE ===")
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} | VRAM: {props.total_memory / 1e9:.2f} GB")

# 2. Load data & check schema differences
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

print("\n=== SHAPES & COLUMNS ===")
print(f"Train: {train.shape} | Test: {test.shape}")
print("Train-only columns:", sorted(set(train.columns) - set(test.columns)))
print("Test columns:", list(test.columns))

# 3. Target balance & validity
target_cols = ["winner_model_a", "winner_model_b", "winner_tie"]
print("\n=== TARGET DISTRIBUTION ===")
print(train[target_cols].mean().round(4))
print("Rows where target sum != 1:", (train[target_cols].sum(axis=1) != 1).sum())

# 4. Inspect JSON conversation structure & null traps
def parse_turns(series):
    parsed = series.apply(json.loads)
    n_turns = parsed.apply(len)
    has_null_turn = parsed.apply(lambda lst: any(x is None for x in lst))
    return n_turns, has_null_turn

p_turns, p_null = parse_turns(train["prompt"])
a_turns, a_null = parse_turns(train["response_a"])
b_turns, b_null = parse_turns(train["response_b"])

print("\n=== CONVERSATION STRUCTURE ===")
print(f"Multi-turn prompts (>1 turn): {(p_turns > 1).mean():.2%} (max turns: {p_turns.max()})")
print(f"Null turns -> prompt: {p_null.sum()}, resp_a: {a_null.sum()}, resp_b: {b_null.sum()}")

# 5. Prompt duplication check
n_unique_prompts = train["prompt"].nunique()
print("\n=== PROMPT OVERLAP ===")
print(f"Total rows: {len(train)} | Unique prompts: {n_unique_prompts} | Duplicate rows: {len(train) - n_unique_prompts}")