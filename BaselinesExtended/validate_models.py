"""Quick validation that models build and forward-pass correctly."""
import torch
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# We need to import the classes without triggering the top-level print
# So let's just define them inline for a quick test
from run_transformer_timesnet import FNSPIDTransformer, FNSPIDTimesNet

print("=" * 60)
print("Model Validation")
print("=" * 60)

# Test Transformer for H=3 (original horizon)
t = FNSPIDTransformer(d_input=5, d_model=32, d_output=15, q=8, v=8, h=8, N=4,
                       attention_size=50, dropout=0.1)
n_params = sum(p.numel() for p in t.parameters())
print(f"Transformer params: {n_params:,}")

x = torch.randn(2, 50, 5)
out = t(x)
print(f"Transformer input:  {x.shape}")
print(f"Transformer output: {out.shape}  (expected: [2, 15])")
assert out.shape == (2, 15), f"FAIL: expected (2,15), got {out.shape}"

# Test Transformer for H=200
t200 = FNSPIDTransformer(d_input=5, d_model=32, d_output=1000, q=8, v=8, h=8, N=4,
                          attention_size=50, dropout=0.1)
out200 = t200(x)
print(f"Transformer H=200 output: {out200.shape}  (expected: [2, 1000])")
assert out200.shape == (2, 1000)

# Test TimesNet for H=3
tn = FNSPIDTimesNet(input_features=3, sequence_length=50, output_length=3, num_layers=4)
n_params_tn = sum(p.numel() for p in tn.parameters())
print(f"\nTimesNet params: {n_params_tn:,}")

x2 = torch.randn(2, 3, 50)
out2 = tn(x2)
print(f"TimesNet input:  {x2.shape}")
print(f"TimesNet output: {out2.shape}  (expected: [2, 3])")
assert out2.shape == (2, 3)

# Test TimesNet for H=200
tn200 = FNSPIDTimesNet(input_features=3, sequence_length=50, output_length=200, num_layers=4)
out200_tn = tn200(x2)
print(f"TimesNet H=200 output: {out200_tn.shape}  (expected: [2, 200])")
assert out200_tn.shape == (2, 200)

print("\n" + "=" * 60)
print("ALL VALIDATIONS PASSED")
print("=" * 60)
