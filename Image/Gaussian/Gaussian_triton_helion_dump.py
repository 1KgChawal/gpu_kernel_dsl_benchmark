import os
import torch
import triton
import triton.language as tl
from torch._dynamo.testing import rand_strided
import numpy as np
import time
import argparse
import importlib.util
import sys

np.random.seed(42)

def load_module(filepath):
    spec = importlib.util.spec_from_file_location("helion_dump", filepath)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def run_and_get_tensors(filepath, H, W, R, S):
    mod = load_module(filepath)
    
    img = rand_strided(size=(H, W), stride=(W, 1), dtype=torch.int32, device='cuda:0')
    filt = rand_strided(size=(R, S), stride=(S, 1), dtype=torch.int32, device='cuda:0')
    out = rand_strided(size=(H, W), stride=(W, 1), dtype=torch.int32, device='cuda:0')
    
    mod.conv2d_kernel(img, filt, out)
    torch.cuda.synchronize()
    
    img = img.cpu().numpy()
    filt = filt.cpu().numpy()
    out = out.cpu().numpy()

    return img, filt, out

def main():
    parser = argparse.ArgumentParser(description="Run convolution on an image.")
    parser.add_argument("--image_dim_X",  type=int, default=512, help="Width of the image.")
    parser.add_argument("--image_dim_Y",  type=int, default=512, help="Height of the image.")
    parser.add_argument("--filter_dim_X", type=int, default=5,   help="Width of the filter.")
    parser.add_argument("--filter_dim_Y", type=int, default=5,   help="Height of the filter.")
    parser.add_argument("--output", type=str, default=None, help="Path to output file")
    args = parser.parse_args()

    H = args.image_dim_Y
    W = args.image_dim_X
    R = args.filter_dim_Y
    S = args.filter_dim_X
    
    filepath = f"helion_dump_{H}_{W}_{R}_{S}.py"
    filepath = os.path.join("helion_dumps", filepath)
    
    start_time = time.perf_counter()
    img, filt, out = run_and_get_tensors(filepath, H, W, R, S)
    end_time = time.perf_counter()
    
    if args.output:
        np.savetxt(args.output, out, fmt="%d")
        np.savetxt("input_image.txt", img, fmt="%d")
        np.savetxt("input_filter.txt", filt, fmt="%d")
        print(f"Output written to {args.output}")

    print(f"Execution time: {(end_time - start_time)*1000:.4f} milliseconds")
    
if __name__ == "__main__":
    main()