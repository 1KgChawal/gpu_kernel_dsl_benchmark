import os
import subprocess
import argparse
import torch
import triton
import triton.language as tl
import numpy as np
import time
  
def gen_triton_code(H, W, R, S):
    env = os.environ.copy()
    env["HELION_PRINT_OUTPUT_CODE"] = "1"
    cmd = [
        "python", "Gaussian_helion.py",
        "--image_dim_X", str(W),
        "--image_dim_Y", str(H),
        "--filter_dim_X", str(S),
        "--filter_dim_Y", str(R),
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if result.returncode != 0:
        print("Error running Gaussian_helion.py:")
        print(result.stderr)
        raise RuntimeError("Failed to generate Triton code.")
    
    with open(f"helion_dump_{H}_{W}_{R}_{S}.py", "w") as f:
        f.write(result.stderr)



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
    
    gen_triton_code(H, W, R, S)

if __name__ == '__main__':
    main()