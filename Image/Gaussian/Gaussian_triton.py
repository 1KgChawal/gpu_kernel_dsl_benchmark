import torch
import triton
import triton.language as tl
import numpy as np
import time
import argparse

@triton.jit
def conv2d_kernel(
    img_ptr,            # (H, W) int32 pointer
    filt_ptr,           # (R, S) int32 pointer
    out_ptr,            # (H, W) int32 pointer
    H:  tl.constexpr,
    W:  tl.constexpr,
    R:  tl.constexpr,
    S:  tl.constexpr,
    BLOCK_Y: tl.constexpr,   # S_Y
    BLOCK_X: tl.constexpr,   # S_X
):
    pid_y = tl.program_id(0)
    pid_x = tl.program_id(1)
    
    offs_y = pid_y * BLOCK_Y + tl.arange(0, BLOCK_Y)
    offs_x = pid_x * BLOCK_X + tl.arange(0, BLOCK_X)
    
    abs_y = offs_y[:, None]
    abs_x = offs_x[None, :]
    
    halo_y = R // 2
    halo_x = S // 2
    
    acc = tl.zeros((BLOCK_Y, BLOCK_X), dtype=tl.int32)
    
    for ry in tl.static_range(R):
        for rx in tl.static_range(S):
            iy = abs_y - halo_y + ry
            ix = abs_x - halo_x + rx
            
            mask = (iy >= 0) & (iy < H) & (ix >= 0) & (ix < W)
            
            pix = tl.load(
                img_ptr + iy * W + ix,
                mask=mask,
                other=0,
            )
            
            f = tl.load(filt_ptr + ry * S + rx) 
            
            acc += pix * f
            
    out_mask = (abs_y < H) & (abs_x < W)
    tl.store(
        out_ptr + abs_y * W + abs_x,
        acc,
        mask=out_mask,
    )
    
def conv2d_triton(
    img:  np.ndarray,   # (H, W) int32
    filt: np.ndarray,   # (R, S) int32
    device: str = "cuda",
) -> np.ndarray:
    H, W = img.shape
    R, S = filt.shape

    d_img  = torch.tensor(img,  dtype=torch.int32, device=device)
    d_filt = torch.tensor(filt, dtype=torch.int32, device=device)
    d_out  = torch.zeros((H, W), dtype=torch.int32, device=device)

    grid = (
        triton.cdiv(H, 32),
        triton.cdiv(W, 32),
    )

    conv2d_kernel[grid](
        d_img, d_filt, d_out,
        H, W, R, S,
        BLOCK_Y=32,
        BLOCK_X=32,
    )

    torch.cuda.synchronize()
    return d_out.cpu().numpy()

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

    # img  = np.random.randint(0, 256, size=(H, W), dtype=np.int32)
    # filt = np.random.randint(0, 256, size=(R, S), dtype=np.int32)
    
    # _ = conv2d_triton(img, filt)  # warmup
    
    np.random.seed(42)
    img  = np.random.randint(0, 256, size=(H, W), dtype=np.int32)
    filt = np.random.randint(0, 256, size=(R, S), dtype=np.int32)

    start_time = time.perf_counter()
    out = conv2d_triton(img, filt)
    end_time = time.perf_counter()
    
    if args.output:
        np.savetxt(args.output, out, fmt="%d")
        np.savetxt("input_image.txt", img, fmt="%d")
        np.savetxt("input_filter.txt", filt, fmt="%d")
        print(f"Output written to {args.output}")

    print(f"Execution time: {(end_time - start_time)*1000:.4f} milliseconds")


if __name__ == "__main__":
    main()
