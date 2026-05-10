import torch
import numpy as np
import time
import argparse
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

@gluon.jit
def clamp(x, min_val, max_val):
    return gl.minimum(gl.maximum(x, min_val), max_val)

@gluon.jit
def conv2d_kernel(
    img_ptr,            # (H, W) int32 pointer
    filt_ptr,           # (R, S) int32 pointer
    out_ptr,            # (H, W) int32 pointer
    H:  gl.constexpr,
    W:  gl.constexpr,
    R:  gl.constexpr,
    S:  gl.constexpr,
    BLOCK_Y: gl.constexpr,   # S_Y
    BLOCK_X: gl.constexpr,   # S_X
):
    num_blocks_y = gl.cdiv(H, BLOCK_Y)

    pid_y = gl.program_id(0) % num_blocks_y
    pid_x = gl.program_id(0) // num_blocks_y

    offset_y = pid_y * BLOCK_Y
    offset_x = pid_x * BLOCK_X
    
    offs_y = (offset_y + gl.arange(0, BLOCK_Y)).to(gl.int32)
    offs_x = (offset_x + gl.arange(0, BLOCK_X)).to(gl.int32)

    halo_y = R // 2
    halo_x = S // 2
    
    layout: gl.constexpr = gl.BlockedLayout(
        [1, 4],
        [1, 32],
        [2, 16],
        [1, 0],
    )

    acc = gl.full([BLOCK_Y, BLOCK_X], 0, gl.int32, layout=layout)
    
    zero_tile = gl.full([BLOCK_Y, BLOCK_X], 0, gl.int32, layout=layout)

    for ry in range(R):
        for rx in range(S):
            iy = offs_y[:, None] + (ry - halo_y)   # (2, 1)  → broadcasts to (2, 2048)
            ix = offs_x[None, :] + (rx - halo_x)   # (1, 2048)
            
            in_bounds = (
                (iy >= 0) & (iy < H) &
                (ix >= 0) & (ix < W)
            )

            c_iy = gl.minimum(gl.maximum(iy, 0), H - 1)
            c_ix = gl.minimum(gl.maximum(ix, 0), W - 1)

            pix = gl.load(
                img_ptr + c_iy * W + c_ix,
                None,
                eviction_policy='evict_last',
            )
            pix = gl.set_auto_layout(pix, layout)
            pix = gl.where(in_bounds, pix, zero_tile)

            f = gl.load(
                filt_ptr + ry * S + rx,
                None,
                eviction_policy='evict_first',
            )

            acc = acc + pix * f

    out_mask = (offs_y[:, None] < H) & (offs_x[None, :] < W)
    gl.store(
        out_ptr + offs_y[:, None] * W + offs_x[None, :],
        acc,
        mask=out_mask,
    )

def conv2d_gluon(
    img:  np.ndarray,   # (H, W) int32
    filt: np.ndarray,   # (R, S) int32
    device: str = "cuda:0",
) -> np.ndarray:
    H, W = img.shape
    R, S = filt.shape

    d_img  = torch.tensor(img,  dtype=torch.int32, device=device)
    d_filt = torch.tensor(filt, dtype=torch.int32, device=device)
    d_out  = torch.zeros((H, W), dtype=torch.int32, device=device)
    
    BLOCK_SIZE_0 = 2048
    BLOCK_SIZE_1 = 2

    grid = (((H+BLOCK_SIZE_0-1)//BLOCK_SIZE_0) * ((W+BLOCK_SIZE_1-1)//BLOCK_SIZE_1), )

    # conv2d_kernel[grid](
    #     d_img, d_filt, d_out,
    #     H, W, R, S,
    #     BLOCK_Y=32,
    #     BLOCK_X=32,
    # )
    
    conv2d_kernel.run(
        d_img, d_filt, d_out,
        H, W, R, S,
        BLOCK_SIZE_1, BLOCK_SIZE_0,
        warmup=False,
        grid=grid,
        num_warps=32,
        num_stages=2,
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
    
    # _ = conv2d_gluon(img, filt)  # warmup
    
    np.random.seed(42)
    img  = np.random.randint(0, 256, size=(H, W), dtype=np.int32)
    filt = np.random.randint(0, 256, size=(R, S), dtype=np.int32)

    start_time = time.perf_counter()
    out = conv2d_gluon(img, filt)
    end_time = time.perf_counter()
    
    if args.output:
        np.savetxt(args.output, out, fmt="%d")
        np.savetxt("input_image.txt", img, fmt="%d")
        np.savetxt("input_filter.txt", filt, fmt="%d")
        print(f"Output written to {args.output}")

    print(f"Execution time: {(end_time - start_time)*1000:.4f} milliseconds")


if __name__ == "__main__":
    main()
