import torch
import triton
import numpy as np
import time
import argparse

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

@gluon.jit
def conv2d_kernel(
    img_ptr,
    filt_ptr,
    out_ptr,
    H:       gl.constexpr,
    W:       gl.constexpr,
    R:       gl.constexpr,
    S:       gl.constexpr,
    BLOCK_Y: gl.constexpr,
    BLOCK_X: gl.constexpr,
):
    pid_y = gl.program_id(0)
    pid_x = gl.program_id(1)

    BLOCK: gl.constexpr = BLOCK_Y * BLOCK_X
    layout: gl.constexpr = gl.BlockedLayout(
        [BLOCK//(32*4)], [32], [4], [0]
    )

    flat = gl.arange(0, BLOCK, layout=layout)   # shape (BLOCK,)

    row = flat // BLOCK_X                        # shape (BLOCK,) — row in tile
    col = flat  % BLOCK_X                        # shape (BLOCK,) — col in tile

    abs_y = pid_y * BLOCK_Y + row               # absolute image row
    abs_x = pid_x * BLOCK_X + col               # absolute image col

    halo_y = R // 2
    halo_x = S // 2

    # ── accumulator over flat threads ─────────────────────────────────────────
    acc = gl.zeros((BLOCK,), dtype=gl.int32)

    # ── filter tap loop ───────────────────────────────────────────────────────
    for ry in gl.static_range(R):
        for rx in gl.static_range(S):
            iy = abs_y - halo_y + ry
            ix = abs_x - halo_x + rx

            mask = (iy >= 0) & (iy < H) & (ix >= 0) & (ix < W)

            pix = gl.load(
                img_ptr + iy * W + ix,
                mask=mask,
                other=0,
            )

            f = gl.load(filt_ptr + ry * S + rx)

            acc = acc + pix * f

    # ── write output ──────────────────────────────────────────────────────────
    out_mask = (abs_y < H) & (abs_x < W)
    gl.store(
        out_ptr + abs_y * W + abs_x,
        acc,
        mask=out_mask,
    )
    
def conv2d_gluon(
    img:    np.ndarray,   # (H, W) int32
    filt:   np.ndarray,   # (R, S) int32
    device: str = "cuda",
) -> np.ndarray:
    H, W = img.shape
    R, S = filt.shape

    d_img  = torch.tensor(img,  dtype=torch.int32, device=device)
    d_filt = torch.tensor(filt, dtype=torch.int32, device=device)
    d_out  = torch.zeros((H, W), dtype=torch.int32, device=device)

    BLOCK_Y = 32
    BLOCK_X = 32

    grid = (
        triton.cdiv(H, BLOCK_Y),
        triton.cdiv(W, BLOCK_X),
    )

    conv2d_kernel[grid](
        d_img, d_filt, d_out,
        H, W, R, S,
        BLOCK_Y=BLOCK_Y,
        BLOCK_X=BLOCK_X,
    )

    torch.cuda.synchronize()
    return d_out.cpu().numpy()

def main():
    parser = argparse.ArgumentParser(description="Run convolution on an image.")
    parser.add_argument("--image_dim_X",  type=int, default=512)
    parser.add_argument("--image_dim_Y",  type=int, default=512)
    parser.add_argument("--filter_dim_X", type=int, default=5)
    parser.add_argument("--filter_dim_Y", type=int, default=5)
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