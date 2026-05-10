import torch
import triton
import triton.language as tl
import numpy as np
import time
import argparse

@triton.jit
def clamp(x, min_val, max_val):
    return tl.minimum(tl.maximum(x, min_val), max_val)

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
    num_blocks_y = tl.cdiv(H, BLOCK_Y)

    pid_y = tl.program_id(0) % num_blocks_y
    pid_x = tl.program_id(0) // num_blocks_y

    offset_y = pid_y * BLOCK_Y
    offset_x = pid_x * BLOCK_X

    offs_y = (offset_y + tl.arange(0, BLOCK_Y)).to(tl.int32)
    offs_x = (offset_x + tl.arange(0, BLOCK_X)).to(tl.int32)

    halo_y = R // 2
    halo_x = S // 2

    acc = tl.full([BLOCK_Y, BLOCK_X], 0, tl.int32)

    for ry in tl.range(R, loop_unroll_factor=1, disallow_acc_multi_buffer=False, flatten=False):
        acc_copy = acc
        acc = acc_copy
        for rx in tl.range(S, loop_unroll_factor=1, disallow_acc_multi_buffer=False, flatten=False):
            acc_copy_0_copy = acc
            acc_copy_0_copy_0 = acc_copy_0_copy
            iy = offs_y[:, None] + tl.full([], ry, tl.int32) - tl.full([], halo_y, tl.int32)
            ix = offs_x[None, :] + tl.full([], rx, tl.int32) - tl.full([], halo_x, tl.int32)

            in_bounds = (
                (iy >= 0) & (iy < H) &
                (ix >= 0) & (ix < W)
            )

            c_iy = tl.maximum(iy, tl.full([], 0, tl.int32))
            c_iy = tl.minimum(c_iy, tl.full([], H - 1, tl.int32))
            c_ix = tl.maximum(ix, tl.full([], 0, tl.int32))
            c_ix = tl.minimum(c_ix, tl.full([], W - 1, tl.int32))

            pix = tl.load(
                img_ptr + c_iy * W + c_ix,
                None,
                eviction_policy='evict_last',
            )
            pix = tl.where(in_bounds, pix, tl.full([BLOCK_Y, BLOCK_X], 0, tl.int32))

            f = tl.load(
                filt_ptr + ry * S + rx,
                None,
                eviction_policy='evict_first',
            )

            acc = acc_copy_0_copy_0 + pix * f

    tl.store(
        tl.make_block_ptr(
            out_ptr,
            shape=[H, W],
            strides=[W, 1],
            offsets=[offset_y, offset_x],
            block_shape=[BLOCK_Y, BLOCK_X],
            order=[1, 0],
        ),
        acc,
        boundary_check=[0, 1],
    )

def conv2d_triton(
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

    grid = (triton.cdiv(H, BLOCK_SIZE_0) * triton.cdiv(W, BLOCK_SIZE_1), )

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
