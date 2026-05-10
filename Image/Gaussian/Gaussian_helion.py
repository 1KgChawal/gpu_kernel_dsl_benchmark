import torch
import helion
import helion.language as hl
import numpy as np
import time
import argparse

@helion.kernel(config=helion.Config(block_sizes=[2, 2048], indexing=['block_ptr', 'pointer', 'block_ptr'], l2_groupings=[1], load_eviction_policies=['last', 'first'], loop_orders=[[0, 1]], num_stages=2, num_warps=32, pid_type='flat', range_flattens=[None, False, False], range_multi_buffers=[None, True, True], range_num_stages=[], range_unroll_factors=[0, 1, 1], range_warp_specializes=[]), static_shapes=True)
def conv2d_kernel(
    img:  torch.Tensor,
    filt: torch.Tensor,
    out:  torch.Tensor,
) -> torch.Tensor:
    H, W = img.size()
    R, S = filt.size()

    halo_y = R // 2
    halo_x = S // 2

    for tile_y, tile_x in hl.tile([H, W]):
        acc = hl.zeros([tile_y, tile_x], dtype=torch.int32)

        for ry in range(R):
            for rx in range(S):
                sy = tile_y + ry - halo_y
                sx = tile_x + rx - halo_x

                in_bounds = (
                    (sy[:, None] >= 0) & (sy[:, None] < H) &
                    (sx[None, :] >= 0) & (sx[None, :] < W)
                )

                sy_c = sy.clamp(0, H - 1)
                sx_c = sx.clamp(0, W - 1)

                pix = torch.where(in_bounds, img[sy_c[:, None], sx_c[None, :]], torch.zeros_like(img[sy_c[:, None], sx_c[None, :]]))

                acc = acc + pix * filt[ry, rx]

        out[tile_y, tile_x] = acc

    return out

def conv2d_helion(
    img:  np.ndarray,
    filt: np.ndarray,
    device: str = "cuda",
) -> np.ndarray:
    H, W = img.shape
    R, S = filt.shape

    d_img  = torch.tensor(img,  dtype=torch.int32, device=device)
    d_filt = torch.tensor(filt, dtype=torch.int32, device=device)
    d_out  = torch.zeros((H, W), dtype=torch.int32, device=device)

    out = conv2d_kernel(d_img, d_filt, d_out)

    torch.cuda.synchronize()
    return out.cpu().numpy()

def main():
    parser = argparse.ArgumentParser()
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
    
    # _ = conv2d_helion(img, filt)  # warmup
    
    np.random.seed(42)
    img  = np.random.randint(0, 256, size=(H, W), dtype=np.int32)
    filt = np.random.randint(0, 256, size=(R, S), dtype=np.int32)

    start_time = time.perf_counter()
    out = conv2d_helion(img, filt)
    end_time = time.perf_counter()
    
    if args.output:
        np.savetxt(args.output, out, fmt="%d")
        np.savetxt("input_image.txt", img, fmt="%d")
        np.savetxt("input_filter.txt", filt, fmt="%d")
        print(f"Output written to {args.output}")

    print(f"Execution time: {(end_time - start_time)*1000:.4f} milliseconds")


if __name__ == "__main__":
    main()