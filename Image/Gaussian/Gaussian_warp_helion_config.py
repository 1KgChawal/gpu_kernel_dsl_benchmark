import warp as wp
import numpy as np
import time
import argparse

ALLIGNMENT = 16

TILE_Y = 2
TILE_X = 2048

TILE_THREADS = 1024

wp.init()

@wp.kernel
def conv2d_kernel(
    img:    wp.array2d(dtype=wp.int32),   # (H, W)
    filt:   wp.array2d(dtype=wp.int32),   # (R, S)
    out:    wp.array2d(dtype=wp.int32),   # (H, W)
    H:      int,
    W:      int,
    R:      int,
    S:      int,
):
    gtid = wp.tid()
    tid = gtid % TILE_THREADS
    num_block_0 = (H + TILE_Y - 1) // TILE_Y
    pid = gtid // TILE_THREADS
    pid_0 = pid % num_block_0
    pid_1 = pid // num_block_0
    
    HALO_Y = R // 2
    HALO_X = S // 2
    
    offset_y = pid_0 * TILE_Y
    offset_x = pid_1 * TILE_X
    
    lane = tid & 31
    warp_id = tid >> 5
    
    outputs_per_tile = TILE_Y * TILE_X
    outputs_per_warp = outputs_per_tile // 32
    outputs_per_lane = outputs_per_warp // 32
    
    base_flat = warp_id * outputs_per_warp + lane * outputs_per_lane
    
    flat_idx_0 = base_flat
    
    outBound_0 = flat_idx_0 >= outputs_per_tile
    
    ty_0 = flat_idx_0 // TILE_X
    ty_1 = ty_0
    ty_2 = ty_0
    ty_3 = ty_0
    
    tx_0 = flat_idx_0 % TILE_X
    tx_1 = tx_0 + 1
    tx_2 = tx_0 + 2
    tx_3 = tx_0 + 3
    
    y_0 = offset_y + ty_0
    y_1 = offset_y + ty_1
    y_2 = offset_y + ty_2
    y_3 = offset_y + ty_3

    x_0 = offset_x + tx_0
    x_1 = offset_x + tx_1
    x_2 = offset_x + tx_2
    x_3 = offset_x + tx_3
    
    invalid_0 = (y_0 < 0 or y_0 >= H or x_0 < 0 or x_0 >= W) or outBound_0
    invalid_1 = invalid_0
    invalid_2 = invalid_0
    invalid_3 = invalid_0
    
    acc_0 = wp.int32(0)
    acc_1 = wp.int32(0)
    acc_2 = wp.int32(0)
    acc_3 = wp.int32(0)
    
    for ry in range(R):
        sy_0 = y_0 + ry - HALO_Y
        sy_1 = y_1 + ry - HALO_Y
        sy_2 = y_2 + ry - HALO_Y
        sy_3 = y_3 + ry - HALO_Y
        
        for rx in range(S):
            sx_0 = x_0 + rx - HALO_X
            sx_1 = x_1 + rx - HALO_X
            sx_2 = x_2 + rx - HALO_X
            sx_3 = x_3 + rx - HALO_X
            
            valid_0 = (sy_0 >= 0 and sy_0 < H and sx_0 >= 0 and sx_0 < W) and not invalid_0
            valid_1 = (sy_1 >= 0 and sy_1 < H and sx_1 >= 0 and sx_1 < W) and not invalid_1
            valid_2 = (sy_2 >= 0 and sy_2 < H and sx_2 >= 0 and sx_2 < W) and not invalid_2
            valid_3 = (sy_3 >= 0 and sy_3 < H and sx_3 >= 0 and sx_3 < W) and not invalid_3
            
            idxc_0_y, idxc_0_x = wp.clamp(sy_0, 0, H-1), wp.clamp(sx_0, 0, W-1)
            idxc_1_y, idxc_1_x = wp.clamp(sy_1, 0, H-1), wp.clamp(sx_1, 0, W-1)
            idxc_2_y, idxc_2_x = wp.clamp(sy_2, 0, H-1), wp.clamp(sx_2, 0, W-1)
            idxc_3_y, idxc_3_x = wp.clamp(sy_3, 0, H-1), wp.clamp(sx_3, 0, W-1)
            
            pix_0 = wp.where(valid_0, img[idxc_0_y, idxc_0_x], wp.int32(0))
            pix_1 = wp.where(valid_1, img[idxc_1_y, idxc_1_x], wp.int32(0))
            pix_2 = wp.where(valid_2, img[idxc_2_y, idxc_2_x], wp.int32(0))
            pix_3 = wp.where(valid_3, img[idxc_3_y, idxc_3_x], wp.int32(0))
            
            f = filt[ry, rx]
            
            acc_0 += pix_0 * f
            acc_1 += pix_1 * f
            acc_2 += pix_2 * f
            acc_3 += pix_3 * f
            
    if not invalid_0:
        v = wp.vec4i(acc_0, acc_1, acc_2, acc_3)
        out[y_0, x_0] = v.x
        out[y_1, x_1] = v.y
        out[y_2, x_2] = v.z
        out[y_3, x_3] = v.w
        
    
def conv2d_warp(
    img:    np.ndarray,   # (H, W)
    filt:   np.ndarray,   # (R, S)
    device:  str = "cuda:0",
):
    H, W = img.shape
    R, S = filt.shape
    
    d_img = wp.array(img, dtype=wp.int32, device=device)
    d_filt = wp.array(filt, dtype=wp.int32, device=device)
    d_out = wp.zeros(shape=(H, W), dtype=wp.int32, device=device)
    
    d_img2  = d_img.reshape((H, W))
    d_filt2 = d_filt.reshape((R, S))
    d_out2  = d_out.reshape((H, W))
    
    
    grid = (((H+TILE_Y-1)//TILE_Y) * ((W+TILE_X-1)//TILE_X))

    wp.launch(
        kernel    = conv2d_kernel,
        dim       = grid*TILE_THREADS,
        block_dim = TILE_THREADS,
        inputs    = [d_img2, d_filt2, d_out2, H, W, R, S],
        device    = device,
    )

    wp.synchronize()
    return d_out2.numpy()

def main():
    parser = argparse.ArgumentParser(description="Run convolution on an image.")
    parser.add_argument("--image_dim_X", type=int, default=512, help="Width of the image.")
    parser.add_argument("--image_dim_Y", type=int, default=512, help="Height of the image.")
    parser.add_argument("--filter_dim_X", type=int, default=5, help="Width of the filter.")
    parser.add_argument("--filter_dim_Y", type=int, default=5, help="Height of the filter.")
    parser.add_argument("--output", type=str, default=None, help="Path to output file")
    
    args = parser.parse_args()
    
    H = args.image_dim_Y
    W = args.image_dim_X
    R = args.filter_dim_Y
    S = args.filter_dim_X
    
    # img = np.random.randint(0, 256, size=(H, W), dtype=np.int32)
    # filt = np.random.randint(0, 256, size=(R, S), dtype=np.int32)
    
    # _ = conv2d_warp(img, filt) # warmup
    
    np.random.seed(42)
    img = np.random.randint(0, 256, size=(H, W), dtype=np.int32)
    filt = np.random.randint(0, 256, size=(R, S), dtype=np.int32)
    
    W_adjusted = ((W + ALLIGNMENT - 1) // ALLIGNMENT) * ALLIGNMENT
    img_padded = np.zeros((H, W_adjusted), dtype=np.int32)
    img_padded[:, :W] = img
    
    start_time = time.perf_counter()
    out_padded = conv2d_warp(img_padded, filt)
    end_time = time.perf_counter()
    out = out_padded[:, :W]
    
    if args.output:
        np.savetxt(args.output, out, fmt="%d")
        np.savetxt("input_image.txt", img, fmt="%d")
        np.savetxt("input_filter.txt", filt, fmt="%d")
        print(f"Output written to {args.output}")
    
    print(f"Execution time: {(end_time - start_time)*1000:.4f} milliseconds")
    
if __name__ == "__main__":
    main()