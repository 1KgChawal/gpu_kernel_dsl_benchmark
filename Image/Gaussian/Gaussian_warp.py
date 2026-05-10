import warp as wp
import numpy as np
import time
import argparse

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
    abs_y, abs_x = wp.tid()
    
    if abs_y >= H or abs_x >= W:
        return

    halo_y = R // 2
    halo_x = S // 2
    
    acc = int(0)
    
    for ry in range(R):
        for rx in range(S):
            iy = abs_y - halo_y + ry
            ix = abs_x - halo_x + rx
            
            if iy >= 0 and iy < H and ix >= 0 and ix < W:
                pix = img[iy, ix]
            else:
                pix = int(0)
            
            acc = acc + pix * filt[ry, rx]
        
    out[abs_y, abs_x] = acc
    
def conv2d_warp(
    img:    np.ndarray,   # (H, W)
    filt:   np.ndarray,   # (R, S)
    device:  str = "cuda"
):
    H, W = img.shape
    R, S = filt.shape
    
    d_img = wp.array(img, dtype=wp.int32, device=device)
    d_filt = wp.array(filt, dtype=wp.int32, device=device)
    d_out = wp.zeros(shape=(H, W), dtype=wp.int32, device=device)
    
    d_img2  = d_img.reshape((H, W))
    d_filt2 = d_filt.reshape((R, S))
    d_out2  = d_out.reshape((H, W))

    wp.launch(
        kernel    = conv2d_kernel,
        dim       = (H, W),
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
    
    start_time = time.perf_counter()
    out = conv2d_warp(img, filt)
    end_time = time.perf_counter()
    
    if args.output:
        np.savetxt(args.output, out, fmt="%d")
        np.savetxt("input_image.txt", img, fmt="%d")
        np.savetxt("input_filter.txt", filt, fmt="%d")
        print(f"Output written to {args.output}")
    
    print(f"Execution time: {(end_time - start_time)*1000:.4f} milliseconds")
    
if __name__ == "__main__":
    main()