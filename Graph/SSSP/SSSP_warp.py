import warp as wp
import numpy as np
import argparse
import time

wp.init()

@wp.kernel
def sssp_kernel(V: int, E: int, u_ptr: wp.array(dtype=wp.int32), v_ptr: wp.array(dtype=wp.int32), w_ptr: wp.array(dtype=wp.float32), dist_ptr: wp.array(dtype=wp.float32), changed_ptr: wp.array(dtype=wp.int32), BLOCK_SIZE: int):
    tid = wp.tid()
    
    if tid >= E:
        return
    
    u = u_ptr[tid]
    v = v_ptr[tid]
    w = w_ptr[tid]
    
    dist_u = dist_ptr[u]
    dist_v = dist_ptr[v]
    
    new_dist = dist_u + w
    
    if new_dist < dist_v:
        wp.atomic_min(dist_ptr, v, new_dist)
        changed_ptr[0] = 1
        
def sssp_cutile(u, v, w, V, source=0):
    E = len(u)
    dist = np.full((V,), np.inf, dtype=np.float32)
    dist[source] = 0.0

    u_ptr = wp.array(u, dtype=wp.int32, device="cuda")
    v_ptr = wp.array(v, dtype=wp.int32, device="cuda")
    w_ptr = wp.array(w, dtype=wp.float32, device="cuda")
    dist_ptr = wp.array(dist, dtype=wp.float32, device="cuda")
    
    changed = wp.zeros(1, dtype=wp.int32, device="cuda")

    BLOCK_SIZE = 1024
    grid_size = ((E + BLOCK_SIZE - 1) // BLOCK_SIZE, )

    for _ in range(V - 1):
        changed.fill_(0)
        wp.launch(
            kernel = sssp_kernel,
            dim = E,
            inputs = [V, E, u_ptr, v_ptr, w_ptr, dist_ptr, changed, BLOCK_SIZE],
            device="cuda"
        )
        wp.synchronize()
        if changed.numpy()[0] == 0:
            break

    return dist_ptr.numpy()

def read_graph_from_file(filename):
    u_list = []
    v_list = []
    w_list = []
    max_node = -1

    with open(filename) as file:
        for line in file:
            if not line.startswith('a'):
                continue
            parts = line.split()
            u_list.append(int(parts[1])-1)
            v_list.append(int(parts[2])-1)
            w_list.append(float(parts[3]))
            max_node = max(max_node, int(parts[1]), int(parts[2]))

    V = max_node
    return u_list, v_list, w_list, V

def main():
    parser = argparse.ArgumentParser(description="SSSP Graph Runner")
    
    parser.add_argument("--input", type=str, help="Path to graph file")
    
    parser.add_argument("--source", type=int, default=0, help="Source vertex")
    
    parser.add_argument("--output", type=str, help="Path to output file")
    
    args = parser.parse_args()
    
    print("Input file:", args.input)
    print("Source:", args.source)
    print("Output file:", args.output)
    
    u, v, w, V = read_graph_from_file(args.input)
    
    start = time.perf_counter()
    dist = sssp_cutile(u, v, w, V, source=args.source)  # warmup
    end = time.perf_counter()
    
    
    # _ = sssp_cutile(u, v, w, V, source=args.source)
    
    
    print(f"Execution time: {(end - start)*1000:.4f} milliseconds")

    if args.output:
        with open(args.output, "w") as f:
            for i, d in enumerate(dist):
                f.write(f"{i} {d}\n")
            print("="*50)
            f.write(f"Execution time: {(end - start)*1000:.4f} milliseconds\n")
            
if __name__ == "__main__":
    main()