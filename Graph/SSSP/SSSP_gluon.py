import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
import triton.language as tl
import math
import argparse
import time

@gluon.jit
def or_eval(x, y):
    return x | y

@gluon.jit
def sssp_kernel(V, E, u_ptr, v_ptr, w_ptr, dist_ptr, changed_ptr, num_warps, BLOCK_SIZE: gl.constexpr):
    pid = gl.program_id(0)
    
    layout: gl.constexpr = gl.BlockedLayout([8], [32], [4], [0])
    
    offset = pid * BLOCK_SIZE + gl.arange(0, BLOCK_SIZE, layout=layout)
    mask = offset < E
    
    u = gl.load(u_ptr + offset, mask=mask)
    v = gl.load(v_ptr + offset, mask=mask)
    w = gl.load(w_ptr + offset, mask=mask)

    dist_u = gl.load(dist_ptr + u, mask=mask, other=float('inf'))

    new_dist = dist_u + w
    
    dist_v = gl.load(dist_ptr + v, mask=mask, other=float('inf'))
    update_mask = mask & (new_dist < dist_v)
    
    gl.atomic_min(dist_ptr + v, new_dist, mask=update_mask)

    any_changed = gl.reduce(update_mask, axis=0, combine_fn=or_eval)
    
    if any_changed:
        gl.store(changed_ptr, 1)

def sssp_gluon(u, v, w, V, source=0):
    E = len(u)
    dist = torch.full((V,), float('inf'), dtype=torch.float32)
    dist[source] = 0.0

    u_ptr = torch.tensor(u, dtype=torch.int32).cuda()
    v_ptr = torch.tensor(v, dtype=torch.int32).cuda()
    w_ptr = torch.tensor(w, dtype=torch.float32).cuda()
    dist_ptr = dist.cuda()
    
    changed = torch.zeros(1, dtype=torch.int32).cuda()

    BLOCK_SIZE = 1024
    grid_size = ((E + BLOCK_SIZE - 1) // BLOCK_SIZE, )
    
    num_warps = 4

    for _ in range(V - 1):
        changed.fill_(0)
        sssp_kernel[grid_size](V, E, u_ptr, v_ptr, w_ptr, dist_ptr, changed, num_warps, BLOCK_SIZE)
        torch.cuda.synchronize()
        if changed.item() == 0:
            break

    return dist_ptr.cpu().numpy()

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
    dist = sssp_gluon(u, v, w, V, source=args.source)  # warmup
    end = time.perf_counter()
    
    
    # _ = sssp_gluon(u, v, w, V, source=args.source)
    
    
    print(f"Execution time: {(end - start)*1000:.4f} milliseconds")

    if args.output:
        with open(args.output, "w") as f:
            for i, d in enumerate(dist):
                f.write(f"{i} {d}\n")
            print("="*50)
            f.write(f"Execution time: {(end - start)*1000:.4f} milliseconds\n")
            
if __name__ == "__main__":
    main()