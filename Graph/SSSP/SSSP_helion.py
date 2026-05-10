import helion
import helion.language as hl
import torch
import time
import argparse

def or_eval(x, y):
    return x | y

@helion.kernel(config=helion.Config(block_sizes=[1024], indexing=['block_ptr', 'block_ptr', 'pointer', 'pointer', 'pointer', 'block_ptr'], load_eviction_policies=['first', 'first', '', '', 'last'], num_stages=4, num_warps=1, pid_type='flat', range_flattens=[None], range_multi_buffers=[None], range_num_stages=[], range_unroll_factors=[0], range_warp_specializes=[]), static_shapes=True)
def SSSP_kernel(V, E, u, v, w, dist, changed):
    
    for edge_tile in hl.tile(E):
        u_tile = u[edge_tile]
        v_tile = v[edge_tile]
        w_tile = w[edge_tile]
        
        dist_u = dist[u_tile]
        
        new_dist = dist_u + w_tile
        
        dist_v = dist[v_tile]
        
        update_mask = new_dist < dist_v
        
        hl.atomic_min(dist, [v_tile], new_dist)
        
        any_changed = hl.reduce(or_eval, update_mask)
        
        if any_changed:
            changed[0] = 1
            
def sssp_helion(u, v, w, V, source=0):
    E = len(u)
    dist = torch.full((V,), float('inf'), dtype=torch.float32)
    dist[source] = 0.0

    u_tensor = torch.tensor(u, dtype=torch.int32).cuda()
    v_tensor = torch.tensor(v, dtype=torch.int32).cuda()
    w_tensor = torch.tensor(w, dtype=torch.float32).cuda()
    dist_tensor = dist.cuda()
    
    changed = torch.zeros(1, dtype=torch.int32).cuda()

    for _ in range(V - 1):
        changed.fill_(0)
        SSSP_kernel(V, E, u_tensor, v_tensor, w_tensor, dist_tensor, changed)
        torch.cuda.synchronize()
        if changed.item() == 0:
            break

    return dist_tensor.cpu().numpy()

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
    dist = sssp_helion(u, v, w, V, source=args.source)  # warmup
    end = time.perf_counter()
    
    
    # _ = sssp_helion(u, v, w, V, source=args.source)
    
    
    print(f"Execution time: {(end - start)*1000:.4f} milliseconds")

    if args.output:
        with open(args.output, "w") as f:
            for i, d in enumerate(dist):
                f.write(f"{i} {d}\n")
            print("="*50)
            f.write(f"Execution time: {(end - start)*1000:.4f} milliseconds\n")
            
if __name__ == "__main__":
    main()