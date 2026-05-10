import argparse
from io import StringIO
import os
import subprocess
import matplotlib.pyplot as plt
import pandas as pd

def run_binary(binary_path, graph_file):
    if binary_path.endswith(".py"):
        command = ["python", binary_path, "--input", graph_file, "--output", "output.txt"]
    else:
        command = [binary_path, "--input", graph_file, "--output", "output.txt"]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=True
        )
        execution_time = None
        
        for line in result.stdout.splitlines():
            if line.startswith("Execution time:"):
                execution_time = float(line.split(":")[1].split()[0])
                print(f"{os.path.basename(graph_file)}: {execution_time:.2f} milliseconds")
                
        if execution_time is None:
            print(f"Execution time not found in output for {graph_file}")
            exit(1)

        return execution_time
    except subprocess.CalledProcessError as e:
        print(f"Error running {binary_path} on {graph_file}:\n{e.stderr}")
        exit(1)

def nsys_profile(binary_path, graph_file):
    if binary_path.endswith(".py"):
        command = [
            "nsys", "profile",
            "--force-overwrite", "true",
            "--output", "report",
            "python", binary_path,
            "--input", graph_file,
            "--output", "output.txt"
        ]
    else:
        command = [
            "nsys", "profile",
            "--force-overwrite", "true",
            "--output", "report",
            binary_path,
            "--input", graph_file,
            "--output", "output.txt"
        ]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=True
        )
    except subprocess.CalledProcessError as e:
        print(f"Error profiling {binary_path} on {graph_file}:\n{e.stderr}")
        exit(1)

def get_compute_stats(report_file="report.nsys-rep"):
    command = [
        "nsys", "stats",
        "--force-export=true",
        "--report", "cuda_gpu_kern_sum",
        "--format", "csv",
        report_file,
    ]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=True
        )
        print("Compute stats:")
        print(result.stdout)
    except subprocess.CalledProcessError as e:
        print(f"Error getting compute stats:\n{e.stderr}")
        exit(1)
    
    output = result.stdout

    start = output.find("Time (%)")
    clean_csv = output[start:]

    df = pd.read_csv(StringIO(clean_csv))
    avg_time = df["Avg (ns)"].mean()
    print(f"Average kernel execution time: {avg_time:.2f} ns")
    return avg_time/1e3

def get_memory_stats(report_file="report.nsys-rep"):
    command = [
        "nsys", "stats",
        "--force-export=true",
        "--report", "cuda_gpu_mem_time_sum",
        "--format", "csv",
        report_file,
    ]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=True
        )
        print("Memory stats:")
        print(result.stdout)
    except subprocess.CalledProcessError as e:
        print(f"Error getting memory stats:\n{e.stderr}")
        exit(1)
    output = result.stdout

    start = output.find("Time (%)")
    clean_csv = output[start:]

    df = pd.read_csv(StringIO(clean_csv))
    avg_time = df["Avg (ns)"].mean()
    print(f"Average memory operation time: {avg_time:.2f} ns")
    return avg_time/1e3

def get_vertex_and_edge_count(graph_file):
    with open(graph_file, 'r') as f:
        for line in f:
            if line.startswith("p"):
                parts = line.split()
                vertex_count = int(parts[2])
                edge_count = int(parts[3])
                return vertex_count, edge_count
    print(f"Graph metadata not found in {graph_file}")
    exit(1)

def plot_results(each_binary_results, output_file="benchmark_results.png"):
    
    if len(each_binary_results[list(each_binary_results.keys())[0]][0]) > 2:
        plt.figure(figsize=(14, 9))
        for binary, stats in each_binary_results.items():
            input_sizes = [size for size, _, _ in stats]
            compute_times = [compute_time for _, compute_time, _ in stats]
            plt.plot(input_sizes, compute_times, marker='s', label=f"{os.path.basename(binary)}")
        plt.xlabel("Number of Edges")
        plt.ylabel("Average Compute Time (mu s)")
        plt.title("Average Compute Time vs Graph Size")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(f"compute_{os.path.basename(binary)}.png")
        plt.show()
        
        plt.figure(figsize=(14, 9))
        for binary, stats in each_binary_results.items():
            input_sizes = [size for size, _, _ in stats]
            memory_times = [memory_time for _, _, memory_time in stats]
            plt.plot(input_sizes, memory_times, marker='^', label=f"{os.path.basename(binary)}", linestyle='--')
        plt.xlabel("Number of Edges")
        plt.ylabel("Average Memory Time (mu s)")
        plt.title("Average Memory Time vs Graph Size")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(f"memory_{os.path.basename(binary)}.png")
        plt.show()
    else:
        plt.figure(figsize=(14, 9))
        for binary, stats in each_binary_results.items():
            input_sizes = [size for size, _ in stats]
            exec_times = [exec_time for _, exec_time in stats]
            plt.plot(input_sizes, exec_times, marker='o', label=os.path.basename(binary))

        plt.xlabel("Number of Edges")
        plt.ylabel("Execution Time (ms)")
        plt.title("SSSP Execution Time vs Graph Size")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(output_file)
        plt.show()

    
def write_stats(each_binary_results, output_file="benchmark_results.txt"):
    with open(output_file, 'w') as f:
        i = 0
        for binary, stats in each_binary_results.items():
            f.write(f"{os.path.basename(binary)}:\n")
            if len(stats[0]) > 2:
                f.write(f"Input Size: {stats[i][0]}, Compute Time: {stats[i][1]:.2f} mu s, Memory Time: {stats[i][2]:.2f} mu s\n")
            else:
                for edge_count, exec_time in stats:
                    f.write(f"Edges: {edge_count}, Execution Time: {exec_time:.2f} ms\n")
            f.write("\n")
        i+=1
    print(f"Stats written to {output_file}")

def main():
    parser = argparse.ArgumentParser(description="SSSP Benchmark Runner")
    
    parser.add_argument(
        "--bin_list",
        type=str,
        nargs="+",
        required=True,
        help="Path to the SSSP python script  e.g. sssp_triton.py"
    )
    
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Whether to profile the binary with NSYS"
    )
    
    args = parser.parse_args()
    
    input_dir = "../inputs"
    graph_files = []
    
    for filename in os.listdir(input_dir):
        if filename.endswith(".gr"):
            graph_files.append(os.path.join(input_dir, filename))
            
    graph_files.sort()
    
    graph_metadata = {}
    for graph_file in graph_files:
        vertex_count, edge_count = get_vertex_and_edge_count(graph_file)
        graph_metadata[graph_file] = (vertex_count, edge_count)
            
    each_binary_results = {}
            
    if args.profile:
        for binary in args.bin_list:
            result = []
            for graph_file in graph_files:
                nsys_profile(binary, graph_file)
                compute_time = get_compute_stats()
                memory_time = get_memory_stats()
                vertex_count, edge_count = graph_metadata[graph_file]
                
                result.append((edge_count, compute_time, memory_time))
            result.sort(key=lambda x: x[0])
            each_binary_results[binary] = result
        
        write_stats(each_binary_results) 
        plot_results(each_binary_results)
    else:
        for binary in args.bin_list:
            result = []
            for graph_file in graph_files:
                exec_time = run_binary(binary, graph_file)
                vertex_count, edge_count = graph_metadata[graph_file]
                
                result.append((edge_count, exec_time))
            result.sort(key=lambda x: x[0])
            each_binary_results[binary] = result
        
        write_stats(each_binary_results) 
        plot_results(each_binary_results)
    
if __name__ == "__main__":
    main()