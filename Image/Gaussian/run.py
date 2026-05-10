import argparse
import datetime
from io import StringIO
import os
import subprocess
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import csv
import re

def write_to_csv(info_list, csv_path):
    if not info_list:
        print("No data to write.")
        return

    # Get headers from keys of the first dictionary
    fieldnames = info_list[0].keys()

    with open(csv_path, mode='w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)

        writer.writeheader()
        writer.writerows(info_list)

    print(f"Data written to {csv_path}")

def run_binary(binary_path, img_x, img_y, filt_x, filt_y):
    if binary_path.endswith(".py"):
        command = [
            "python", binary_path,
            "--image_dim_X", str(img_x),
            "--image_dim_Y", str(img_y),
            "--filter_dim_X", str(filt_x),
            "--filter_dim_Y", str(filt_y),
            "--output", f"output.txt"
        ]
    else:
        binary_path = binary_path.split(".")[0]
        binary_path = os.path.abspath(binary_path)
        command = [
            binary_path,
            "--image_dim_X", str(img_x),
            "--image_dim_Y", str(img_y),
            "--filter_dim_X", str(filt_x),
            "--filter_dim_Y", str(filt_y),
            "--output", f"output.txt"
        ]
    try:
        command_str = " ".join(command)
        print(command_str)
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
                print(f"{os.path.basename(binary_path)}: {execution_time:.2f} milliseconds")
                
        if execution_time is None:
            print(f"Execution time not found in output for {binary_path}")
            exit(1)

        return execution_time
    except subprocess.CalledProcessError as e:
        print(f"Error running {binary_path}:\n{e.stderr}")
        exit(1)
        
def nsys_profile(binary_path, img_x, img_y, filt_x, filt_y):
    os.mkdir(f"nsys_reports_{os.path.basename(binary_path).split('.')[0]}") if not os.path.exists(f"nsys_reports_{os.path.basename(binary_path).split('.')[0]}") else None
    report_file = os.path.join(f"nsys_reports_{os.path.basename(binary_path).split('.')[0]}", f"{img_x}x{img_y}_{filt_x}x{filt_y}.nsys-rep")
    if binary_path.endswith(".py"):
        command = [
            "nsys", "profile",
            "--force-overwrite", "true",
            "--output", report_file,
            "python", binary_path,
            "--image_dim_X", str(img_x),
            "--image_dim_Y", str(img_y),
            "--filter_dim_X", str(filt_x),
            "--filter_dim_Y", str(filt_y),
        ]
    else:
        binary_path = binary_path.split(".")[0]
        binary_path = os.path.abspath(binary_path)
        command = [
            "nsys", "profile",
            "--force-overwrite", "true",
            "--output", report_file,
            binary_path,
            "--image_dim_X", str(img_x),
            "--image_dim_Y", str(img_y),
            "--filter_dim_X", str(filt_x),
            "--filter_dim_Y", str(filt_y),
        ]
    try:
        command_str = " ".join(command)
        print(command_str)
        subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=True
        )
        print(f"Profiled {binary_path} with {img_x}x{img_y} image and {filt_x}x{filt_y} filter with NSYS")
    except subprocess.CalledProcessError as e:
        print(f"Error profiling {binary_path}:\n{e.stderr}")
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
    tot_time = df["Total Time (ns)"].sum()
    print(f"Total kernel execution time: {tot_time:.2f} ns\n\n\n\n")
    return tot_time/1e3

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
    tot_time = df["Total Time (ns)"].sum()
    print(f"Total memory operation time: {tot_time:.2f} ns\n\n\n\n")
    return tot_time/1e3

def plot_results(each_binary_results, output_file="benchmark_results.png", y_label="Execution Time (ms)"):
    if len(each_binary_results[list(each_binary_results.keys())[0]][0]) > 2:
        plt.figure(figsize=(14, 9))
        for binary, stats in each_binary_results.items():
            input_sizes = [size for size, _, _, _ in stats]
            compute_times = [compute_time for _, compute_time, _, _ in stats]
            plt.plot(input_sizes, compute_times, marker='s', label=f"{os.path.basename(binary)}")
        plt.xlabel("Input Size (Image Pixels)")
        plt.ylabel("Total Compute Time (mu s)")
        plt.title("Gaussian Convolution Compute Time vs Input Size")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig("compute_time_" + output_file)
        plt.show()
            
        plt.figure(figsize=(14, 9))
        for binary, stats in each_binary_results.items():
            input_sizes = [size for size, _, _, _ in stats]
            memory_times = [memory_time for _, _, memory_time, _ in stats]
            plt.plot(input_sizes, memory_times, marker='^', label=f"{os.path.basename(binary)}", linestyle='--')
        plt.xlabel("Input Size (Image Pixels)")
        plt.ylabel("Total Memory Time (mu s)")
        plt.title("Gaussian Convolution Memory Time vs Input Size")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig("memory_time_" + output_file)
        plt.show()
        
        plt.figure(figsize=(14, 9))
        for binary, stats in each_binary_results.items():
            input_sizes = [size for size, _, _, _ in stats]
            total_times = [total_time for _, _, _, total_time in stats]
            plt.plot(input_sizes, total_times, marker='^', label=f"{os.path.basename(binary)}", linestyle='--')
        plt.xlabel("Input Size (Image Pixels)")
        plt.ylabel("Total Time (mu s)")
        plt.title("Gaussian Convolution Total Time vs Input Size")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig("total_time_" + output_file)
        plt.show()
            
    else:
        for binary, stats in each_binary_results.items():
            input_sizes = [size for size, _ in stats]
            execution_times = [time for _, time in stats]
            plt.figure(figsize=(14, 9))
            plt.plot(input_sizes, execution_times, marker='o', label=os.path.basename(binary))
            plt.xlabel("Input Size (Image Pixels)")
            plt.ylabel(y_label)
            plt.title("Gaussian Convolution Execution Time vs Input Size")
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(output_file)
            plt.show()

def write_stats(each_binary_results):
    with open("benchmark_stats.txt", "w") as f:
        for binary, stats in each_binary_results.items():
            f.write(f"Binary: {os.path.basename(binary)}\n")
            if len(stats[0]) > 2:
                for i in range(len(stats)):
                    f.write(f"Input Size: {stats[i][0]}, Compute Time: {stats[i][1]:.2f} mu s, Memory Time: {stats[i][2]:.2f} mu s\n")
            else:
                for size, time in stats:
                    f.write(f"Input Size: {size}, Execution Time: {time:.2f} ms\n")
            f.write("\n")
            
def filter2d_cpu(img, filt):
    H, W = img.shape
    R, S = filt.shape

    halo_y = R // 2
    halo_x = S // 2

    out = np.zeros((H, W), dtype=np.int32)

    for y in range(H):
        for x in range(W):

            acc = 0

            for ry in range(R):
                for rx in range(S):

                    iy = y - halo_y + ry
                    ix = x - halo_x + rx

                    if 0 <= iy < H and 0 <= ix < W:
                        pix = img[iy, ix]
                    else:
                        pix = 0

                    acc += pix * filt[ry, rx]

            out[y, x] = acc

    return out
            
def check_output():
    image = np.loadtxt("input_image.txt", dtype=np.int32)
    filt = np.loadtxt("input_filter.txt", dtype=np.int32)
    output = np.loadtxt("output.txt", dtype=np.int32)
    
    expected_output = filter2d_cpu(image, filt)
    
    if np.array_equal(output, expected_output):
        print("Output matches expected output.")
    else:
        print("Output does not match expected output.")
        print(f"Expected shape: {expected_output.shape}, Actual shape: {output.shape}")
        print("Expected output:")
        print(expected_output)
        exit(1)
        
def surya_bin_creator(img_size, filt_size, run_script):
    def edit_param(source, param, value):
        """Replace a parameter assignment line in the source string."""
        pattern = rf"^({param}\s*=\s*).*$"
        replacement = rf"\g<1>{value}"
        return re.sub(pattern, replacement, source, flags=re.MULTILINE)

    sigma = ((filt_size - 1) / 2) / 4.0
 
    print(f"\n{'='*55}")
    print(f"  INP_SIZE={img_size}  FILTER={filt_size}x{filt_size}  SIGMA={sigma:.4f}")
    print(f"{'='*55}")
    
    with open(run_script, "r") as f:
        source = f.read()
        
    source = edit_param(source, "INP_SIZE", img_size)
    source = edit_param(source, "SIGMA", sigma)
    source = edit_param(source, "DTYPE", "\"int\"")
    source = edit_param(source, "ITERATIONS", 1)
    
    with open(run_script, "w") as f:
        f.write(source)
        
    make_dir = os.path.abspath(os.path.dirname(run_script))
    pwd = os.getcwd()
    target = "gaussian_sep_filter_v9"
    bin = "sep_convolution"
    os.system(f"cd {make_dir} && make {target} && cp {bin} {pwd}/suriya")
    
    return bin
    

def main():
    parser = argparse.ArgumentParser(description="Gaussian Benchmark Runner")
    
    parser.add_argument(
        "--bin_list",
        type=str,
        nargs="+",
        required=True,
        help="Path to the Gaussian python script  e.g. Gaussian_triton.py"
    )
    
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Whether to profile the binary with NSYS"
    )
    
    parser.add_argument(
        "--gen-dump",
        action="store_true",
        help="Whether to generate Triton code dumps for all combinations of image and filter sizes"
    )
    
    parser.add_argument(
        "--num_iter",
        type=int,
        default=1,
        help="Number of iterations to run each binary for averaging execution time"
    )
    
    parser.add_argument(
        "--img_dims",
        type=int,
        nargs="+",
        default=[256, 384, 512, 768, 1024, 1280, 1536, 1706, 1878, 2048],
        help="Image dimensions (applied to both X and Y). E.g: --img_dims 256 512 1024"
    )

    parser.add_argument(
        "--filt_dims",
        type=int,
        nargs="+",
        default=[3, 5, 7, 9, 11, 17],
        help="Filter dimensions (applied to both X and Y). E.g: --filt_dims 3 5 7"
    )
    
    args = parser.parse_args()
    
    img_x_list = args.img_dims
    img_y_list = args.img_dims
    filt_x_list = args.filt_dims
    filt_y_list = args.filt_dims
    
    each_binary_results = {}
    
    os.system("make")
    if args.gen_dump:
        os.mkdir("helion_dumps") if not os.path.exists("helion_dumps") else None
        for img_x, img_y in zip(img_x_list, img_y_list):
            for filt_x, filt_y in zip(filt_x_list, filt_y_list):
                os.system(f"python helion_dump_gen.py --image_dim_X {img_x} --image_dim_Y {img_y} --filter_dim_X {filt_x} --filter_dim_Y {filt_y}")
                os.system(f"mv helion_dump_{img_y}_{img_x}_{filt_y}_{filt_x}.py helion_dumps")
                print(f"Generated Triton code for Image Size: {img_x}x{img_y} and Filter Size: {filt_x}x{filt_y}")
    
    info_list = []
    
    if args.profile:
        for binary in args.bin_list:
            result = []
            if binary == "suriya":
                script_path = "../../../../Surya_Prasad/run.py"
            for img_x, img_y in zip(img_x_list, img_y_list):
                tot_compute_time = 0.0
                tot_memory_time = 0.0
                for filt_x, filt_y in zip(filt_x_list, filt_y_list):
                    compute_time = 0.0
                    memory_time = 0.0
                    if binary == "suriya":
                        surya_bin_creator(img_x, filt_x, script_path)
                    for i in range(args.num_iter):
                        nsys_profile(binary, img_x, img_y, filt_x, filt_y)
                        compute_time = get_compute_stats(report_file=f"nsys_reports_{os.path.basename(binary).split('.')[0] if binary != 'suriya' else 'suriya'}/{img_x}x{img_y}_{filt_x}x{filt_y}.nsys-rep")
                        memory_time = get_memory_stats(report_file=f"nsys_reports_{os.path.basename(binary).split('.')[0] if binary != 'suriya' else 'suriya'}/{img_x}x{img_y}_{filt_x}x{filt_y}.nsys-rep")
                        tot_compute_time = tot_compute_time + compute_time
                        tot_memory_time = tot_memory_time + memory_time
                        
                        info = {
                            "Binary": os.path.basename(binary),
                            "iteration": i+1,
                            "Image Size": f"{img_x}x{img_y}",
                            "Filter Size": f"{filt_x}x{filt_y}",
                            "Compute Time (mu s)": compute_time,
                            "Memory Time (mu s)": memory_time,
                        }
                        
                        info_list.append(info)
                        
                avg_compute_time = tot_compute_time / len(filt_x_list)
                avg_memory_time = tot_memory_time / len(filt_x_list)
                avg_time = avg_compute_time + avg_memory_time
                result.append((img_x*img_y, avg_compute_time, avg_memory_time, avg_time))
            each_binary_results[binary] = result
            
        os.system("mkdir -p LOGS")
        date_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S") if args.num_iter > 1 else "log"
        stat_file_name = f'profile_stats_{args.num_iter}_iterations_{date_time}.csv'
        write_to_csv(info_list, f'LOGS/{stat_file_name}')
            
        write_stats(each_binary_results)
        plot_results(each_binary_results, y_label="Average Execution Time (mu sec)")

    else:
        for binary in args.bin_list:
            print(f"Running {binary}...")
            result = []
            for img_x, img_y in zip(img_x_list, img_y_list):
                print(f"Image Size: {img_x}x{img_y}")
                avg_time = 0.0
                for filt_x, filt_y in zip(filt_x_list, filt_y_list):
                    print(f"Filter Size: {filt_x}x{filt_y}")
                    execution_time = run_binary(binary, img_x, img_y, filt_x, filt_y)
                    avg_time = avg_time + execution_time
                    check_output()
                    print("-" * 10 + "[SUCCESS]" + "-" * 10 + "\n")
                avg_time = avg_time / len(filt_x_list)
                result.append((img_x*img_y, avg_time))
            each_binary_results[binary] = result
            
        write_stats(each_binary_results)
        plot_results(each_binary_results)
    
if __name__ == "__main__":
    main()