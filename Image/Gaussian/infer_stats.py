import csv
import statistics
import os
import argparse
from collections import defaultdict

def compute_grouped_stats_from_csv(filename):
    groups = defaultdict(list)

    # Read and group
    with open(filename, 'r') as file:
        reader = csv.DictReader(file)
        for row in reader:
            key = (
                row["Binary"],
                row["Image Size"],
                row["Filter Size"]
            )

            groups[key].append({
                "compute": float(row["Compute Time (mu s)"]),
                "memory": float(row["Memory Time (mu s)"])
            })

    results = []

    # Compute stats per group
    for key, values in groups.items():
        compute_times = [v["compute"] for v in values]
        memory_times  = [v["memory"] for v in values]

        compute_std = statistics.stdev(compute_times) if len(compute_times) > 1 else 0
        memory_std  = statistics.stdev(memory_times) if len(memory_times) > 1 else 0

        result = {
            "Binary": key[0],
            "Image Size": key[1],
            "Filter Size": key[2],
            "Compute StdDev": compute_std,
            "percent Compute StdDev": (compute_std / statistics.mean(compute_times) * 100) if statistics.mean(compute_times) > 0 else 0,
            "Memory StdDev": memory_std,
            "percent Memory StdDev": (memory_std / statistics.mean(memory_times) * 100) if statistics.mean(memory_times) > 0 else 0,
            "Runs": len(values)
        }

        results.append(result)

    return results

def write_stats_csv(stats, filename="stats.csv"):
    import csv

    if not stats:
        return

    with open(filename, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=stats[0].keys())
        writer.writeheader()
        writer.writerows(stats)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute grouped stats from CSV")
    parser.add_argument("--input_csv", type=str, help="Path to input CSV file")
    
    args = parser.parse_args()
    
    if not args.input_csv:
        print("Please provide an input CSV file using --input_csv")
        exit(1)
        
    output_csv = f'inference_{os.path.basename(args.input_csv).split(".")[0]}.csv'
    stats = compute_grouped_stats_from_csv(args.input_csv)
    write_stats_csv(stats, f'LOGS/{output_csv}')
    print(f"Grouped stats written to LOGS/{output_csv}")