
import csv

cpu_file = "results/cpu_results.csv"
gpu_file = "results/gpu_results.csv"
cpu_results = {}
gpu_results = {}

with open(cpu_file, "r") as file:
    reader = csv.DictReader(file)
    for row in reader:
        cpu_results[int(row["Matrix Size"])] = float(row["CPU Time (ms)"])

with open(gpu_file, "r") as file:
    reader = csv.DictReader(file)
    for row in reader:
        size = int(row["Matrix Size"])
        gpu_results[size] = float(row["Total GPU Time (ms)"])

print("CPU vs GPU PERFORMANCE")
print("-" * 65)
print(f"{'Matrix':<15}{'CPU (ms)':<15}{'GPU (ms)':<15}{'Speedup':<15}")

for size in sorted(cpu_results):
    cpu = cpu_results[size]
    gpu = gpu_results[size]
    speedup = cpu / gpu

    print(f"{size:<15}{cpu:<15.3f}{gpu:<15.3f}{speedup:.2f}x")
