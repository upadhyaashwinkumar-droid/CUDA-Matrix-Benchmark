
import csv
import matplotlib.pyplot as plt

sizes = []
speedups = []

with open("results/cpu_results.csv", "r") as file:
    cpu = {
        int(row["Matrix Size"]): float(row["CPU Time (ms)"])
        for row in csv.DictReader(file)
    }

with open("results/gpu_results.csv", "r") as file:
    gpu = {
        int(row["Matrix Size"]): float(row["Total GPU Time (ms)"])
        for row in csv.DictReader(file)
    }

for size in sorted(cpu):
    sizes.append(size)
    speedups.append(cpu[size] / gpu[size])

plt.figure(figsize=(8, 5))
plt.bar([str(s) for s in sizes], speedups)

plt.xlabel("Matrix Size")
plt.ylabel("Speedup (times)")
plt.title("GPU Speedup Over CPU")
plt.grid(axis="y")
plt.tight_layout()
plt.savefig("results/speedup_graph.png")
plt.show()

print("Speedup graph saved!")
