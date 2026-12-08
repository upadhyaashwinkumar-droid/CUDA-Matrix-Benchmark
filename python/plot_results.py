
import csv
import matplotlib.pyplot as plt

sizes = []
cpu_times = []
gpu_times = []

with open("results/cpu_results.csv", "r") as file:
    reader = csv.DictReader(file)
    for row in reader:
        sizes.append(int(row["Matrix Size"]))
        cpu_times.append(float(row["CPU Time (ms)"]))

with open("results/gpu_results.csv", "r") as file:
    reader = csv.DictReader(file)
    for row in reader:
        gpu_times.append(float(row["Total GPU Time (ms)"]))

# CPU vs GPU execution time
plt.figure(figsize=(9, 5))
plt.plot(sizes, cpu_times, marker="o", label="CPU")
plt.plot(sizes, gpu_times, marker="o", label="GPU")

plt.xlabel("Matrix Size")
plt.ylabel("Execution Time (ms)")
plt.title("CPU vs GPU Matrix Multiplication")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("results/performance_comparison.png")
plt.show()

print("Graph saved successfully!")
