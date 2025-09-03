import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from avalanche.benchmarks import SplitMNIST
from avalanche.training import EWC
from avalanche.evaluation.metrics import accuracy_metrics, loss_metrics
from avalanche.training.plugins import EvaluationPlugin
from avalanche.logging import InteractiveLogger
from avalanche.models import SimpleMLP

# 1️⃣ Create Benchmark
benchmark = SplitMNIST(n_experiences=5, return_task_id=True)

# 2️⃣ Define model, optimizer, criterion
model = SimpleMLP(num_classes=10, hidden_size=400)
optimizer = optim.SGD(model.parameters(), lr=0.01)
criterion = nn.CrossEntropyLoss()

# 3️⃣ Logger + Evaluation Plugin
interactive_logger = InteractiveLogger()
eval_plugin = EvaluationPlugin(
    accuracy_metrics(epoch=True, experience=True, stream=True),
    loss_metrics(epoch=True, experience=True, stream=True),
    loggers=[interactive_logger]
)

# 4️⃣ Define EWC Strategy (tuned)
ewc_strategy = EWC(
    model=model,
    optimizer=optimizer,
    criterion=criterion,
    train_mb_size=32,
    train_epochs=3,
    ewc_lambda=1000.0,
    evaluator=eval_plugin
)

# 5️⃣ Train & Evaluate
results = []
for exp in benchmark.train_stream:
    print(f"\n🔹 Training on experience {exp.current_experience}")
    ewc_strategy.train(exp)
    print("🔍 Evaluating...")
    res = ewc_strategy.eval(benchmark.test_stream)
    results.append(res)

# 6️⃣ Extract only per-experience, per-task final accuracies
task_acc = {}

import re

for i, res in enumerate(results):
    for k, v in res.items():
        if "Top1_Acc_Exp" in k:
            match = re.search(r'Exp(\d+)', k)
            exp_id = match.group(1) if match else k
            if exp_id not in task_acc:
                task_acc[exp_id] = []
            task_acc[exp_id].append(v)
# 7️⃣ Plot results (clean, presentation-ready)
plt.figure(figsize=(8, 6))

for exp_id, accs in task_acc.items():
    plt.plot(
        range(len(accs)),
        accs,
        marker='o',
        linewidth=2,
        markersize=7,
        label=f"Task {exp_id}"
    )

plt.xlabel("Experience", fontsize=12)
plt.ylabel("Test Accuracy", fontsize=12)
plt.title("EWC on SplitMNIST – Per-Task Accuracy", fontsize=14, weight='bold')

plt.xticks(range(len(results)))
plt.ylim(0, 1.05)
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend(title="Tasks", fontsize=10)
plt.tight_layout()

# Save for presentation
plt.savefig("ewc_splitmnist.png", dpi=300)
plt.savefig("ewc_splitmnist.svg")  # scalable vector graphic
plt.show()