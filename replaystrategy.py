# replaytest.py
import torch
import torch.nn as nn
import torch.optim as optim

from avalanche.benchmarks.classic import SplitMNIST
from avalanche.models import SimpleMLP
from avalanche.training import Replay
from avalanche.evaluation.metrics import accuracy_metrics, loss_metrics
from avalanche.logging import InteractiveLogger
from avalanche.training.plugins import EvaluationPlugin


benchmark = SplitMNIST(n_experiences=5, seed=123, fixed_class_order=list(range(10)))

# 2. Model, optimizer, loss

model = SimpleMLP(num_classes=benchmark.n_classes)
optimizer = optim.SGD(model.parameters(), lr=0.01)
criterion = nn.CrossEntropyLoss()

# 3. Logger + Evaluation

interactive_logger = InteractiveLogger()
eval_plugin = EvaluationPlugin(
    accuracy_metrics(epoch=True, experience=True, stream=True),
    loss_metrics(epoch=True, experience=True, stream=True),
    loggers=[interactive_logger]
)

# 4. Replay Strategy

replay_strategy = Replay(
    model,
    optimizer,
    criterion,
    mem_size=200,             # buffer size (number of samples stored)
    train_mb_size=32,
    train_epochs=1,
    eval_mb_size=32,
    evaluator=eval_plugin
)
# 5. Training Loop

print("🚀 Starting Replay training...")
for exp in benchmark.train_stream:
    print(f"\n🔹 Training on experience {exp.current_experience}")
    replay_strategy.train(exp)
    print("✅ Training complete")

    print("🔍 Evaluation on test stream")
    replay_strategy.eval(benchmark.test_stream)