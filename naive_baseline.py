import torch
import torch.nn as nn
import torch.optim as optim

from avalanche.benchmarks import SplitMNIST
from avalanche.models import SimpleMLP
from avalanche.training import Naive
from avalanche.training.plugins import EvaluationPlugin
from avalanche.evaluation.metrics import accuracy_metrics, loss_metrics
from avalanche.logging import InteractiveLogger

# Create benchmark
benchmark = SplitMNIST(n_experiences=5, seed=1)

# Model
model = SimpleMLP(num_classes=10)

# Optimizer
optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

# Strategy
strategy = Naive(
    model=model,
    optimizer=optimizer,
    criterion=nn.CrossEntropyLoss(),
    train_mb_size=32,
    train_epochs=1,
    eval_mb_size=32,
    plugins=[EvaluationPlugin(
        accuracy_metrics(minibatch=False, epoch=True, experience=True, stream=True),
        loss_metrics(minibatch=False, epoch=True, experience=True, stream=True),
        loggers=[InteractiveLogger()]
    )]
)

# Train and evaluate
for experience in benchmark.train_stream:
    strategy.train(experience)
    strategy.eval(benchmark.test_stream)