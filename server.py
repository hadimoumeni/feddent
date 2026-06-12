"""
The server side.

The server never touches any clinic's data. All it does is:
  - average the weights the clinics send back (FedAvg)
  - after each round, test the averaged global model on a held-out test set so
    we can watch the accuracy go up

FedAvg (McMahan et al. 2017) is just a weighted average of everyone's weights,
weighted by how many samples each clinic trained on. Clinics with more data get
a bit more say, which seems fair.
"""

import os

import matplotlib

matplotlib.use("Agg")  # no display needed, just saving a png
import matplotlib.pyplot as plt

import flwr as fl

from client import SimpleCNN, set_weights, test, DEVICE


def get_evaluate_fn(testloader):
    """Builds the function Flower calls after each round to score the global
    model. This is the accuracy number we actually trust, since it's on the
    full test set rather than any one clinic's data."""
    model = SimpleCNN().to(DEVICE)

    def evaluate(server_round, parameters, config):
        set_weights(model, parameters)
        loss, accuracy = test(model, testloader)
        print(f"  [Server] Round {server_round:>2} | "
              f"global test accuracy = {accuracy * 100:5.2f}%  (loss {loss:.4f})")
        return loss, {"accuracy": accuracy}

    return evaluate


def weighted_average(metrics):
    """Averages the clients' self-reported accuracy, weighted by sample count.
    metrics is a list of (num_examples, {"accuracy": ...}). This is just a
    nice-to-have - the real number comes from the server eval above."""
    total = sum(num_examples for num_examples, _ in metrics)
    weighted_acc = sum(num_examples * m["accuracy"] for num_examples, m in metrics)
    return {"accuracy": weighted_acc / total}


def build_strategy(testloader):
    """Sets up FedAvg. We've only got 5 clients so we just use all of them
    every round instead of sampling."""
    return fl.server.strategy.FedAvg(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=5,
        min_evaluate_clients=5,
        min_available_clients=5,
        evaluate_fn=get_evaluate_fn(testloader),  # central eval each round
        evaluate_metrics_aggregation_fn=weighted_average,
    )


def plot_accuracy_curve(rounds, accuracies, out_path="results/accuracy_curve.png"):
    """Saves the accuracy-vs-round line chart."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.plot(rounds, [a * 100 for a in accuracies], marker="o", color="#2a7de1")
    plt.title("FedDent - Global Model Accuracy over Communication Rounds")
    plt.xlabel("Communication round")
    plt.ylabel("Global test accuracy (%)")
    plt.xticks(rounds)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"\nSaved accuracy curve to {out_path}")
