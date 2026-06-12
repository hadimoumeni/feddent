"""
Run this to start the whole thing:  python run.py

What it does:
  - loads MNIST and splits it non-IID across 5 clinics
  - starts a Flower simulation with those 5 clients and a FedAvg server
  - runs 10 rounds (each clinic trains 3 epochs locally per round)
  - saves the accuracy-per-round plot to results/accuracy_curve.png
"""

import warnings

import flwr as fl

# Flower's sim engine throws a bunch of deprecation warnings that just clutter
# the output, so I'm hiding them to keep the per-round accuracy readable.
warnings.filterwarnings("ignore")

from client import DentalClient
from dataset import load_datasets, describe_partitions
from server import build_strategy, plot_accuracy_curve

# tweak these to mess around with the setup
NUM_CLIENTS = 5
NUM_ROUNDS = 10
LOCAL_EPOCHS = 3
DIRICHLET_ALPHA = 0.5  # lower = more non-IID / more different clinics


def main():
    print("=" * 60)
    print("FedDent - Federated Learning across 5 dental clinics")
    print("=" * 60)

    # load + split the data
    trainloaders, testloader = load_datasets(
        num_clients=NUM_CLIENTS, alpha=DIRICHLET_ALPHA
    )
    describe_partitions(trainloaders)

    # Flower calls this to spin up a client. It hands us a partition id in the
    # node config and we just give that client its own slice of data.
    def client_fn(context):
        partition_id = int(context.node_config["partition-id"])
        client = DentalClient(
            client_id=partition_id,
            trainloader=trainloaders[partition_id],
            local_epochs=LOCAL_EPOCHS,
        )
        return client.to_client()

    strategy = build_strategy(testloader)

    print(f"\nStarting {NUM_ROUNDS} rounds of federated training "
          f"({LOCAL_EPOCHS} local epochs/round)...\n")

    # kick off the simulation, Flower handles spawning the clients
    history = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=NUM_CLIENTS,
        config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
        strategy=strategy,
    )

    # history.metrics_centralized is like {"accuracy": [(round, acc), ...]},
    # which is exactly what we want for the plot
    acc_points = history.metrics_centralized.get("accuracy", [])
    rounds = [r for r, _ in acc_points]
    accuracies = [a for _, a in acc_points]

    print("\nFinal accuracy per round:")
    for r, a in zip(rounds, accuracies):
        print(f"  Round {r:>2}: {a * 100:5.2f}%")

    plot_accuracy_curve(rounds, accuracies)
    print("\nDone! Open results/accuracy_curve.png to see the model improve.")


if __name__ == "__main__":
    main()
