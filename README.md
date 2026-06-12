# FedDent

A small federated learning simulation. Five dental clinics train one shared image model without any of them sharing patient data, using PyTorch and the Flower framework with MNIST as a stand-in for medical images.

## The idea

In healthcare you usually can't pool data, so the question is whether you can still pool the learning. Federated learning sends the model to the data instead of the data to the model. The server keeps a global model and sends a copy to each clinic, each clinic trains it locally and sends back only the updated weights, and the server averages those weights into a new global model. Repeat for a few rounds and the shared model gets good without any raw data leaving a clinic.

The aggregation is FedAvg (McMahan et al., 2017): a weighted average of every clinic's weights, weighted by how many samples each one trained on.

## Setup

- 5 clients (clinics), MNIST split across them
- Non-IID partitioning via a Dirichlet distribution (alpha = 0.5), so each clinic gets a different, skewed mix of digits
- CNN: 2 conv layers + 2 fully connected layers, cross-entropy loss, Adam optimizer
- FedAvg aggregation, 3 local epochs per round, 10 communication rounds
- Global accuracy evaluated on the held-out test set after each round

These are all set at the top of `run.py`.

## Files

```
model.py     CNN definition
dataset.py   loads MNIST and partitions it non-IID across the clinics
client.py    a single clinic (local training and evaluation)
server.py    FedAvg strategy, per-round evaluation, plotting
run.py       entry point
```

## Running it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run.py
```

MNIST downloads on first run. Accuracy is printed after each round and a plot is saved to `results/accuracy_curve.png`.

## Results

The model starts at ~10% (random guessing), reaches ~97% after one round, and settles around 99% after ten, without any clinic sharing an image. Exact numbers vary slightly between runs.

![Accuracy over communication rounds](results/accuracy_curve.png)

## Limitations

MNIST is too easy to really stress the non-IID setup, so accuracy stays near the ceiling and the hard part of federated learning doesn't show up in the plot. There's no baseline to compare against, and the privacy guarantees (secure aggregation, differential privacy) are described here but not implemented. Natural next steps: sweep alpha to watch accuracy degrade as clients get more skewed, and add a centralized baseline to the plot.

## References

- McMahan et al., *Communication-Efficient Learning of Deep Networks from Decentralized Data*, 2017 — https://arxiv.org/abs/1602.05629
- Flower — https://flower.ai/
