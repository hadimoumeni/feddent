"""
One dental clinic in the federation.

Each clinic does the same loop every round:
  - get the latest global weights from the server
  - train them on its own private data for a few epochs
  - send the new weights back

The images never leave the clinic, only the weights move around. That's the
whole reason federated learning is useful for medical data.

Flower's NumPyClient just wants the weights as lists of numpy arrays, so most of
the code below is shuffling weights between that and PyTorch.
"""

from collections import OrderedDict

import flwr as fl
import torch
import torch.nn as nn

from model import SimpleCNN

# use the GPU if there is one, otherwise CPU is fine for something this small
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --- helpers to convert weights between PyTorch and the numpy form Flower uses ---
def get_weights(model):
    # state_dict -> list of numpy arrays
    return [val.cpu().numpy() for _, val in model.state_dict().items()]


def set_weights(model, weights):
    # list of numpy arrays -> back into the model
    params_dict = zip(model.state_dict().keys(), weights)
    state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    model.load_state_dict(state_dict, strict=True)


# --- normal PyTorch training/eval, nothing federated going on here ---
def train(model, trainloader, epochs):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()

    for _ in range(epochs):
        for images, labels in trainloader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()


def test(model, testloader):
    """Runs the model over a loader and returns (avg loss, accuracy)."""
    criterion = nn.CrossEntropyLoss()
    model.eval()
    correct, total, loss_sum = 0, 0, 0.0

    with torch.no_grad():
        for images, labels in testloader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss_sum += criterion(outputs, labels).item()
            predictions = torch.argmax(outputs, dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    accuracy = correct / total
    avg_loss = loss_sum / len(testloader)
    return avg_loss, accuracy


class DentalClient(fl.client.NumPyClient):
    """A single clinic taking part in the training."""

    def __init__(self, client_id, trainloader, local_epochs):
        self.client_id = client_id
        self.trainloader = trainloader
        self.local_epochs = local_epochs
        self.model = SimpleCNN().to(DEVICE)

    def get_parameters(self, config):
        # server wants our current weights
        return get_weights(self.model)

    def fit(self, parameters, config):
        # load the global weights, train on our own data, hand the weights back
        set_weights(self.model, parameters)
        train(self.model, self.trainloader, epochs=self.local_epochs)
        num_examples = len(self.trainloader.dataset)
        return get_weights(self.model), num_examples, {}

    def evaluate(self, parameters, config):
        # the headline accuracy comes from the server's test set, so this is
        # just a light local check on our own data
        set_weights(self.model, parameters)
        loss, accuracy = test(self.model, self.trainloader)
        num_examples = len(self.trainloader.dataset)
        return float(loss), num_examples, {"accuracy": float(accuracy)}
