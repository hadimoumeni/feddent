"""
Loads MNIST and splits it up between the 5 "clinics".

The thing I actually cared about here is making the split non-IID. If you just
give every clinic an even slice it's not realistic - real clinics see different
mixes of cases. So instead each clinic gets a different, lopsided set of digits.

I'm using a Dirichlet distribution to do this, which is the usual way people
fake label imbalance in FL papers. Small alpha = very skewed clients, big alpha
= clients all look the same.
"""

import numpy as np
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

# the usual MNIST mean/std for normalising
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081

SEED = 42  # fixed so the split is the same every run


def _get_transform():
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
        ]
    )


def _dirichlet_partition(labels, num_clients, alpha, rng):
    """Splits the sample indices into num_clients skewed groups.

    For each digit, draw a random proportion vector and hand that digit's
    samples out to the clients based on it. End result: every client ends up
    with its own weird mix of digits. Returns one list of indices per client.
    """
    num_classes = int(labels.max()) + 1
    client_indices = [[] for _ in range(num_clients)]

    for c in range(num_classes):
        idx_c = np.where(labels == c)[0]  # all the samples that are digit c
        rng.shuffle(idx_c)

        # how much of this digit each client gets (adds up to 1)
        proportions = rng.dirichlet(alpha=[alpha] * num_clients)

        # turn those proportions into cut points and slice up the indices
        split_points = (np.cumsum(proportions) * len(idx_c)).astype(int)[:-1]
        for client_id, chunk in enumerate(np.split(idx_c, split_points)):
            client_indices[client_id].extend(chunk.tolist())

    # shuffle each client's indices so the digits aren't all clumped together
    for idx in client_indices:
        rng.shuffle(idx)

    return client_indices


def load_datasets(num_clients=5, alpha=0.5, batch_size=32, data_root="./data"):
    """Returns a list of trainloaders (one per clinic) and a single testloader.

    The testloader is the full MNIST test set and only the server uses it, to
    check how the global model is doing each round.
    alpha controls how non-IID things are - lower means more heterogeneous.
    """
    transform = _get_transform()

    # grabs MNIST (downloads it the first time)
    trainset = datasets.MNIST(data_root, train=True, download=True, transform=transform)
    testset = datasets.MNIST(data_root, train=False, download=True, transform=transform)

    rng = np.random.default_rng(SEED)

    labels = np.array(trainset.targets)
    client_indices = _dirichlet_partition(labels, num_clients, alpha, rng)

    # wrap each client's chunk in its own loader
    trainloaders = []
    for indices in client_indices:
        subset = Subset(trainset, indices)
        loader = DataLoader(subset, batch_size=batch_size, shuffle=True)
        trainloaders.append(loader)

    testloader = DataLoader(testset, batch_size=256, shuffle=False)

    return trainloaders, testloader


def describe_partitions(trainloaders):
    """Just prints how many images + which digits each clinic ended up with,
    so you can eyeball that the clients really are different."""
    print("\nPer-client data distribution (digit counts):")
    print("-" * 60)
    for client_id, loader in enumerate(trainloaders):
        subset = loader.dataset  # this is a Subset
        targets = np.array(subset.dataset.targets)[subset.indices]
        counts = np.bincount(targets, minlength=10)
        total = counts.sum()
        mix = " ".join(f"{d}:{n:>4}" for d, n in enumerate(counts))
        print(f"Clinic {client_id} ({total:>5} imgs) | {mix}")
    print("-" * 60)
