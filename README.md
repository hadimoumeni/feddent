# FedDent 🦷 — Federated Learning for Dental Clinics

FedDent is a small, self-contained simulation of **federated learning (FL)** in a
healthcare setting. It imagines **5 dental clinics** that want to train a shared
AI model to read images — but, crucially, they are **not allowed to share their
patients' data** with each other or with a central server.

Federated learning solves exactly this problem. FedDent demonstrates the core
idea end-to-end using PyTorch and the [Flower](https://flower.ai/) (`flwr`)
framework, with MNIST handwritten digits standing in for medical images.

> Built as a learning project to demonstrate the fundamentals of federated
> learning: **local training, weight aggregation, and global model improvement
> over rounds — without any client ever sharing raw data.**

---

## What is Federated Learning?

Normally, to train an AI model you gather all your data in one place and train on
it. In healthcare that's often **impossible or illegal**: patient records and
medical images are sensitive and protected by laws like HIPAA and GDPR. A
hospital usually *cannot* upload its patient images to a shared server.

Federated learning flips the script. Instead of bringing the **data to the
model**, you bring the **model to the data**:

1. A central server holds one **global model** and sends a copy to each clinic.
2. Each clinic trains that model **locally**, on its own private data.
3. Each clinic sends back only the **updated model weights** — never the images.
4. The server **averages** all the updates into a new, improved global model.
5. Repeat for several "communication rounds". The shared model keeps getting
   better, even though the raw data never left any clinic.

The data stays home; only numbers (weights) travel. That's the whole trick.

```
        ┌─────────────────── Server (global model) ───────────────────┐
        │      sends weights ↓                  ↑ sends back weights    │
   ┌────┴────┐   ┌─────────┐   ┌─────────┐   ┌─────────┐   ┌─────────┐
   │ Clinic 0│   │ Clinic 1│   │ Clinic 2│   │ Clinic 3│   │ Clinic 4│
   │ 🦷 data │   │ 🦷 data │   │ 🦷 data │   │ 🦷 data │   │ 🦷 data │
   └─────────┘   └─────────┘   └─────────┘   └─────────┘   └─────────┘
   (data never leaves the clinic — only model weights are shared)
```

## Why it matters for healthcare privacy

- **Patient data never moves.** Images stay inside each clinic's own systems, so
  there's no risky central database of medical records to leak or be hacked.
- **Collaboration without exposure.** A small clinic with little data benefits
  from the patterns learned across *all* clinics, getting a better model than it
  could ever train alone — without seeing anyone else's patients.
- **Regulatory friendliness.** Because raw data isn't shared, federated learning
  is far easier to reconcile with privacy laws like HIPAA and GDPR.

This is why FL is a genuinely big deal in medical AI: it lets institutions pool
their *knowledge* without pooling their *data*.

## How FedAvg works

FedDent uses **FedAvg** (Federated Averaging), the classic aggregation algorithm
from [McMahan et al., 2017](https://arxiv.org/abs/1602.05629). Each round:

1. The server sends the current global weights **W** to all clinics.
2. Clinic *k* trains locally for a few epochs and produces updated weights **Wₖ**.
3. The server combines them with a **weighted average**, where each clinic's
   contribution is weighted by how many samples *nₖ* it trained on:

   ```
   W_new = Σ (nₖ / n) · Wₖ           (n = total samples across all clinics)
   ```

   A clinic with more data pulls the global model a little harder — which is fair.

Averaging the weights effectively blends what every clinic learned into one model
that performs well across all of them.

## Non-IID data (making it realistic)

In the real world, no two clinics see the same mix of cases. To imitate this,
FedDent does **not** give each clinic an even slice of MNIST. Instead it uses a
**Dirichlet distribution** (`alpha = 0.5`) to give every clinic a *different,
skewed* mix of digit classes — so the clients are **non-IID** (not independent
and identically distributed). This data heterogeneity is one of the main
challenges in real federated learning, and FedAvg handles it well here.

`dataset.py` prints each clinic's digit distribution when you run it, so you can
see the skew for yourself.

---

## Project structure

```
feddent/
├── README.md          # you are here
├── requirements.txt   # dependencies
├── model.py           # the CNN (2 conv + 2 fully-connected layers)
├── dataset.py         # loads MNIST and splits it non-IID across 5 clients
├── client.py          # a single dental clinic (local training/eval)
├── server.py          # FedAvg strategy + central evaluation + plotting
├── run.py             # entry point — runs the whole simulation
└── results/
    └── accuracy_curve.png   # accuracy-over-rounds plot (created on run)
```

## The model

A small, classic CNN in PyTorch (`model.py`):

- **2 convolutional layers** (1→32→64 channels, 5×5 filters, ReLU + 2×2 max-pool)
- **2 fully connected layers** (1024 → 128 → 10)
- **Cross-entropy loss** + **Adam optimizer**

## Federated setup

| Setting                | Value |
| ---------------------- | ----- |
| Clients (clinics)      | 5     |
| Dataset                | MNIST (non-IID, Dirichlet α = 0.5) |
| Aggregation            | FedAvg |
| Local epochs per round | 3     |
| Communication rounds   | 10    |
| Evaluation             | Central test set on the server after each round |

You can tweak any of these at the top of `run.py`.

---

## How to run

```bash
# 1. (optional) create a virtual environment
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate

# 2. install dependencies
pip install -r requirements.txt

# 3. run the simulation
python run.py
```

MNIST downloads automatically on first run. You'll see the global model's test
accuracy printed after every round, and a plot saved to
`results/accuracy_curve.png`.

## Results

Starting from an untrained model (~10% accuracy, i.e. random guessing across 10
digits), the shared global model improves quickly over the 10 communication
rounds and settles around **98–99%** accuracy on the held-out MNIST test set —
**even though the 5 clinics never shared a single image with each other.**

![Accuracy over communication rounds](results/accuracy_curve.png)

The curve climbs steeply in the first couple of rounds (the model learns the
basics fast) and then flattens as it fine-tunes. That rising line is the whole
point: collaborative improvement from private, decentralized data.

> Exact numbers vary slightly run-to-run because of random initialisation, but
> the trend is always the same — up and to the right.

## Notes & caveats

- This is an educational simulation. Real federated deployments add things like
  **secure aggregation** and **differential privacy** to protect the weight
  updates themselves, plus handling for clients dropping in and out.
- MNIST is a friendly stand-in; real dental/medical imaging is far harder, but
  the federated *plumbing* is exactly what's shown here.

## References

- McMahan et al., *Communication-Efficient Learning of Deep Networks from
  Decentralized Data* (FedAvg), 2017 — https://arxiv.org/abs/1602.05629
- Flower framework — https://flower.ai/
