"""pytorchexample: A Flower / PyTorch app."""

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from pytorchexample.vac_data import (
    DAYS,
    WINDOW,
    held_out_sessions,
    load_trials,
    sessions_for_partition,
)


class Net(nn.Module):
    """Deep Sets classifier: predicts extinction day E1/E2/E3 from one tone trial.

    A trial is a *set* of neurons, each with a 400-sample trace. The number of
    neurons varies between sessions and mice, and neuron i in one mouse has
    nothing to do with neuron i in another, so the model must not depend on
    neuron count or order. It does this in three steps:

      1. phi:  the same small network encodes every neuron's trace into k
               features (shared weights, so it works for any neuron).
      2. pool: combine across neurons with mean and max. Both ignore order
               and work for any count, which is what keeps the weight shapes
               identical on every client for FedAvg.
      3. head: a linear layer maps the pooled 2k features to 3 logits.

    The ReLU in phi matters: with a purely linear phi, mean pooling would equal
    phi(mean trace), i.e. the old neuron-averaging model.
    """

    def __init__(self, in_features: int = WINDOW, k: int = 16,
                 num_classes: int = len(DAYS)):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(in_features, k), nn.ReLU())
        self.head = nn.Linear(2 * k, num_classes)

    def forward(self, x, mask):
        """x: (batch, n_cells, 400) zero-padded; mask: (batch, n_cells) bool, True = real neuron."""
        h = self.phi(x)                                    # (batch, n_cells, k)
        m = mask.unsqueeze(-1)                             # (batch, n_cells, 1)

        # Masked mean: sum only real neurons, divide by how many there are.
        mean = (h * m).sum(dim=1) / m.sum(dim=1)           # (batch, k)
        # Masked max: padded rows set to -inf so they can never be the max.
        mx = h.masked_fill(~m, float("-inf")).amax(dim=1)  # (batch, k)

        return self.head(torch.cat([mean, mx], dim=1))     # (batch, 3)


class NeuronDropout(Dataset):
    """Training-time augmentation: each time a trial is fetched, keep a random
    subset of its neurons (`keep_frac` of them, at least 1).

    A tone response should be recognisable from any large sample of the
    recorded neurons, so this gives the model a slightly different view of
    every trial on every epoch without needing new data. Fetching is random
    each time, so epoch 1 and epoch 2 see different subsets.
    Only the training set is wrapped; testing always uses all neurons.
    """

    def __init__(self, trials, keep_frac: float = 0.8):
        self.trials = trials
        self.keep_frac = keep_frac

    def __len__(self):
        return len(self.trials)

    def __getitem__(self, i):
        traces, label = self.trials[i]                  # (n_cells, 400)
        n_keep = max(1, round(len(traces) * self.keep_frac))
        idx = torch.randperm(len(traces))[:n_keep]      # random neurons, no repeats
        return traces[idx], label                       # order is irrelevant to Net


def pad_collate(batch):
    """Combine trials with different neuron counts into one padded batch.

    batch: list of (traces (n_cells, 400), label) pairs from the dataset.
    Returns a dict with x (B, max_cells, 400), mask (B, max_cells), label (B,).
    """
    traces, labels = zip(*batch)
    lengths = torch.tensor([len(t) for t in traces])
    x = pad_sequence(traces, batch_first=True)  # zero-pads dim 0 up to max_cells
    mask = torch.arange(x.shape[1])[None, :] < lengths[:, None]
    return {"x": x, "mask": mask, "label": torch.tensor(labels)}


def stratified_split(labels, test_frac=0.2, seed=42):
    """Split indices so each class keeps its share in train and test.

    With ~12 trials per class, a plain random split could leave a class out
    of the test set. Every class with 2+ trials gets at least 1 test trial.
    """
    rng = np.random.default_rng(seed)
    train_idx, test_idx = [], []
    for c in np.unique(labels):
        idx = rng.permutation(np.flatnonzero(labels == c))
        n_test = max(1, round(len(idx) * test_frac)) if len(idx) > 1 else 0
        test_idx += idx[:n_test].tolist()
        train_idx += idx[n_test:].tolist()
    return train_idx, test_idx


def build_trials(sessions):
    """Turn sessions into a list of (traces (n_cells, 400), label) pairs, one per tone.

    Shared by the clients (load_data) and the server (load_centralized_dataset)
    so both always see trials built the same way.
    """
    trials = []
    for s in sessions:
        windows, tone_types = load_trials(s)  # (n_trials, n_cells, 400)
        # Keep only CS_MC trials; drop CS_SC and CS_m for simplicity.
        # SC-context sessions have no CS_MC tones, so they contribute 0 rows.
        keep = np.array(tone_types) == "CS_MC"
        for w in windows[keep]:
            # No averaging: keep every neuron. n_cells differs per session,
            # so trials are kept as a list rather than one stacked array.
            trials.append((torch.tensor(w, dtype=torch.float32), s.label))
    return trials


def load_data(partition_id: int, num_partitions: int, batch_size: int):
    """Train/test DataLoaders over one mouse's CS_MC tone trials."""
    # This client's mouse: partition_id indexes the sorted list of
    # training mice, so the same id always maps to the same animal.
    sessions = sessions_for_partition(partition_id, num_partitions)
    trials = build_trials(sessions)

    labels = np.array([label for _, label in trials])
    train_idx, test_idx = stratified_split(labels)

    # Train: random neuron subsets each epoch (augmentation).
    # Test: a plain list works as a Dataset (DataLoader only needs len() and
    # [i]) and always gives every neuron, so evaluation is deterministic.
    trainset = NeuronDropout([trials[i] for i in train_idx], keep_frac=0.8)
    testset = [trials[i] for i in test_idx]
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True,
                             collate_fn=pad_collate)
    testloader = DataLoader(testset, batch_size=batch_size, collate_fn=pad_collate)
    return trainloader, testloader


_held_out_trials = None  # cached: the server evaluates every round, data never changes


def load_centralized_dataset(batch_size: int = 64):
    """DataLoader over the held-out mice (vac_data.HELD_OUT), for the server.

    No client ever trains on these animals, so accuracy here measures how
    well the shared model generalizes to brand-new mice. All their trials
    are used and no augmentation is applied.
    """
    global _held_out_trials
    if _held_out_trials is None:
        _held_out_trials = build_trials(held_out_sessions())
    return DataLoader(_held_out_trials, batch_size=batch_size, collate_fn=pad_collate)


def train(net, trainloader, epochs, lr, device):
    """Train the model on this client's trials; return the average batch loss.

    Updates `net` in place: client_app reads the new weights with
    net.state_dict() afterwards and sends them to the server.
    """
    net.to(device)
    criterion = nn.CrossEntropyLoss()  # applies softmax to the logits itself
    # Adam rather than the template's SGD: on this data SGD at lr=0.1 diverged
    # and SGD at 0.01 was jumpy; Adam at 1e-3 trained smoothly. Its internal
    # state is rebuilt every round because clients are stateless; that's fine.
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)

    net.train()  # training mode (matters for layers like dropout/batchnorm)
    running_loss, n_batches = 0.0, 0
    for _ in range(epochs):
        for batch in trainloader:
            x = batch["x"].to(device)
            mask = batch["mask"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()                   # clear last step's gradients
            loss = criterion(net(x, mask), labels)  # forward pass
            loss.backward()                         # backprop: compute gradients
            optimizer.step()                        # update the weights

            running_loss += loss.item()
            n_batches += 1
    return running_loss / n_batches


def test(net, testloader, device):
    """Evaluate on the test set; return (average loss per trial, accuracy)."""
    net.to(device)
    # reduction="sum" adds up per-trial losses, so dividing by the number of
    # trials gives a true per-trial average even when the last batch is smaller.
    criterion = nn.CrossEntropyLoss(reduction="sum")

    net.eval()  # evaluation mode
    total_loss, correct = 0.0, 0
    with torch.no_grad():  # no gradients needed: faster, less memory
        for batch in testloader:
            x = batch["x"].to(device)
            mask = batch["mask"].to(device)
            labels = batch["label"].to(device)

            logits = net(x, mask)
            total_loss += criterion(logits, labels).item()
            correct += (logits.argmax(dim=1) == labels).sum().item()  # highest score = prediction

    n = len(testloader.dataset)
    return total_loss / n, correct / n
