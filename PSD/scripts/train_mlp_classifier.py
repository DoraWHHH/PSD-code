"""Train a shared relevance head on projected token features."""
import argparse
from pathlib import Path
import sys
import torch
from torch.utils.data import DataLoader, TensorDataset, random_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from psd.classifier import MLPClassifier
from psd.training.mlp_data import HtScoreDataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jsonl_file", required=True)
    parser.add_argument("--ht_dir", required=True)
    parser.add_argument("--output_path", default="router.pt")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    data = HtScoreDataset(args.jsonl_file, args.ht_dir)
    if len(data) < 2:
        raise ValueError("Provide at least two responses")
    if len({(s.get("backbone"), s.get("projection_seed")) for s in data.samples}) != 1:
        raise ValueError("Use a single training backbone and projection seed")
    nval = max(1, round(0.1 * len(data)))
    loaders = []
    for index, part in enumerate(random_split(data, [len(data)-nval, nval])):
        x, y, _ = zip(*part)
        features = torch.cat(x)
        if features.size(1) != 2048:
            raise ValueError("Expected projected 2048-dimensional features")
        loaders.append(DataLoader(TensorDataset(features, torch.cat(y)), args.batch_size, shuffle=index==0))
        del x, y, features
    model = MLPClassifier().to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.)
    best = float("inf")
    Path(args.output_path).parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        for i, loader in enumerate(loaders):
            model.train(i==0)
            total = 0.
            with torch.set_grad_enabled(i==0):
                for x,y in loader:
                    loss = torch.nn.functional.binary_cross_entropy(model(x.to(args.device)), y.to(args.device))
                    if i==0:
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                    total += loss.item()*len(y)
            mean = total/len(loader.dataset)
            print(epoch+1, ("train","validation")[i], mean)
        if mean < best:
            torch.save(model.state_dict(), args.output_path)
            best = mean


if __name__ == "__main__":
    main()
