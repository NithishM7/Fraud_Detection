from src.data import simulate
from src.train import train

if __name__ == "__main__":
    for product in ("debit", "crypto"):
        train(simulate(product), product)
