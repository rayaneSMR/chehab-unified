"""Neural networks with many rotation keys, for the single agent (scripts/train_agent_small.py).

    python scripts/make_agent_networks.py > RL/fhe_rl/datasets/agent_networks.txt      one "expression:name" per line

A fully connected layer on an encrypted vector x of n values, with weights in clear, is computed by the usual method
of Halevi and Shoup: sum over i of diagonal_i * rotate(x, i). It needs n - 1 rotation keys, the main part of the memory
of encrypted networks. The activation is x^2, x^4 or x^8. Weights are small random integers, not those of a trained model:
only the structure of the program matters for its time and memory."""
import random


def dense(x: str, n: int, rng) -> str:
    terms = []
    for i in range(n):
        diagonal = "(Vec " + " ".join(str(rng.randint(2, 9)) for _ in range(n)) + ")"
        terms.append(f"(VecMul {diagonal} {x if i == 0 else f'(<< {x} {i})'})")
    while len(terms) > 1:           # a balanced sum
        terms = [f"(VecAdd {a} {b})" for a, b in zip(terms[::2], terms[1::2])] + (terms[-1:] if len(terms) % 2 else [])
    return terms[0]


def square(x: str) -> str:
    return f"(VecMul {x} {x})"


def network(n: int, layers: int, squares: int, last_activation: bool, seed: int = 0) -> str:
    rng, x = random.Random(seed), "(Vec " + " ".join(f"x{i}" for i in range(n)) + ")"
    for layer in range(layers):
        x = dense(x, n, rng)
        if layer < layers - 1 or last_activation:
            for _ in range(squares):
                x = square(x)
    return x


NETWORKS = {            # name: (values, layers, squarings per activation, activation after the last layer)
    "mlp_8_8_x2": (8, 2, 1, True),          # memory with everything kept: 88 MB, at least 31
    "dense_16_x4": (16, 1, 2, True),        # 119 MB, at least 26
    "dense_16_x8": (16, 1, 3, True),        # 138 MB, at least 31
    "dense_32_x2": (32, 1, 1, True),        # 132 MB, at least 19
    "dense_32_x4": (32, 1, 2, True),        # 214 MB, at least 26
}

if __name__ == "__main__":
    for name, shape in NETWORKS.items():
        print(f"{network(*shape)}:{name}")
