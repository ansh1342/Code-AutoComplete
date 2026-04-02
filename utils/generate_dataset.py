import random

functions = [
    "add", "subtract", "multiply", "divide",
    "binary_search", "two_sum", "reverse_list",
    "factorial", "fibonacci", "max_element"
]

variables = ["a", "b", "x", "y", "num", "arr", "n", "i", "j"]


def generate_function():
    func = random.choice(functions)
    v1 = random.choice(variables)
    v2 = random.choice(variables)

    code = f"def {func}({v1}, {v2}):\n"
    code += f"    return {v1} + {v2}\n\n"
    return code


def generate_loop():
    var = random.choice(variables)
    n = random.randint(5, 50)

    code = f"for {var} in range({n}):\n"
    code += f"    print({var})\n\n"
    return code


def generate_if():
    v1 = random.choice(variables)
    v2 = random.choice(variables)

    code = f"if {v1} > {v2}:\n"
    code += f"    return {v1}\n"
    code += f"else:\n"
    code += f"    return {v2}\n\n"
    return code


def generate_class():
    code = "class Node:\n"
    code += "    def __init__(self, val):\n"
    code += "        self.val = val\n"
    code += "        self.next = None\n\n"
    return code


def generate_dataset(size=500):
    data = ""

    for _ in range(size):
        choice = random.choice([
            generate_function,
            generate_loop,
            generate_if,
            generate_class
        ])
        data += choice()

    return data


# 🔥 Generate dataset
dataset = generate_dataset(1000)

with open("dataset/code_data.txt", "w", encoding="utf-8") as f:
    f.write(dataset)

print("✅ Dataset generated successfully!")