def load_instances(filepath):
    instances = []
    current = {}

    with open(filepath, "r") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith(("#", "-")) or ":" not in line:
                continue

            label, values_str = line.split(":", 1)
            label = label.strip()

            if label == "m":
                if current:
                    instances.append(current)
                current = {"m": int(values_str.strip())}
            elif label == "n":
                current["n"] = int(values_str.strip())
            elif label == "Stock lengths":
                current["stock_lengths"] = [int(x.strip()) for x in values_str.split(",")]
            elif label == "Stock costs":
                current["stock_costs"] = [float(x.strip()) for x in values_str.split(",")]
            elif label == "Piece lengths":
                current["piece_lengths"] = [int(x.strip()) for x in values_str.split(",")]
            elif label == "Quantities":
                current["quantities"] = [int(x.strip()) for x in values_str.split(",")]

    if current:
        instances.append(current)

    for inst in instances:
        expanded = []
        for length, qty in zip(inst["piece_lengths"], inst["quantities"]):
            expanded.extend([length] * qty)
        inst["pieces"] = expanded

    return instances


# --- Quick sanity check ---
main_problem = load_instances("./problem_instances/cutting_problem_instance.txt")[0]
test_problems = load_instances("./problem_instances/cutting_instances_with_solutions.txt")

print("Report instance pieces:", len(main_problem["pieces"]))          # Expected: 395
print("Test 1 pieces:", len(test_problems[0]["pieces"]))               # Expected: 20
print("Test 2 pieces:", len(test_problems[1]["pieces"]))               # Expected: 126