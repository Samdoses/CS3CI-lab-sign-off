#Import libraries
import random, statistics, csv, matplotlib.pyplot as plt

#PHASE 1: PROBLEM PARSER - read txt problem file and extracts useful information
def load_instances(filepath):
    instances = []
    current = {}

    #open file + clean contents
    with open(filepath, "r") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith(("#", "-")) or ":" not in line:
                continue
            
            #seperate the label from the value
            label, values_str = line.split(":", 1)
            label = label.strip()

            #Create arrays for each label and store all all values in the array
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


#Load the files
main_problem = load_instances("./problem_instances/cutting_problem_instance.txt")[0]
test_problems = load_instances("./problem_instances/cutting_instances_with_solutions.txt")

#Test print the values
print("Report instance pieces:", len(main_problem["pieces"]))          # Expected: 395
print("Test 1 pieces:", len(test_problems[0]["pieces"]))               # Expected: 20
print("Test 2 pieces:", len(test_problems[1]["pieces"]))               # Expected: 126

#PHASE 2: PROBLEM DECODER - Takes in the order of pieces, groups pieces into valid stock bars, returns total cost

#Precomputes a lookup table which stores the cheapest valid cost for every possible stock bar usage
#o(1) to lookup once the table has been built
def make_decoder(problem, cheapest_bar=True):
    pieces = problem["pieces"]
    stock_pairs = list(zip(problem["stock_lengths"], problem["stock_costs"]))
    max_stock = max(problem["stock_lengths"])
    max_stock_cost = min(c for l, c in stock_pairs if l == max_stock)

    # Precompute cheapest valid stock cost for every possible bar usage 0..max_stock
    cost_table = [0.0] * (max_stock + 1)
    for used in range(1, max_stock + 1):
        if cheapest_bar:
            cost_table[used] = min(c for l, c in stock_pairs if l >= used)
        else:
            cost_table[used] = max_stock_cost   #This is strictly naive baseline from brief

#evaluates via the next-fit packing, where the peices are added to a stock bar till all usable length is used and returns the cost of all used bars
    def evaluate(chromosome):
        #initialise the initial cost and number of the pieces
        total_cost = 0.0
        current_sum = 0

        for idx in chromosome:
            piece_len = pieces[int(idx)]

            # If there is still space on the bar, add the next piece
            if current_sum + piece_len <= max_stock:
                current_sum += piece_len
            # Otherwise close the bar, add its cost, and start a new bar with this piece
            else:
                total_cost += cost_table[current_sum]
                current_sum = piece_len

        #Add the cost of the last open bar to the final cost when no more pieces remain
        if current_sum > 0:
            total_cost += cost_table[current_sum]

        return total_cost
    return evaluate

# Reconstructs the full list of (bar_pieces, chosen_stock_len) activities for end-of-run verification
def decode_activities(chromosome, problem, cheapest_bar=True):
    pieces = problem["pieces"]
    stock_pairs = list(zip(problem["stock_lengths"], problem["stock_costs"]))
    max_stock = max(problem["stock_lengths"])
    max_stock_cost = min(c for l, c in stock_pairs if l == max_stock)

    def choose_stock(used_len):
        if cheapest_bar:
            return min(
                ((l, c) for l, c in stock_pairs if l >= used_len),
                key=lambda x: (x[1], x[0]),
            )
        return max_stock, max_stock_cost

    activities = []
    current_bar = []
    current_sum = 0
    total_cost = 0.0

    for idx in chromosome:
        piece_len = pieces[int(idx)]
        if current_sum + piece_len <= max_stock:
            current_bar.append(piece_len)
            current_sum += piece_len
        else:
            chosen_len, chosen_cost = choose_stock(current_sum)
            activities.append((current_bar, chosen_len))
            total_cost += chosen_cost
            current_bar = [piece_len]
            current_sum = piece_len

    if current_bar:
        chosen_len, chosen_cost = choose_stock(current_sum)
        activities.append((current_bar, chosen_len))
        total_cost += chosen_cost

    return activities, total_cost


# Evaluates whether the decoded activities satisfy all length and piece-quantity constraints
def verify_solution(activities, problem):
    valid_stocks = set(problem["stock_lengths"])
    cut_pieces = []

    for bar_pieces, chosen_stock_len in activities:
        assert chosen_stock_len in valid_stocks, f"Invalid stock length: {chosen_stock_len}"
        assert sum(bar_pieces) <= chosen_stock_len, (
            f"Bar overflow: {sum(bar_pieces)} > {chosen_stock_len}"
        )
        cut_pieces.extend(bar_pieces)

    assert sorted(cut_pieces) == sorted(problem["pieces"]), "Piece quantities do not match demand!"
    return True


# --- Quick sanity check (paste below your load_instances calls) ---
for name, prob in [("Test 1", test_problems[0]), ("Test 2", test_problems[1]), ("Main 395", main_problem)]:
    identity_chrom = list(range(len(prob["pieces"])))
    eval_fn = make_decoder(prob, cheapest_bar=True)
    fast_cost = eval_fn(identity_chrom)
    acts, full_cost = decode_activities(identity_chrom, prob, cheapest_bar=True)
    verify_solution(acts, prob)
    assert abs(fast_cost - full_cost) < 1e-9
    print(f"{name}: cost={fast_cost:.1f}, bars={len(acts)}, valid=True")