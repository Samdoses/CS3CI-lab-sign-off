#Import libraries
import random, statistics, csv, math, matplotlib.pyplot as plt, numpy as np
from scipy import stats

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

#PHASE 3: EA OPERATORS

    # Performs order one crossover on pair of parents, returning two offspring
def order_one_crossover(parent_1, parent_2):
  def single_order_one_crossover(parent_1, parent_2, sublist_start,
                                 sublist_len):
    offspring = [None]*len(parent_1)
    
    # Works out where the end of the sublist should be if the sublist loops
    # round past the end of the list.
    sublist_end = sublist_start + sublist_len
    if sublist_end >= len(parent_1):
      sublist_end = sublist_end - len(parent_1)

    # Copy sub-list from parent 1 into offspring
    sublist_pos = sublist_start
    while sublist_pos != sublist_end:
      offspring[sublist_pos] = parent_1[sublist_pos]
      sublist_pos = sublist_pos + 1
      if sublist_pos == len(parent_1):
        sublist_pos = 0

    # Get cities which aren't yet in offspring in the order in which they
    # appear in parent 2, starting at the end of the sub-list copied on the
    # previous step.
    remaining_cities = []
    present = set(offspring)
    remainder_pos = sublist_end
    started = False
    while not started or remainder_pos != sublist_end:
      started = True
      city = parent_2[remainder_pos]
      if city not in present:
        remaining_cities.append(city)
      remainder_pos = remainder_pos + 1
      if remainder_pos == len(parent_1):
        remainder_pos = 0
        
    # Insert the remaining cities into offspring, starting at the end of the
    # sub-list from parent 1
    offspring_pos = sublist_end
    for city in remaining_cities:
      offspring[offspring_pos] = city
      offspring_pos = offspring_pos + 1
      if offspring_pos == len(parent_1):
        offspring_pos = 0

    return offspring
  
  # Picks the starting point and length of the sublist to be used for order 1
  # mutation. The length is constrained to be no more than the length of an
  # individual - 2 as, past this length, the resulting offspring is guaranteed
  # to be a clone of the parent.
  sublist_start = random.randint(0,len(parent_1) - 1)
  sublist_len = random.randint(0,len(parent_1) - 2)
    
  offspring_1 = single_order_one_crossover(parent_1,parent_2,sublist_start,
                                           sublist_len)
  offspring_2 = single_order_one_crossover(parent_2,parent_1,sublist_start,
                                           sublist_len)
  return offspring_1, offspring_2

# Performs swap mutation on a single offspring, returning the mutated
# individual
def swap_mutation(offspring):
  mutated_offspring = offspring.copy()
  i = random.randint(0,len(offspring)-2)
  j = random.randint(i+1,len(offspring)-1)
  mutated_offspring[i], mutated_offspring[j] = offspring[j], offspring[i]
  return mutated_offspring

#!NOVEL!#
# Performs a inversion mutation on a single offspring, returning the mutated individual 
# (pg69 Introduction to evolutionary programming)
def inversion_mutation(offspring):
  mutated_offspring = offspring.copy()
  i = random.randint(0,len(offspring)-2)
  j = random.randint(i+1,len(offspring)-1)
  #Reverse the slice between index i and j rather than just swapping i and j
  mutated_offspring[i : j + 1] = mutated_offspring[i : j + 1][::-1]
  return mutated_offspring

# PHASE 4: UNIFIED CUSTOM EA & ISLAND MODEL LOOP
# Tournament selection: pick `tournament_size` random individuals and return the lowest-cost winner
def select_parent(island, island_costs, tournament_size):
    contenders = random.sample(range(len(island)), tournament_size)
    best_idx = min(contenders, key=lambda idx: island_costs[idx])
    return island[best_idx]


# Single-island evolution step: preserve elites, then fill the rest via tournament selection, crossover & mutation
def evolve_island(
    island,
    island_costs,
    tournament_size,
    elitism_count,
    crossover_prob,
    mutation_prob,
    mutation_operator,
):
    # Pair each individual with its cost and sort ascending (lowest cost first)
    ranked = sorted(zip(island, island_costs), key=lambda pair: pair[1])

    # Keep copies of the top `elitism_count` individuals unchanged
    next_pop = [ind.copy() for ind, _ in ranked[:elitism_count]]

    # Fill remaining population slots with offspring
    while len(next_pop) < len(island):
        parent_1 = select_parent(island, island_costs, tournament_size)
        parent_2 = select_parent(island, island_costs, tournament_size)

        if random.random() < crossover_prob:
            child_1, child_2 = order_one_crossover(parent_1, parent_2)
        else:
            child_1, child_2 = parent_1.copy(), parent_2.copy()

        if random.random() < mutation_prob:
            child_1 = mutation_operator(child_1)
        if random.random() < mutation_prob:
            child_2 = mutation_operator(child_2)

        next_pop.append(child_1)
        if len(next_pop) < len(island):
            next_pop.append(child_2)

    return next_pop


# Ring migration: copy best individuals from each island and replace the worst individuals in the next island
def migrate_islands(islands, all_costs, num_migrants):
    num_islands = len(islands)

    # STEP 1: Snapshot emigrants AND their costs from all islands before modifying any island
    emigrants = []
    emigrant_costs = []
    for island_idx in range(num_islands):
        ranked_indices = sorted(
            range(len(islands[island_idx])),
            key=lambda idx: all_costs[island_idx][idx],
        )
        top_indices = ranked_indices[:num_migrants]
        emigrants.append([islands[island_idx][i].copy() for i in top_indices])
        emigrant_costs.append([all_costs[island_idx][i] for i in top_indices])

    # STEP 2: Inject into the next island in the ring (0 -> 1 -> 2 -> 3 -> 0), replacing its worst slots
    for island_idx in range(num_islands):
        target_idx = (island_idx + 1) % num_islands
        worst_indices = sorted(
            range(len(islands[target_idx])),
            key=lambda idx: all_costs[target_idx][idx],
            reverse=True,
        )[:num_migrants]

        for slot, emigrant, cost in zip(
            worst_indices, emigrants[island_idx], emigrant_costs[island_idx]
        ):
            islands[target_idx][slot] = emigrant
            all_costs[target_idx][slot] = cost


# Unified runner & logger: num_islands=1 runs Baseline EA; num_islands=4 runs Novel Island Model EA
def run_ea(
    problem,
    evaluate_func,
    num_islands=1,
    island_size=100,
    num_generations=200,
    tournament_size=2,
    elitism_count=2,
    crossover_prob=0.9,
    mutation_prob=0.3,
    mutation_operator=inversion_mutation,
    migration_interval=15,
    num_migrants=1,
    seed=42,
):
    random.seed(seed)
    n_pieces = len(problem["pieces"])

    # Create islands of random piece-index permutations
    islands = [
        [random.sample(range(n_pieces), n_pieces) for _ in range(island_size)]
        for _ in range(num_islands)
    ]

    best_cost_history = []
    mean_cost_history = []
    std_cost_history = []

    global_best_solution = None
    global_best_cost = math.inf

    for gen in range(num_generations):
        # Evaluate every individual across all islands
        all_costs = [[evaluate_func(ind) for ind in island] for island in islands]

        # Track global best and log population convergence & diversity
        flat_costs = []
        for island, costs in zip(islands, all_costs):
            for ind, cost in zip(island, costs):
                flat_costs.append(cost)
                if cost < global_best_cost:
                    global_best_cost = cost
                    global_best_solution = ind.copy()

        best_cost_history.append(global_best_cost)
        mean_cost_history.append(statistics.mean(flat_costs))
        std_cost_history.append(statistics.pstdev(flat_costs))

        # Trigger ring migration on schedule (only when running multiple islands)
        if (
            num_islands > 1
            and migration_interval is not None
            and gen > 0
            and gen % migration_interval == 0
        ):
            migrate_islands(islands, all_costs, num_migrants)

        # Evolve each island independently for one generation
        for i in range(num_islands):
            islands[i] = evolve_island(
                islands[i],
                all_costs[i],
                tournament_size=tournament_size,
                elitism_count=elitism_count,
                crossover_prob=crossover_prob,
                mutation_prob=mutation_prob,
                mutation_operator=mutation_operator,
            )

    history = {
        "best_cost": best_cost_history,
        "mean_cost": mean_cost_history,
        "std_cost": std_cost_history,
    }
    return global_best_solution, global_best_cost, history

# PHASE 5: 30-TRIAL EXPERIMENT RUNNER, WELCH'S T-TEST & PLOTS
if __name__ == "__main__":
    eval_main = make_decoder(main_problem, cheapest_bar=True)
    num_trials = 30
    num_gens = 200

    base_costs, novel_costs = [], []
    base_best_hists, novel_best_hists = [], []
    base_std_hists, novel_std_hists = [], []

    for seed in range(num_trials):
        # Baseline EA (Lab ea.py defaults with elitism=1; swap to inversion_mutation/0.3/0.9/elit=2 if matching operators)
        sol_b, cost_b, hist_b = run_ea(
            main_problem, eval_main,
            num_islands=1, island_size=100, elitism_count=1,
            crossover_prob=1.0, mutation_prob=0.7, mutation_operator=swap_mutation,
            num_generations=num_gens, seed=seed,
        )
        # Novel Island Model EA (4 islands x 25 = 100 total population, identical evaluation budget)
        sol_n, cost_n, hist_n = run_ea(
            main_problem, eval_main,
            num_islands=4, island_size=25, elitism_count=1,
            crossover_prob=0.9, mutation_prob=0.3, mutation_operator=inversion_mutation,
            migration_interval=15, num_migrants=1,
            num_generations=num_gens, seed=seed,
        )

        # Verify 100% constraint feasibility on every trial's winning solution
        acts_b, _ = decode_activities(sol_b, main_problem, cheapest_bar=True)
        acts_n, _ = decode_activities(sol_n, main_problem, cheapest_bar=True)
        verify_solution(acts_b, main_problem)
        verify_solution(acts_n, main_problem)

        base_costs.append(cost_b)
        novel_costs.append(cost_n)
        base_best_hists.append(hist_b["best_cost"])
        novel_best_hists.append(hist_n["best_cost"])
        base_std_hists.append(hist_b["std_cost"])
        novel_std_hists.append(hist_n["std_cost"])
        print(f"Trial {seed + 1:2d}/{num_trials} | Baseline: {cost_b:.1f} | Novel: {cost_n:.1f}")

    # 1. Save raw 30-trial results to CSV (ready for LibreOffice Calc / Excel verification)
    with open("results_30_trials.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Seed", "Baseline_Cost", "Novel_Island_Cost"])
        for seed, b, n in zip(range(num_trials), base_costs, novel_costs):
            writer.writerow([seed, b, n])

    # 2. Summary statistics & two-tailed Welch's t-test
    t_stat, p_val = stats.ttest_ind(base_costs, novel_costs, equal_var=False)
    print("\n--- 30-TRIAL SUMMARY (395-Piece Report Instance) ---")
    print(f"Baseline -> mean={statistics.mean(base_costs):.2f}, std={statistics.stdev(base_costs):.2f}, median={statistics.median(base_costs):.2f}, min={min(base_costs):.1f}, max={max(base_costs):.1f}")
    print(f"Novel    -> mean={statistics.mean(novel_costs):.2f}, std={statistics.stdev(novel_costs):.2f}, median={statistics.median(novel_costs):.2f}, min={min(novel_costs):.1f}, max={max(novel_costs):.1f}")
    print(f"Welch's t-test -> t = {t_stat:.4f}, p = {p_val:.6e}")

    # 3. Plot 1: Mean Convergence Curve (+/- 1 SD shaded band)
    gens = np.arange(num_gens)
    b_mean, b_std = np.mean(base_best_hists, axis=0), np.std(base_best_hists, axis=0)
    n_mean, n_std = np.mean(novel_best_hists, axis=0), np.std(novel_best_hists, axis=0)

    plt.figure(figsize=(7, 4.5))
    plt.plot(gens, b_mean, label="Baseline EA (Panmictic)", color="#D9534F", linewidth=2)
    plt.fill_between(gens, b_mean - b_std, b_mean + b_std, color="#D9534F", alpha=0.15)
    plt.plot(gens, n_mean, label="Novel EA (4-Island Model)", color="#2E86C1", linewidth=2)
    plt.fill_between(gens, n_mean - n_std, n_mean + n_std, color="#2E86C1", alpha=0.15)
    plt.title("Mean Best Stock Cost vs. Generation (30 Independent Runs)")
    plt.xlabel("Generation")
    plt.ylabel("Total Stock Cost (Lower is Better)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig("convergence.png", dpi=200)
    plt.close()

    # 4. Plot 2: Side-by-Side Final Cost Boxplot
    plt.figure(figsize=(6, 4.5))
    plt.boxplot([base_costs, novel_costs], widths=0.5)
    plt.xticks([1, 2], ["Baseline EA\n(Panmictic)", "Novel EA\n(4-Island Model)"])
    plt.title("Distribution of Final Best Stock Costs (30 Independent Runs)")
    plt.ylabel("Total Stock Cost (Lower is Better)")
    plt.grid(True, axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig("boxplot.png", dpi=200)
    plt.close()

    # 5. Plot 3 (Bonus): Mean Population Diversity Curve
    plt.figure(figsize=(7, 4.5))
    plt.plot(gens, np.mean(base_std_hists, axis=0), label="Baseline EA (Panmictic)", color="#D9534F", linewidth=2)
    plt.plot(gens, np.mean(novel_std_hists, axis=0), label="Novel EA (4-Island Model)", color="#2E86C1", linewidth=2)
    plt.title("Mean Population Cost Std. Dev. vs. Generation (30 Runs)")
    plt.xlabel("Generation")
    plt.ylabel("Population Cost Std. Dev.")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig("diversity.png", dpi=200)
    plt.close()

    print("Saved results_30_trials.csv, convergence.png, boxplot.png, and diversity.png.")


#Tests only runs if this script is the main
if __name__ == "__main__":
    eval_main = make_decoder(main_problem, cheapest_bar=True)

    for seed in range(5):  # Change to range(30) for your final dataset
        sol_base, cost_base, hist_base = run_ea(
        main_problem, eval_main,
        num_islands=1, island_size=100,
        elitism_count=1,
        crossover_prob=1.0,
        mutation_prob=0.7,
        mutation_operator=swap_mutation,
        num_generations=200,
        seed=seed,
        )

        sol_novel, cost_novel, hist_novel = run_ea(
            main_problem, eval_main, num_islands=4, island_size=25,
            elitism_count=1, num_generations=200, migration_interval=15,
            num_migrants=1, seed=seed
        )
        print(f"Seed {seed:2d} | Baseline: {cost_base:.1f} | Novel: {cost_novel:.1f}")

    acts_base, _ = decode_activities(sol_base, main_problem, cheapest_bar=True)
    acts_novel, _ = decode_activities(sol_novel, main_problem, cheapest_bar=True)
    verify_solution(acts_base, main_problem)
    verify_solution(acts_novel, main_problem)

    