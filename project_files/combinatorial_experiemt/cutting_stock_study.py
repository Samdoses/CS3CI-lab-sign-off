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

#PHASE 4: ISLAND
#Tournament selection
FUNCTION select_parent(island, island_costs, tournament_size):
    Pick `tournament_size` random indices from 0 .. len(island) - 1
    Find the index among those picks with the MINIMUM value in `island_costs`
    RETURN island[best_index]

#Single island evlution
FUNCTION evolve_island(island, island_costs, params):
    1. Pair each individual with its cost and sort ascending (lowest cost first).
    2. Initialize `next_pop` with DEEP COPIES of the top `elitism_count` individuals.
    3. WHILE len(next_pop) < len(island):
           parent_1 = select_parent(island, island_costs, tournament_size)
           parent_2 = select_parent(island, island_costs, tournament_size)

           IF random() < crossover_prob:
               child_1, child_2 = order_one_crossover(parent_1, parent_2)
           ELSE:
               child_1, child_2 = copy(parent_1), copy(parent_2)

           IF random() < mutation_prob:
               child_1 = mutation_operator(child_1)
           IF random() < mutation_prob:
               child_2 = mutation_operator(child_2)

           Append child_1 to next_pop
           IF len(next_pop) < len(island):
               Append child_2 to next_pop

    RETURN next_pop

#Migration
FUNCTION migrate_islands(islands, all_costs, num_migrants):
    # STEP 1: Snapshot emigrants from ALL islands BEFORE modifying any island
    emigrants = empty list
    FOR each island_idx from 0 to num_islands - 1:
        Sort individuals in islands[island_idx] by all_costs[island_idx] ascending
        Save DEEP COPIES of the best `num_migrants` individuals into emigrants[island_idx]

    # STEP 2: Inject into the next island in the ring, replacing its WORST individuals
    FOR each island_idx from 0 to num_islands - 1:
        target_idx = (island_idx + 1) MOD num_islands
        Find indices of the `num_migrants` HIGHEST-cost (worst) individuals in islands[target_idx]
        Replace those worst slots in islands[target_idx] with emigrants[island_idx]
    
#Unified Runner + Logger
FUNCTION run_ea(problem, evaluate_func, num_islands, island_size, num_generations,
                migration_interval, num_migrants, seed, ...):
    1. Seed Python's random generator with `seed` (crucial for reproducible 30-trial runs).
    2. n_pieces = len(problem["pieces"])
    3. Create `islands`: a list of `num_islands` sub-lists, each containing `island_size`
       random permutations of range(n_pieces).
    4. Create history lists: `best_cost_history`, `mean_cost_history`, `std_cost_history`.
    5. Track `global_best_solution = None` and `global_best_cost = infinity`.

    6. FOR gen from 0 to num_generations - 1:
           # Evaluate every individual across all islands
           all_costs = [[evaluate_func(ind) for ind in island] for island in islands]

           # Flatten all costs to log global convergence & diversity
           flat_costs = all costs across all islands combined
           Update global_best_solution and global_best_cost if a lower cost is found
           Append global_best_cost to best_cost_history
           Append mean(flat_costs) to mean_cost_history
           Append std(flat_costs) to std_cost_history   # <-- Direct diversity proxy!

           # Trigger migration on schedule (only when num_islands > 1)
           IF num_islands > 1 AND migration_interval is not None
              AND gen > 0 AND gen % migration_interval == 0:
               migrate_islands(islands, all_costs, num_migrants)

           # Evolve every island independently for 1 generation
           FOR i from 0 to num_islands - 1:
               islands[i] = evolve_island(islands[i], all_costs[i], params)

    7. RETURN global_best_solution, global_best_cost, history_dict


#Tests only runs if this script is the main
if __name__ == "__main__":
    for name, prob in [("Test 1", test_problems[0]), ("Test 2", test_problems[1]), ("Main 395", main_problem)]:
        identity_chrom = list(range(len(prob["pieces"])))
        eval_fn = make_decoder(prob, cheapest_bar=True)
        fast_cost = eval_fn(identity_chrom)
        acts, full_cost = decode_activities(identity_chrom, prob, cheapest_bar=True)
        verify_solution(acts, prob)
        assert abs(fast_cost - full_cost) < 1e-9
        print(f"{name}: cost={fast_cost:.1f}, bars={len(acts)}, valid=True")