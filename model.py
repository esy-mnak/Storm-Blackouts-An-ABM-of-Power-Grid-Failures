# model.py
# CMPLXSYS 270 · Storm Blackouts: An ABM of Power Grid Failures
#
# This file is the cascade model itself (the ABM). It runs one storm on one network:
#   compute_loads(G)                          -> how much flow each substation carries right now
#   initial_loads(G)                          -> the loads on the intact grid (before the storm)
#   capacities(loads, alpha)                  -> how much each substation can handle
#   pick_storm_targets(G, loads, target, storm_size, our_rand)
#                                             -> which substations the storm knocks out
#   largest_component_size(G)                 -> size of the biggest connected piece
#   simulate_cascade(graph, alpha, ...)       -> one full run, with all the details
#   run_cascade(graph, alpha, ...)            -> one full run, just the number G
#
# Agents: substations (nodes). States: working -> overloaded -> failed.
# Rules (from the proposal):
#   1. Set loads and capacities
#   2. The storm removes substations (random or most loaded)
#   3. Recompute loads
#   4. Remove overloaded substations
#   5. Repeat 3-4 until nothing new fails
#   6. Measure G = largest connected piece after / before
#
# The networks come from networks.py (get_network). Every network from there is connected,
# so G = 1.0 before the storm hits.

# we always start by importing our packages
import networkx as nx
import random as rand
import time

import networks  # for get_network() and KINDS (only used at the bottom, when testing)

# tiny tolerance for the overload check. At alpha = 0 a substation's capacity equals its load
# exactly, and rounding can make the load come out as 7.0000000001 instead of 7.0. Without
# this, that rounding noise would count as an overload.
EPS = 1e-9

# the two ways the storm can pick its targets
TARGETS = ["random", "hub"]


# ----------------------------------------------------------------------------------------
# Part 1: loads and capacities (rule 1)
# ----------------------------------------------------------------------------------------

def compute_loads(G):
    """
    Load of each substation = how many shortest routes use it (Motter & Lai).

    We pretend every pair of substations sends one unit of power to each other along the
    shortest route. A substation's load is how many of those routes go through it, start
    at it or end at it. Returns a dict: node -> load.

    normalized=False: give raw route counts. The default divides by a number that depends
        on how many nodes are left, so loads would shift during the cascade even when no
        route actually changed.
    endpoints=True: routes that start or end at a substation count too. Without this, some
        substations start with load 0 -> capacity 0 -> they fail the moment ANY route
        passes through them, no matter how big alpha is.
    """
    return nx.betweenness_centrality(G, normalized=False, endpoints=True)


def initial_loads(G):
    """The loads on the intact grid, before the storm (rule 1)."""
    return compute_loads(G)  # same measurement as during the cascade, so they compare fairly


def capacities(loads, alpha):
    """
    How much each substation can handle: capacity = (1 + alpha) x starting load.

    alpha is the spare margin: 0 = no spare room, 0.5 = 50% extra, 1 = double.
    This is set ONCE from the intact grid and never recomputed (a storm doesn't change how
    big a substation's equipment is). Returns a dict: node -> capacity.
    """
    cap = {}  # node -> capacity
    for node in loads:  # go through every substation
        cap[node] = (1 + alpha) * loads[node]  # its starting load plus the spare margin
    return cap


# ----------------------------------------------------------------------------------------
# Part 2: the storm (rule 2)
# ----------------------------------------------------------------------------------------

def pick_storm_targets(G, loads, target, storm_size, our_rand):
    """
    Choose which substations the storm knocks out.

    target="random": storm_size substations picked completely at random
    target="hub":    the storm_size substations with the highest starting load
    our_rand: our own random generator (rand.Random), so runs can be repeated with a seed
    """
    list_nodes = list(G.nodes)  # every substation the storm could hit
    n = len(list_nodes)  # how many there are

    if storm_size < 1 or storm_size >= n:  # the storm has to hit something, but not everything
        raise ValueError(f"storm_size must be between 1 and {n - 1}, got {storm_size}")

    if target == "random":
        return our_rand.sample(list_nodes, storm_size)  # storm_size different random nodes

    if target == "hub":
        # shuffle first, so if two substations have the same load, which one gets hit is
        # random (instead of always the one with the smaller number)
        our_rand.shuffle(list_nodes)
        # sort from highest load to lowest (sort keeps ties in their shuffled order)
        list_nodes.sort(key=lambda node: loads[node], reverse=True)
        return list_nodes[:storm_size]  # the first storm_size are the most loaded

    # catches typos
    raise ValueError(f"unknown target {target!r}, use one of {TARGETS}")


# ----------------------------------------------------------------------------------------
# Part 3: measuring the damage (rule 6)
# ----------------------------------------------------------------------------------------

def largest_component_size(G):
    """Number of substations in the biggest connected piece of G (0 if nothing is left)."""
    biggest = 0  # biggest piece we've seen so far
    for piece in nx.connected_components(G):  # each piece is a set of nodes
        if len(piece) > biggest:
            biggest = len(piece)
    return biggest


# ----------------------------------------------------------------------------------------
# Part 4: the cascade (rules 1-6 together)
# ----------------------------------------------------------------------------------------

def simulate_cascade(graph, alpha, target="random", storm_size=1, seed=None):
    """
    Run one storm + cascade on one network and return the details of what happened.

    Returns a dict:
      "G":        largest piece after / largest piece before (1 = no damage, near 0 = blackout)
      "rounds":   how many rounds of overload failures the cascade took
      "n_failed": how many substations failed from overload (not counting the storm hits)
      "storm":    the substations the storm hit
      "history":  one list per round of the substations that failed in that round
    """
    # our own random generator, so other code using rand can't mess up our seed
    our_rand = rand.Random(seed)

    # rule 1: loads and capacities on the intact grid
    loads = initial_loads(graph)  # normal everyday load
    cap = capacities(loads, alpha)  # what each substation can handle
    size_before = largest_component_size(graph)  # = number of nodes if graph is connected

    # work on a copy, so the cascade doesn't wreck the network for the next run
    our_network = graph.copy()

    # rule 2: the storm hits
    storm = pick_storm_targets(our_network, loads, target, storm_size, our_rand)
    our_network.remove_nodes_from(storm)

    # rules 3-5: the cascade
    history = []  # what failed in each round
    while True:  # keep going until a round where nothing fails
        new_loads = compute_loads(our_network)  # rule 3: flow reroutes around the damage

        failed = []  # rule 4: who is over capacity now?
        for node in our_network.nodes:
            if new_loads[node] > cap[node] + EPS:  # more load than it was built for
                failed.append(node)

        if len(failed) == 0:  # rule 5: nothing new failed, the cascade is over
            break

        our_network.remove_nodes_from(failed)  # every overloaded substation trips at once
        history.append(failed)  # remember this round

    # rule 6: how much of the grid is still connected?
    size_after = largest_component_size(our_network)

    n_failed = 0  # total overload failures across all rounds
    for round_failed in history:
        n_failed += len(round_failed)

    return {"G": size_after / size_before,
            "rounds": len(history),
            "n_failed": n_failed,
            "storm": storm,
            "history": history}


# ----------------------------------------------------------------------------------------
# Part 5: the one function experiments.py calls
# ----------------------------------------------------------------------------------------

def run_cascade(graph, alpha, target="random", storm_size=1, seed=None):
    """
    Run one storm + cascade and return just G (a number from 0 to 1).

    Example:
        G = networks.get_network("real")
        run_cascade(G, alpha=0.3, target="hub", storm_size=1, seed=5)
    """
    return simulate_cascade(graph, alpha, target, storm_size, seed)["G"]


# ----------------------------------------------------------------------------------------
# Part 6: checking the model (like the prints we did on the karate club)
# ----------------------------------------------------------------------------------------

def check_model(seed=0):
    """
    Run a quick hub vs random comparison on every network and time it, so we know how
    long the full experiments will take.
    """
    list_alpha = [0, 0.1, 0.2, 0.4, 0.7, 1.0]  # a few spare margins to try

    for kind in networks.KINDS:  # real, random, small_world, scale_free
        G = networks.get_network(kind, seed=seed)
        print(f"--- {kind} ({G.number_of_nodes()} nodes) ---")
        print("alpha   G (hub)   G (random)")

        start = time.time()  # start the timer
        for alpha in list_alpha:
            g_hub = run_cascade(G, alpha, target="hub", seed=seed)
            g_random = run_cascade(G, alpha, target="random", seed=seed)
            print(f"{alpha:<7} {g_hub:<9.3f} {g_random:.3f}")
        seconds = time.time() - start
        print(f"{2 * len(list_alpha)} runs took {seconds:.1f} s "
              f"({seconds / (2 * len(list_alpha)):.2f} s per run)")


# if you run `python model.py` directly, check the model on every network
if __name__ == "__main__":
    check_model(seed=0)