# networks.py
# CMPLXSYS 270 · Storm Blackouts: An ABM of Power Grid Failures
#
# This file gives the rest of the project every network the model runs on:
#   real_grid()                               -> the real SE Michigan grid (loaded from data/)
#   random_graph(n, m, seed)                  -> random network (Erdos-Renyi)
#   small_world_graph(n, m, p, seed)          -> small-world network (Watts-Strogatz)
#   scale_free_graph(n, m, seed)              -> scale-free network (Barabasi-Albert)
#   get_network(kind, seed)                   -> pick one by name: "real", "random",
#                                                "small_world", "scale_free"
#
# Every network that comes out of here:
#   - has no self-loops and no repeated edges
#   - is connected (one piece), so G = 1.0 before the storm hits
#   - has nodes numbered 0, 1, 2, ..., N-1
#   - has G.graph["kind"] telling you which network it is
#
# The real grid is built once from OpenStreetMap by build_grid.py and saved to
# data/se_mi_grid.graphml. This file only loads it, so you only need networkx installed.

# we always start by importing our packages
import networkx as nx
import random as rand
import math
import os

# where the saved real grid lives: a data/ folder next to this file
GRID_FILE = os.path.join(os.path.dirname(
    os.path.abspath(__file__)), "data", "se_mi_grid.graphml")

# the four network types, in the order we compare them
KINDS = ["real", "random", "small_world", "scale_free"]

# we keep the real grid here after loading it once, so we don't re-read the file every run
saved_grid = None


# ----------------------------------------------------------------------------------------
# Part 1: the real grid
# ----------------------------------------------------------------------------------------

def real_grid():
    """
    Return the real SE Michigan grid as a networkx graph.

    It gives back a COPY every time. The cascade model deletes nodes when they fail, and
    we don't want that to wreck the saved grid for the next run.
    """
    global saved_grid  # we are going to fill in the variable defined at the top

    if saved_grid is None:  # first time we're asked: load it from the file
        if not os.path.exists(GRID_FILE):  # the file isn't there yet
            raise FileNotFoundError("No saved grid yet. Run `python build_grid.py` first "
                                    "to download and clean the OpenStreetMap data.")
        # node_type=int so nodes come back as 0,1,2... not '0','1','2'
        G = nx.read_graphml(GRID_FILE, node_type=int)
        G = nx.Graph(G)  # make sure it's a plain undirected graph
        # graphml adds these bookkeeping entries, we don't need them
        G.graph.pop("node_default", None)
        G.graph.pop("edge_default", None)
        G.graph["kind"] = "real"  # label it
        saved_grid = G  # remember it for next time

    return saved_grid.copy()  # hand out a copy, keep the original safe


# ----------------------------------------------------------------------------------------
# Part 2: helper functions used by the comparison networks
# ----------------------------------------------------------------------------------------

def match_edges(G, m, seed=None):
    """
    Add or remove random edges until G has exactly m edges, without ever breaking G
    into pieces.

    Too many edges: try removing edges in a random order. If an edge was the only thing
    holding two parts together (a "bridge"), put it back.
    Too few edges: connect random pairs of nodes that aren't already connected.
    """
    n = G.number_of_nodes()  # number of nodes (this never changes here)
    if m < n - 1:  # a connected network with n nodes needs at least n-1 edges
        raise ValueError(
            f"can't have {m} edges on {n} nodes and stay connected")

    # our own random generator, so other code using rand can't mess up our seed
    our_rand = rand.Random(seed)

    # too many edges: remove some
    edges_to_try = list(G.edges)  # every edge we might remove
    our_rand.shuffle(edges_to_try)  # random order
    while G.number_of_edges() > m and len(edges_to_try) > 0:  # until we hit m (or run out of edges to try)
        edge = edges_to_try.pop()  # take the next edge
        G.remove_edge(edge[0], edge[1])  # try removing it
        # did that split the network in two?
        if not nx.has_path(G, edge[0], edge[1]):
            G.add_edge(edge[0], edge[1])  # yes, it was a bridge: put it back

    # too few edges: add some
    list_nodes = list(G.nodes)  # every node we can connect
    while G.number_of_edges() < m:  # until we hit m
        a, b = our_rand.sample(list_nodes, 2)  # two different random nodes
        if not G.has_edge(a, b):  # skip pairs that are already connected
            G.add_edge(a, b)  # new random edge

    if G.number_of_edges() != m:  # shouldn't happen, but say so if it does
        print(
            f"warning: could only get to {G.number_of_edges()} edges, wanted {m}")
    return G


def keep_biggest_piece(G, name=""):
    """Return only the largest connected piece of G, and say how many nodes were dropped."""
    biggest = max(nx.connected_components(
        G), key=len)  # the set of nodes in the biggest piece
    dropped = G.number_of_nodes() - len(biggest)  # how many nodes were left out
    if dropped > 0:  # only print when something was dropped
        print(
            f"{name}: kept {len(biggest)} of {G.number_of_nodes()} nodes ({dropped} were cut off)")
    # .copy() so it's a normal graph we can edit
    return G.subgraph(biggest).copy()


def clean_up(G, kind, seed=None):
    """
    Rebuild G the way we did in class (add nodes, then add edges, in loops), with the
    nodes renamed 0, 1, 2, ..., N-1, any self-loops dropped, and the network labeled.
    """
    old_nodes = sorted(G.nodes)  # the current node names, in order

    new_name = {}  # old name -> new number
    for i, node in enumerate(old_nodes):
        new_name[node] = i  # first node becomes 0, next becomes 1, ...

    our_network = nx.Graph()  # a fresh, empty network

    # add every node (with its info, like lat/lon on the real grid)
    for node in old_nodes:
        our_network.add_node(new_name[node], **G.nodes[node])

    for edge in G.edges:  # add every edge
        # skip self-loops (an edge from a node to itself)
        if edge[0] != edge[1]:
            our_network.add_edge(
                new_name[edge[0]], new_name[edge[1]], **G.edges[edge])

    our_network.graph["kind"] = kind  # label which network this is
    if kind != "real":  # the real grid has no seed
        # remember the seed so runs can be repeated
        our_network.graph["seed"] = seed
    return our_network


# ----------------------------------------------------------------------------------------
# Part 3: the comparison networks (same number of nodes and edges as the real grid)
# ----------------------------------------------------------------------------------------

def random_graph(n, m, seed=None):
    """
    Random network: m edges placed completely at random between n nodes.

    Sparse random networks usually come out in several pieces, so we keep the biggest
    piece. Then we add a few random edges inside it so it still has exactly m edges. It
    ends up with slightly fewer nodes than n; report that number in the write-up.
    """
    G = nx.gnm_random_graph(n, m, seed=seed)  # n nodes, exactly m random edges
    # keep the biggest connected piece
    G = keep_biggest_piece(G, name="random")
    G = match_edges(G, m, seed=seed)  # top the edges back up to m
    return clean_up(G, "random", seed)  # renumber nodes 0..N-1 and label it


def small_world_graph(n, m, p=0.1, seed=None):
    """
    Small-world network (Watts-Strogatz).

    It starts as a ring where every node connects to its k nearest neighbors, then
    rewires each edge with probability p. k has to be even, so it usually gives a few
    more edges than m. We pick the smallest even k that gives at least m edges, then
    remove extra edges (never bridges) down to exactly m.
    """
    k = 2 * math.ceil(m / n)  # smallest even k with n*k/2 >= m
    k = max(k, 2)  # a ring needs at least 2 neighbors each
    # keeps retrying until it's connected
    G = nx.connected_watts_strogatz_graph(n, k, p, tries=100, seed=seed)
    G = match_edges(G, m, seed=seed)  # trim down to exactly m edges
    return clean_up(G, "small_world", seed)  # renumber and label


def scale_free_graph(n, m, seed=None):
    """
    Scale-free network (Barabasi-Albert): new nodes prefer to connect to nodes that
    already have lots of connections, which creates hubs.

    Plain BA gives every new node the same number of edges, so it can only make about
    1x, 2x, 3x... as many edges as nodes. Power grids sit in between (around 1.3x). The
    "dual" version lets each new node add either m1 or m2 edges at random, so we can
    pick p to make the average land right on m/n.
    """
    ratio = m / n  # how many edges per node we want
    if ratio < 1:  # almost a tree: plain BA with 1 edge per node is the closest we can get
        G = nx.barabasi_albert_graph(n, 1, seed=seed)
    else:
        m1 = math.floor(ratio)  # the "fewer edges" option
        m2 = m1 + 1  # the "more edges" option
        p = m2 - ratio  # chance a new node picks m1, so the average comes out to ratio
        G = nx.dual_barabasi_albert_graph(n, m1, m2, p, seed=seed)
    # fix the last few edges so it's exactly m
    G = match_edges(G, m, seed=seed)
    return clean_up(G, "scale_free", seed)  # renumber and label


# ----------------------------------------------------------------------------------------
# Part 4: the one function model.py and experiments.py call
# ----------------------------------------------------------------------------------------

def get_network(kind, seed=None):
    """
    Get a network by name: "real", "random", "small_world" or "scale_free".

    The comparison networks automatically use the real grid's number of nodes (N) and
    edges (M), so the comparison is fair. seed only matters for the comparison networks.
    """
    if kind == "real":  # the real grid never changes
        return real_grid()

    grid = real_grid()  # need the real grid to know N and M
    n = grid.number_of_nodes()  # N
    m = grid.number_of_edges()  # M

    if kind == "random":
        return random_graph(n, m, seed=seed)
    if kind == "small_world":
        return small_world_graph(n, m, seed=seed)
    if kind == "scale_free":
        return scale_free_graph(n, m, seed=seed)

    # catches typos
    raise ValueError(f"unknown network {kind!r}, use one of {KINDS}")


# ----------------------------------------------------------------------------------------
# Part 5: checking the networks (like the prints we did on the karate club)
# ----------------------------------------------------------------------------------------

def check_network(G, name=""):
    """Print the basic numbers for one network."""
    n = G.number_of_nodes()  # number of nodes
    m = G.number_of_edges()  # number of edges
    # how many connections each node has
    degrees = [G.degree(node) for node in G.nodes]

    print(f"--- {name} ---")
    print(n, "nodes,", m, "edges")
    print("Connected:", nx.is_connected(G))
    print("Avg connections per node:", round(2 * m / n, 2))
    print("Biggest hub:", max(degrees), "connections")
    # how often your neighbors are also neighbors
    print("Clustering:", round(nx.average_clustering(G), 3))
    print("Avg path length:", round(nx.average_shortest_path_length(G), 1))


def compare_networks(seed=0):
    """Print check_network for all four networks so we can show the comparison is fair."""
    for kind in KINDS:  # real, random, small_world, scale_free
        check_network(get_network(kind, seed=seed), name=kind)


def draw_grid(G=None, save_as=None):
    """
    Draw the real grid with every substation at its real location on the map.
    If it doesn't look like a power grid (random lines jumping across the map, lots of
    separate bits), the settings in build_grid.py need tuning.
    """
    import matplotlib.pyplot as plt  # only needed for drawing

    if G is None:  # default to the real grid
        G = real_grid()

    pos = {}  # where to draw each node
    for node in G.nodes:
        pos[node] = (G.nodes[node]["lon"], G.nodes[node]
                     ["lat"])  # x = longitude, y = latitude

    plt.figure(figsize=(9, 6))  # a nice wide figure
    nx.draw(G, pos=pos, node_size=20, node_color="tomato",
            edge_color="gray", width=0.8)
    plt.title(f"SE Michigan grid from OpenStreetMap ({G.number_of_nodes()} substations, "
              f"{G.number_of_edges()} lines)")

    if save_as is not None:  # save a copy for the write-up if asked
        os.makedirs(os.path.dirname(os.path.abspath(save_as)),
                    exist_ok=True)  # make the folder if needed
        plt.savefig(save_as, dpi=200, bbox_inches="tight")
    plt.show()


# if you run `python networks.py` directly, print the comparison
if __name__ == "__main__":
    compare_networks(seed=0)
