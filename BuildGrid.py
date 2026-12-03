# build_grid.py
# CMPLXSYS 270 · Storm Blackouts
#
# Run this ONCE:   python build_grid.py
# It downloads SE Michigan substations and power lines from OpenStreetMap, cleans them
# up into a networkx graph, and saves it to data/se_mi_grid.graphml. After that,
# networks.py just loads the saved file, and nobody else needs to run this.
#
# Re-download from scratch:   python build_grid.py --download
#
# Extra packages needed (only for this file):  pip install geopandas requests matplotlib
#
# Why this is complicated: OpenStreetMap never says "this line connects substation A to
# substation B". It just draws lines that END inside or near substation outlines, and
# one real line is often drawn as several pieces that meet at a tower. So we:
#   1. read the substations       2. drop tiny neighborhood ones   3. read the power lines
#   4. merge duplicate substations 5. find which substation each line end touches
#   6. join pieces of the same line back together
#   7. turn that into one edge per pair of substations
#   8. keep the biggest connected piece   9. renumber nodes and save

# importing our packages
import json
import os
import re
import sys
import datetime
import itertools

import networkx as nx
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, LineString, Polygon, MultiPoint

import networks  # for clean_up(), keep_biggest_piece() and where to save the grid

# parameters (the "open decisions" from the design doc; change them here)
# (south, west, north, east): Ann Arbor to Detroit
bbox = (42.10, -83.85, 42.50, -82.90)
# keep lines at or above this voltage (the 120/230/345 kV backbone)
min_voltage_kv = 100
keep_untagged = True  # keep lines with no voltage written on them
snap_m = 150  # a line end within this many meters of a substation connects to it
merge_m = 300  # substations whose centers are this close are the same site
point_sub_m = 50  # substations drawn as a single dot get a circle this big

# a map projection in meters for SE Michigan (UTM zone 17N)
meters_crs = "EPSG:32617"
latlon_crs = "EPSG:4326"  # plain latitude/longitude, what OSM uses

# where files go
data_folder = os.path.dirname(networks.GRID_FILE)  # the data/ folder
raw_file = os.path.join(data_folder, "osm_raw_se_mi.json")  # the raw download
overpass_url = "https://overpass-api.de/api/interpreter"  # the OSM download service


# ----------------------------------------------------------------------------------------
# Downloading
# ----------------------------------------------------------------------------------------

def download_osm():
    """Ask OpenStreetMap for every substation and power line in the box, save it, return it."""
    import requests  # for talking to the internet

    s, w, n, e = bbox  # unpack the box
    box = f"({s},{w},{n},{e})"  # the format Overpass wants
    query = ("[out:json][timeout:180];\n"  # answer in JSON, allow 3 minutes
             "(\n"
             # substations (dots, outlines or groups of outlines)
             f'  nwr["power"="substation"]{box};\n'
             # overhead lines and underground cables
             f'  way["power"~"^(line|cable)$"]{box};\n'
             ");\n"
             "out geom;\n")  # include the coordinates

    print("downloading from OpenStreetMap (can take a minute)...")
    response = requests.post(
        overpass_url, data={"data": query}, timeout=300)  # send the request
    # stop with an error if the server said no (e.g. too busy)
    response.raise_for_status()
    raw = response.json()  # turn the answer into a Python dict

    # OSM changes, so record the date
    raw["downloaded_on"] = datetime.date.today().isoformat()
    raw["query"] = query  # and exactly what we asked for

    os.makedirs(data_folder, exist_ok=True)  # make data/ if it doesn't exist
    with open(raw_file, "w") as f:
        json.dump(raw, f)  # save it so we never have to download again
    print(f"saved {len(raw['elements'])} things to {raw_file}")
    return raw


# ----------------------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------------------

def read_voltage(tag):
    """
    Turn an OSM voltage tag into one number in kV, or None if there isn't one.
    OSM writes volts, sometimes several: "345000;120000" -> 345.0
    """
    if tag is None:  # no voltage written at all
        return None
    numbers = [float(x) for x in re.findall(
        r"\d+(?:\.\d+)?", str(tag))]  # every number in the tag
    if len(numbers) == 0:  # something written but no numbers in it
        return None
    kv = []  # convert each to kV
    for x in numbers:
        if x >= 1000:
            kv.append(x / 1000)  # volts -> kV
        else:
            kv.append(x)  # someone already wrote it in kV
    return max(kv)  # highest voltage wins


def is_missing(value):
    """True if value is None or NaN (pandas turns None into NaN sometimes)."""
    return value is None or pd.isna(value)


def outline_to_shape(coords):
    """Turn a list of (lon, lat) points around a substation into a shape."""
    if len(coords) >= 4 and coords[0] == coords[-1]:  # a closed outline: proper polygon
        shape = Polygon(coords)
        if not shape.is_valid:  # outline crosses itself
            shape = shape.buffer(0)  # this trick repairs it
        return shape
    # open outline: wrap a shape around the points
    return MultiPoint(coords).convex_hull


# ----------------------------------------------------------------------------------------
# Steps 1-2: substations
# ----------------------------------------------------------------------------------------

def read_substations(raw):
    """Make a table of every substation (as a shape in meters), minus neighborhood ones."""
    rows = []  # one entry per substation
    for thing in raw["elements"]:  # everything OSM sent back
        tags = thing.get("tags", {})  # its labels
        if tags.get("power") != "substation":  # only substations
            continue

        if thing["type"] == "node":  # drawn as a single dot
            shape = Point(thing["lon"], thing["lat"])
        elif thing["type"] == "way":  # drawn as an outline (most common)
            coords = [(p["lon"], p["lat"])
                      for p in thing.get("geometry", []) if p]
            if len(coords) == 0:
                continue
            shape = outline_to_shape(coords)
        elif thing["type"] == "relation":  # big site drawn as several outlines
            coords = []
            for member in thing.get("members", []):  # each outline in the group
                if member.get("role", "outer") in ("outer", ""):  # skip holes
                    coords += [(p["lon"], p["lat"])
                               for p in member.get("geometry", []) if p]
            if len(coords) == 0:
                continue
            # one shape around all of them
            shape = MultiPoint(coords).convex_hull
        else:
            continue

        rows.append({"osm_id": f"{thing['type']}/{thing['id']}",  # where it came from in OSM
                     "name": tags.get("name"),  # station name (often missing)
                     # who runs it (ITC, DTE, ...)
                     "operator": tags.get("operator"),
                     # transmission / distribution / ...
                     "substation": tags.get("substation"),
                     "voltage_kv": read_voltage(tags.get("voltage")),
                     "geometry": shape})

    subs = gpd.GeoDataFrame(rows, geometry="geometry",
                            crs=latlon_crs)  # table with shapes
    subs = subs.to_crs(meters_crs)  # switch to meters so distances make sense
    # dots (and squashed shapes)
    flat = ~subs.geom_type.isin(["Polygon", "MultiPolygon"])
    subs.loc[flat, "geometry"] = subs.loc[flat, "geometry"].buffer(
        point_sub_m)  # turn them into small circles
    print(f"step 1: found {len(subs)} substations")

    # neighborhood transformers
    minor = subs["substation"] == "minor_distribution"
    # drop them and renumber rows 0, 1, 2...
    subs = subs[~minor].reset_index(drop=True)
    print(
        f"step 2: dropped {minor.sum()} neighborhood substations, {len(subs)} left")
    return subs


# ----------------------------------------------------------------------------------------
# Step 3: power lines
# ----------------------------------------------------------------------------------------

def read_lines(raw):
    """Make a table of every power line (as a line in meters), keeping only high voltage."""
    rows = []  # one entry per line
    for thing in raw["elements"]:
        tags = thing.get("tags", {})
        # lines only
        if thing["type"] != "way" or tags.get("power") not in ("line", "cable"):
            continue
        coords = [(p["lon"], p["lat"])
                  for p in thing.get("geometry", []) if p]  # points along it
        if len(coords) < 2:  # a line needs at least 2 points
            continue
        rows.append({"osm_id": f"way/{thing['id']}",
                     "voltage_kv": read_voltage(tags.get("voltage")),
                     "geometry": LineString(coords)})

    lines = gpd.GeoDataFrame(rows, geometry="geometry",
                             crs=latlon_crs).to_crs(meters_crs)

    keep = []  # True/False for each line
    untagged = 0  # count lines with no voltage
    for kv in lines["voltage_kv"]:
        if is_missing(kv):  # no voltage written
            untagged += 1
            keep.append(keep_untagged)
        else:
            keep.append(kv >= min_voltage_kv)  # high enough voltage?

    print(
        f"step 3: {len(lines)} lines ({untagged} with no voltage), keeping {sum(keep)}")
    # only the kept lines, renumbered
    return lines[keep].reset_index(drop=True)


# ----------------------------------------------------------------------------------------
# Step 4: merge duplicate substations
# ----------------------------------------------------------------------------------------

def merge_substations(subs):
    """
    Merge substations that are really the same site: outlines overlap, or centers are
    within merge_m meters. We find groups by building a little network ("A is the same
    site as B") and taking its connected pieces.
    """
    same_site = nx.Graph()  # node = substation row number, edge = "same site"
    same_site.add_nodes_from(range(len(subs)))

    # pairs whose outlines overlap
    a, b = subs.sindex.query(subs.geometry, predicate="intersects")
    for i, j in zip(a, b):
        same_site.add_edge(int(i), int(j))

    centers = subs.geometry.centroid  # middle point of each substation
    # pairs whose centers are close
    a, b = centers.sindex.query(
        centers.buffer(merge_m), predicate="intersects")
    for i, j in zip(a, b):
        same_site.add_edge(int(i), int(j))

    rows = []  # one entry per merged site
    # each group = one real site
    for group in nx.connected_components(same_site):
        part = subs.iloc[sorted(group)]  # the rows in this group

        names = [x for x in part["name"] if not is_missing(x)]  # names we have
        operators = [x for x in part["operator"] if not is_missing(x)]
        types = [x for x in part["substation"] if not is_missing(x)]
        kvs = [x for x in part["voltage_kv"] if not is_missing(x)]

        if "transmission" in types:  # if any part is transmission, call the site transmission
            site_type = "transmission"
        elif len(types) > 0:
            site_type = types[0]
        else:
            site_type = None

        rows.append({"osm_id": ";".join(part["osm_id"]),  # keep all original ids
                     "name": names[0] if names else None,
                     "operator": operators[0] if operators else None,
                     "substation": site_type,
                     "voltage_kv": max(kvs) if kvs else None,
                     "geometry": part.geometry.union_all()})  # one combined shape

    merged = gpd.GeoDataFrame(rows, geometry="geometry", crs=subs.crs)
    print(f"step 4: merged {len(subs)} substations into {len(merged)} sites")
    return merged  # row number = substation id from here on


# ----------------------------------------------------------------------------------------
# Step 5: which substation does each line end touch?
# ----------------------------------------------------------------------------------------

def snap_line_ends(lines, subs):
    """
    For every line, figure out what its two ends touch.
    - inside or within snap_m of a substation -> that substation's number (an int)
    - otherwise it's a "junction" (usually a tower where OSM split the line), named by
      its position rounded to the meter, e.g. "J301234_4687654". Two pieces that meet
      at the same tower get the same name.
    Returns a list of (end_a, end_b, voltage) with one entry per line.
    """
    rows = []  # two rows per line: start and end
    for i, line in enumerate(lines.geometry):
        coords = list(line.coords)
        # first point
        rows.append({"line": i, "end": 0, "geometry": Point(coords[0])})
        # last point
        rows.append({"line": i, "end": 1, "geometry": Point(coords[-1])})
    ends = gpd.GeoDataFrame(rows, geometry="geometry", crs=lines.crs)

    subs_table = subs[["geometry"]].copy()  # just the shapes
    subs_table["sub_id"] = range(len(subs))  # with their numbers

    # closest substation within snap_m
    joined = gpd.sjoin_nearest(
        ends, subs_table, how="left", max_distance=snap_m)
    # if two are equally close, keep one
    joined = joined[~joined.index.duplicated(keep="first")].sort_index()

    touches = {}  # (line number, which end) -> what it touches
    snapped = 0  # how many ends hit a substation
    for line, end, point, sub_id in zip(joined["line"], joined["end"], joined.geometry, joined["sub_id"]):
        if is_missing(sub_id):  # no substation nearby: junction
            touches[(line, end)] = f"J{round(point.x)}_{round(point.y)}"
        else:
            touches[(line, end)] = int(sub_id)  # substation number
            snapped += 1

    list_lines = []  # (end_a, end_b, voltage) per line
    for i, kv in enumerate(lines["voltage_kv"]):
        list_lines.append(
            (touches[(i, 0)], touches[(i, 1)], None if is_missing(kv) else kv))

    print(
        f"step 5: {snapped} of {len(joined)} line ends touch a substation, the rest are junctions")
    return list_lines


# ----------------------------------------------------------------------------------------
# Step 6: join pieces of the same line back together
# ----------------------------------------------------------------------------------------

def stitch_lines(list_lines):
    """
    Turn line pieces into substation-to-substation connections.
    - a piece going straight from substation to substation is one connection
    - pieces joined at junctions form a cluster; every pair of substations that cluster
      touches gets connected (a T-shaped line feeding 3 stations becomes a triangle,
      which is close enough; mention it in the write-up)
    Returns a list of (substation_a, substation_b, voltage).
    """
    list_edges = []  # the answer
    junctions = nx.Graph()  # network of junctions linked by line pieces
    touches_sub = {}  # junction -> list of substations it touches
    junction_kv = {}  # junction -> voltages of pieces touching it

    for a, b, kv in list_lines:
        # ints are substations, strings are junctions
        a_is_sub = isinstance(a, int)
        b_is_sub = isinstance(b, int)

        if a_is_sub and b_is_sub:  # straight from substation to substation
            list_edges.append((a, b, kv))
            continue

        for end in (a, b):  # note each junction end and this piece's voltage
            if not isinstance(end, int):
                junctions.add_node(end)
                junction_kv.setdefault(end, []).append(kv)

        if not a_is_sub and not b_is_sub:  # junction to junction: link them
            junctions.add_edge(a, b)
        elif a_is_sub:  # substation a to junction b
            touches_sub.setdefault(b, []).append(a)
        else:  # junction a to substation b
            touches_sub.setdefault(a, []).append(b)

    # each cluster = one chopped-up line
    for cluster in nx.connected_components(junctions):
        subs_reached = set()  # substations this cluster touches
        kvs = []  # voltages in this cluster
        for j in cluster:
            subs_reached.update(touches_sub.get(j, []))
            kvs += [x for x in junction_kv.get(j, []) if x is not None]
        kv = max(kvs) if kvs else None  # the line's voltage
        # every pair it connects
        for s, t in itertools.combinations(sorted(subs_reached), 2):
            list_edges.append((s, t, kv))
        # a cluster touching 0 or 1 substations is a dead-end line, so it adds nothing

    print(
        f"step 6: {len(list_lines)} line pieces became {len(list_edges)} connections")
    return list_edges


# ----------------------------------------------------------------------------------------
# Steps 7-9: build the network, keep the biggest piece, add info, save
# ----------------------------------------------------------------------------------------

def make_network(list_nodes, list_edges):
    """
    Step 7: build the network like we did in class: add nodes, then edges, in loops.
    Repeated connections between the same pair become one edge with a "circuits" count,
    and self-loops (a line from a substation back to itself) are skipped.
    """
    our_network = nx.Graph()

    for node in list_nodes:
        our_network.add_node(node)

    loops = 0  # count self-loops
    for a, b, kv in list_edges:
        if a == b:  # line back to the same substation
            loops += 1
            continue
        if our_network.has_edge(a, b):  # already connected: one more parallel circuit
            our_network.edges[a, b]["circuits"] += 1
            old_kv = our_network.edges[a, b]["voltage_kv"]
            # keep the higher voltage
            if kv is not None and (old_kv is None or kv > old_kv):
                our_network.edges[a, b]["voltage_kv"] = kv
        else:
            our_network.add_edge(a, b, circuits=1, voltage_kv=kv)

    print(f"step 7: {our_network.number_of_nodes()} nodes, {our_network.number_of_edges()} edges "
          f"({loops} self-loops skipped)")
    return our_network


def add_node_info(G, subs):
    """
    Step 9a: give every node its location (lat/lon), name, operator, OSM id and voltage
    (the station's own voltage, or else the highest voltage of its lines).
    """
    centers = subs.geometry.centroid.to_crs(
        latlon_crs)  # middle of each substation, back in lat/lon
    for node in G.nodes:
        row = subs.iloc[node]  # this substation's info
        line_kvs = [G.edges[e]["voltage_kv"] for e in G.edges(node)
                    # voltages of its lines
                    if G.edges[e]["voltage_kv"] is not None]
        own_kv = None if is_missing(
            row["voltage_kv"]) else float(row["voltage_kv"])

        G.nodes[node]["lat"] = float(centers.iloc[node].y)
        G.nodes[node]["lon"] = float(centers.iloc[node].x)
        G.nodes[node]["name"] = None if is_missing(
            row["name"]) else row["name"]
        G.nodes[node]["operator"] = None if is_missing(
            row["operator"]) else row["operator"]
        G.nodes[node]["osm_id"] = row["osm_id"]
        G.nodes[node]["voltage_kv"] = own_kv if own_kv is not None else (
            max(line_kvs) if line_kvs else None)
    return G


def save_grid(G, path=networks.GRID_FILE):
    """Save the network as GraphML. GraphML can't store None, so leave missing info out."""
    to_save = nx.Graph()
    to_save.graph["kind"] = "real"
    for node in G.nodes:
        # skip missing info
        info = {k: v for k, v in G.nodes[node].items() if v is not None}
        to_save.add_node(node, **info)
    for edge in G.edges:
        info = {k: v for k, v in G.edges[edge].items() if v is not None}
        to_save.add_edge(edge[0], edge[1], **info)
    os.makedirs(os.path.dirname(path), exist_ok=True)  # make data/ if needed
    nx.write_graphml(to_save, path)
    print(f"saved the grid to {path}")


def build_grid(raw):
    """Run all the steps on the raw download and return the finished network."""
    subs = read_substations(raw)  # steps 1-2
    lines = read_lines(raw)  # step 3
    subs = merge_substations(subs)  # step 4
    list_lines = snap_line_ends(lines, subs)  # step 5
    list_edges = stitch_lines(list_lines)  # step 6
    list_nodes = list(range(len(subs)))  # one node per substation site
    G = make_network(list_nodes, list_edges)  # step 7
    G = networks.keep_biggest_piece(G, name="real grid")  # step 8
    G = add_node_info(G, subs)  # step 9a
    G = networks.clean_up(G, "real")  # step 9b: renumber 0..N-1
    print(
        f"done: {G.number_of_nodes()} substations, {G.number_of_edges()} lines")
    return G


# this runs when you type `python build_grid.py`
if __name__ == "__main__":
    if os.path.exists(raw_file) and "--download" not in sys.argv:  # already downloaded?
        with open(raw_file) as f:
            raw = json.load(f)  # reuse it, don't bother OpenStreetMap again
    else:
        raw = download_osm()  # first time: download

    G = build_grid(raw)  # clean it up into a network
    save_grid(G)  # save for networks.py

    networks.saved_grid = None  # make networks.py load the fresh file
    networks.compare_networks(seed=0)  # print the comparison table
    networks.draw_grid(save_as=os.path.join(
        os.path.dirname(data_folder), "figures", "real_grid_map.png"))
