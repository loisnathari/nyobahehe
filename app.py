"""
Graph Theory in Social Networks - Streamlit app
Run with:  streamlit run app.py
"""

import random

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import streamlit as st
from networkx.algorithms import community

st.set_page_config(
    page_title="Graph Theory in Social Networks",
    page_icon="🕸️",
    layout="wide",
)

# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------


@st.cache_data
def build_graph(kind: str, n: int, p: float, k: int, m: int, seed: int) -> nx.Graph:
    """Create a social network of the chosen type."""
    if kind == "Zachary's Karate Club (real data)":
        return nx.karate_club_graph()
    if kind == "Random (Erdős–Rényi)":
        return nx.erdos_renyi_graph(n, p, seed=seed)
    if kind == "Small-world (Watts–Strogatz)":
        return nx.watts_strogatz_graph(n, k, p, seed=seed)
    # Scale-free
    return nx.barabasi_albert_graph(n, m, seed=seed)


def get_layout(G: nx.Graph, seed: int):
    return nx.spring_layout(G, seed=seed)


def draw_graph(G, pos, node_colors="#4C78A8", node_sizes=300, edge_highlight=None,
               title="", show_labels=True, cmap=None):
    fig, ax = plt.subplots(figsize=(7, 5.5))
    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.35, width=1)
    if edge_highlight:
        nx.draw_networkx_edges(G, pos, edgelist=edge_highlight, ax=ax,
                               edge_color="#E45756", width=3)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors,
                           node_size=node_sizes, cmap=cmap, edgecolors="white")
    if show_labels:
        nx.draw_networkx_labels(G, pos, ax=ax, font_size=8)
    ax.set_title(title)
    ax.axis("off")
    fig.tight_layout()
    return fig


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


def scale(values, low=150, high=1200):
    """Scale a dict of values to node sizes."""
    vals = list(values.values())
    lo, hi = min(vals), max(vals)
    if hi == lo:
        return [(low + high) / 2] * len(vals)
    return [low + (v - lo) / (hi - lo) * (high - low) for v in vals]


def independent_cascade(G, seeds, prob, rng):
    """Simulate information spread. Returns {node: step_when_activated}."""
    activated = {s: 0 for s in seeds}
    newly = set(seeds)
    step = 0
    while newly:
        step += 1
        nxt = set()
        for u in newly:
            for v in G.neighbors(u):
                if v not in activated and rng.random() < prob:
                    nxt.add(v)
        for v in nxt:
            activated[v] = step
        newly = nxt
    return activated


# ----------------------------------------------------------------------------
# Sidebar: build the network
# ----------------------------------------------------------------------------

st.sidebar.title("🕸️ Network settings")
kind = st.sidebar.selectbox(
    "Type of social network",
    [
        "Zachary's Karate Club (real data)",
        "Random (Erdős–Rényi)",
        "Small-world (Watts–Strogatz)",
        "Scale-free (Barabási–Albert)",
    ],
)

n, p, k, m = 34, 0.1, 4, 2
if kind != "Zachary's Karate Club (real data)":
    n = st.sidebar.slider("Number of people (nodes)", 10, 150, 40)
    if kind == "Random (Erdős–Rényi)":
        p = st.sidebar.slider("Friendship probability", 0.01, 0.5, 0.08, 0.01)
    elif kind == "Small-world (Watts–Strogatz)":
        k = st.sidebar.slider("Friends each person starts with", 2, 10, 4, 2)
        p = st.sidebar.slider("Rewiring probability", 0.0, 1.0, 0.1, 0.05)
    else:
        m = st.sidebar.slider("New links per newcomer", 1, 6, 2)

seed = st.sidebar.number_input("Random seed", 0, 9999, 42)

G = build_graph(kind, n, p, k, m, int(seed))
pos = get_layout(G, int(seed))
labels_on = G.number_of_nodes() <= 50

st.sidebar.markdown("---")
st.sidebar.caption("Change the settings and every tab updates.")

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------

st.title("Graph Theory Applications in Social Networks")
st.write(
    "In graph theory, a **social network** is a graph: people are **nodes** "
    "(vertices) and relationships such as friendships or follows are **edges**. "
    "Explore what graph theory can tell us about them."
)

tabs = st.tabs([
    "📘 Overview",
    "⭐ Influencers",
    "👥 Communities",
    "🔗 Six degrees",
    "🤝 Friend suggestions",
    "📣 Information spread",
])

# ----------------------------------------------------------------------------
# Tab 1: Overview
# ----------------------------------------------------------------------------
with tabs[0]:
    col1, col2 = st.columns([3, 2])
    with col1:
        show(draw_graph(G, pos, title=f"{kind}", show_labels=labels_on))
    with col2:
        st.subheader("Network statistics")
        components = list(nx.connected_components(G))
        largest = G.subgraph(max(components, key=len))
        c1, c2 = st.columns(2)
        c1.metric("People (nodes)", G.number_of_nodes())
        c2.metric("Friendships (edges)", G.number_of_edges())
        c1.metric("Density", f"{nx.density(G):.3f}")
        c2.metric("Avg. clustering", f"{nx.average_clustering(G):.3f}")
        c1.metric("Components", len(components))
        c2.metric("Avg. path length", f"{nx.average_shortest_path_length(largest):.2f}"
                  if len(largest) > 1 else "n/a")

        degrees = [d for _, d in G.degree()]
        fig, ax = plt.subplots(figsize=(5, 2.8))
        ax.hist(degrees, bins=range(0, max(degrees) + 2), color="#4C78A8", edgecolor="white")
        ax.set_xlabel("Degree (number of friends)")
        ax.set_ylabel("People")
        ax.set_title("Degree distribution")
        fig.tight_layout()
        show(fig)

    with st.expander("Key concepts"):
        st.markdown(
            """
- **Degree**: how many connections a person has.
- **Density**: share of all possible friendships that actually exist.
- **Clustering coefficient**: how likely two of your friends are also friends.
- **Path length**: number of steps between two people. Small averages give the *small-world* effect.
- **Scale-free networks**: a few hubs have huge numbers of links (like celebrities).
- **Component**: a group of people who can all reach each other.
            """
        )

# ----------------------------------------------------------------------------
# Tab 2: Centrality
# ----------------------------------------------------------------------------
with tabs[1]:
    st.subheader("Who is the most important person?")
    st.write("Centrality measures rank nodes by different ideas of 'importance'.")

    measure = st.radio(
        "Centrality measure",
        ["Degree", "Betweenness", "Closeness", "PageRank"],
        horizontal=True,
    )
    explain = {
        "Degree": "Most direct connections. Good for finding popular people.",
        "Betweenness": "Lies on many shortest paths. These people are bridges/brokers between groups.",
        "Closeness": "Closest on average to everyone else. Can reach the network fastest.",
        "PageRank": "Connected to other important people (used originally by Google).",
    }
    st.caption(explain[measure])

    funcs = {
        "Degree": nx.degree_centrality,
        "Betweenness": nx.betweenness_centrality,
        "Closeness": nx.closeness_centrality,
        "PageRank": nx.pagerank,
    }
    scores = funcs[measure](G)

    col1, col2 = st.columns([3, 2])
    with col1:
        colors = [scores[v] for v in G.nodes()]
        show(draw_graph(G, pos, node_colors=colors, node_sizes=scale(scores),
                        title=f"Node size/color = {measure} centrality",
                        show_labels=labels_on, cmap=plt.cm.YlOrRd))
    with col2:
        top = (pd.Series(scores, name=measure).sort_values(ascending=False)
               .head(10).rename_axis("Node").reset_index())
        st.write("**Top 10**")
        st.dataframe(top, use_container_width=True, hide_index=True)

# ----------------------------------------------------------------------------
# Tab 3: Communities
# ----------------------------------------------------------------------------
with tabs[2]:
    st.subheader("Community detection")
    st.write(
        "Communities are groups with many links inside and few links between them, "
        "like friend circles, classes or fan groups. This uses greedy modularity maximization."
    )
    comms = list(community.greedy_modularity_communities(G))
    modularity = community.modularity(G, comms)

    node_comm = {node: i for i, c in enumerate(comms) for node in c}
    colors = [node_comm[v] for v in G.nodes()]

    col1, col2 = st.columns([3, 2])
    with col1:
        show(draw_graph(G, pos, node_colors=colors, cmap=plt.cm.tab20,
                        title=f"{len(comms)} communities found", show_labels=labels_on))
    with col2:
        st.metric("Communities", len(comms))
        st.metric("Modularity", f"{modularity:.3f}",
                  help="Closer to 1 means stronger community structure. Above ~0.3 is notable.")
        for i, c in enumerate(sorted(comms, key=len, reverse=True)):
            st.write(f"**Group {i + 1}** ({len(c)} people): {sorted(c)}")

# ----------------------------------------------------------------------------
# Tab 4: Six degrees
# ----------------------------------------------------------------------------
with tabs[3]:
    st.subheader("Six degrees of separation")
    st.write("Find the shortest chain of friends connecting two people (BFS shortest path).")

    nodes = sorted(G.nodes())
    c1, c2 = st.columns(2)
    source = c1.selectbox("From", nodes, index=0)
    target = c2.selectbox("To", nodes, index=len(nodes) - 1)

    col1, col2 = st.columns([3, 2])
    if source == target:
        col1.info("Choose two different people.")
    elif not nx.has_path(G, source, target):
        col1.warning("These two people are in different components, so no path exists.")
    else:
        path = nx.shortest_path(G, source, target)
        edges = list(zip(path[:-1], path[1:]))
        colors = ["#E45756" if v in path else "#9ecae9" for v in G.nodes()]
        with col1:
            show(draw_graph(G, pos, node_colors=colors, edge_highlight=edges,
                            title=f"Shortest path: {len(path) - 1} steps",
                            show_labels=labels_on))
        with col2:
            st.metric("Degrees of separation", len(path) - 1)
            st.write("**Chain:** " + " → ".join(map(str, path)))
            largest = G.subgraph(max(nx.connected_components(G), key=len))
            st.write(f"Network diameter (longest shortest path): **{nx.diameter(largest)}**")

# ----------------------------------------------------------------------------
# Tab 5: Link prediction
# ----------------------------------------------------------------------------
with tabs[4]:
    st.subheader("'People you may know' (link prediction)")
    st.write(
        "Platforms suggest friends by looking at the graph structure. "
        "Two people with many **mutual friends** are likely to connect."
    )
    person = st.selectbox("Suggest friends for", nodes, key="lp_person")
    method = st.radio("Scoring method",
                      ["Common neighbors", "Jaccard coefficient", "Adamic–Adar"],
                      horizontal=True)

    candidates = [(person, v) for v in G.nodes() if v != person and not G.has_edge(person, v)]
    if method == "Common neighbors":
        preds = [(u, v, len(list(nx.common_neighbors(G, u, v)))) for u, v in candidates]
    elif method == "Jaccard coefficient":
        preds = list(nx.jaccard_coefficient(G, candidates))
    else:
        preds = list(nx.adamic_adar_index(G, candidates))

    df = pd.DataFrame(preds, columns=["From", "Suggested", "Score"])
    df["Mutual friends"] = df.apply(
        lambda r: len(list(nx.common_neighbors(G, r["From"], r["Suggested"]))), axis=1)
    df = df.sort_values("Score", ascending=False).head(5)

    col1, col2 = st.columns([3, 2])
    with col1:
        top_ids = set(df["Suggested"])
        colors = ["#E45756" if v == person else "#54A24B" if v in top_ids else "#9ecae9"
                  for v in G.nodes()]
        show(draw_graph(G, pos, node_colors=colors,
                        title="Red = person, green = top suggestions", show_labels=labels_on))
    with col2:
        st.dataframe(df[["Suggested", "Score", "Mutual friends"]],
                     use_container_width=True, hide_index=True)
        st.caption("Adamic–Adar gives more weight to rare shared friends than to hubs.")

# ----------------------------------------------------------------------------
# Tab 6: Information spread
# ----------------------------------------------------------------------------
with tabs[5]:
    st.subheader("How news, trends and viruses spread")
    st.write(
        "Independent cascade model: each newly 'infected' person gets one chance to "
        "pass the message to each friend with a given probability."
    )
    c1, c2, c3 = st.columns(3)
    n_seeds = c1.slider("Initial spreaders", 1, 10, 2)
    prob = c2.slider("Share probability", 0.05, 1.0, 0.25, 0.05)
    strategy = c3.radio("Choose spreaders by", ["Highest degree", "Random"])

    rng = random.Random(int(seed))
    if strategy == "Highest degree":
        seeds = [v for v, _ in sorted(G.degree(), key=lambda x: x[1], reverse=True)[:n_seeds]]
    else:
        seeds = rng.sample(list(G.nodes()), min(n_seeds, G.number_of_nodes()))

    result = independent_cascade(G, seeds, prob, rng)
    colors = [result.get(v, -1) for v in G.nodes()]

    col1, col2 = st.columns([3, 2])
    with col1:
        show(draw_graph(G, pos, node_colors=colors, cmap=plt.cm.viridis_r,
                        title="Color = step when the person received the message "
                              "(dark = early, grey-ish = unreached)",
                        show_labels=labels_on))
    with col2:
        reached = len(result)
        st.metric("People reached", f"{reached} / {G.number_of_nodes()}")
        st.metric("Steps to finish", max(result.values()))
        st.write(f"**Spreaders:** {seeds}")

    st.markdown("**Which strategy reaches more people?** (average of 100 simulations)")
    if st.button("Compare strategies"):
        sims = 100
        deg_seeds = [v for v, _ in sorted(G.degree(), key=lambda x: x[1], reverse=True)[:n_seeds]]
        deg_avg = sum(len(independent_cascade(G, deg_seeds, prob, rng)) for _ in range(sims)) / sims
        rnd_avg = sum(
            len(independent_cascade(G, rng.sample(list(G.nodes()), min(n_seeds, G.number_of_nodes())),
                                    prob, rng))
            for _ in range(sims)) / sims
        st.bar_chart(pd.DataFrame({"Average people reached": [deg_avg, rnd_avg]},
                                  index=["Highest degree", "Random"]))
        st.caption("Targeting hubs usually wins in scale-free networks. This is why "
                   "influencer marketing works, and why hubs matter for stopping misinformation.")

st.markdown("---")
st.caption("Built with Streamlit, NetworkX and Matplotlib.")
