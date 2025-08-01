import networkx as nx
import matplotlib.pyplot as plt


def draw_graph(G: nx.Graph):
    pos = nx.spring_layout(G)
    nx.draw(G, pos, with_labels=True, node_color='skyblue', node_size=700, edge_color='gray')
    # Or, for more control:
    # nx.draw_networkx_nodes(G, pos, node_color='skyblue', node_size=700)
    # nx.draw_networkx_edges(G, pos, edge_color='gray')
    # nx.draw_networkx_labels(G, pos)
    plt.show()