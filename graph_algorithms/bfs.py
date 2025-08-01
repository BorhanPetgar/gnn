import networkx as nx
from collections import deque
from graph_utilities.graph import draw_graph

class BFS:
    """
    A class to perform Breadth-First Search (BFS) on a NetworkX graph.
    """

    def __init__(self):
        pass

    def calculate_bfs(self, graph: nx.Graph, start_node):
        """
        Performs a Breadth-First Search (BFS) on a graph starting from a given node.

        Args:
            graph (nx.Graph): The NetworkX graph to traverse.
            start_node: The node from which to start the BFS.

        Returns:
            dict: A dictionary containing:
                - 'visited_order': A list of nodes in the order they were first visited.
                                   This represents the BFS traversal order.
                - 'distances': A dictionary mapping each reachable node to its
                               distance from the start_node.
                - 'predecessors': A dictionary mapping each reachable node to its
                                  predecessor in the BFS tree, useful for path reconstruction.
        Raises:
            ValueError: If the start_node is not found in the graph.
        """
        if start_node not in graph:
            raise ValueError(f"Start node '{start_node}' not found in the graph.")

        queue = deque()
        queue.append(start_node)

        visited_nodes = {start_node}
        visited_order = [start_node]

        distances = {start_node: 0}

        predecessors = {start_node: None}

        while queue:
            current_node = queue.popleft()

            for neighbor in graph.neighbors(current_node):
                if neighbor not in visited_nodes:
                    visited_nodes.add(neighbor)
                    visited_order.append(neighbor)
                    queue.append(neighbor)
                    distances[neighbor] = distances[current_node] + 1
                    predecessors[neighbor] = current_node
        
        return {
            'visited_order': visited_order,
            'distances': distances,
            'predecessors': predecessors
        }


if __name__ == '__main__':
    G = nx.Graph()
    G.add_edges_from([('A', 'B'), ('A', 'C'), ('B', 'D'), ('B', 'E'), ('C', 'F'), ('C', 'G')])

    print("Original Graph:")
    draw_graph(G)

    bfs_solver = BFS() 

    print("\n--- BFS from node 'A' ---")
    try:
        results_A = bfs_solver.calculate_bfs(graph=G, start_node='A')
        print("Visited Order:", results_A['visited_order'])
        print("Distances:", results_A['distances'])
        print("Predecessors:", results_A['predecessors'])
    except ValueError as e:
        print(f"Error: {e}")
