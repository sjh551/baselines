"""Offline shortest-hop routing on the active affine communication graph."""
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class FollowerRoute:
    follower: int
    leader: int
    path: tuple[int, ...]


def follower_routes(count, leaders, edges):
    neighbors = [set() for _ in range(count)]
    for a, b in edges:
        neighbors[a].add(b)
        neighbors[b].add(a)

    # One BFS per leader gives deterministic shortest paths. Paths are stored
    # in packet order (follower first), including all relay nodes.
    paths = []
    for leader in range(leaders):
        path = {leader: (leader,)}
        pending = deque([leader])
        while pending:
            parent = pending.popleft()
            for node in sorted(neighbors[parent]):
                if node not in path:
                    path[node] = (node, *path[parent])
                    pending.append(node)
        paths.append(path)

    routes = []
    for follower in range(leaders, count):
        candidates = [(len(path[follower]), leader, path[follower])
                      for leader, path in enumerate(paths) if follower in path]
        if not candidates:
            raise ValueError(f"Follower {follower} has no route to a leader.")
        _, leader, path = min(candidates)
        routes.append(FollowerRoute(follower, leader, path))
    return tuple(routes)
