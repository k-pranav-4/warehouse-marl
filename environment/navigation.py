
from collections import deque
from functools import lru_cache


@lru_cache(maxsize=512)
def _distance_map(width, height, target, obstacles):

    # Calculate shortest-path distances from
    # the target to every reachable grid cell.

    distances = {}

    tx, ty = target

    if not (
        0 <= tx < width
        and 0 <= ty < height
    ):
        return distances

    if target in obstacles:
        return distances

    queue = deque([target])

    distances[target] = 0

    directions = (
        (0, -1),
        (1, 0),
        (0, 1),
        (-1, 0)
    )

    while queue:

        x, y = queue.popleft()

        current_distance = distances[(x, y)]

        for dx, dy in directions:

            nx = x + dx
            ny = y + dy

            next_position = (nx, ny)

            # Warehouse boundary
            if not (
                0 <= nx < width
                and 0 <= ny < height
            ):
                continue

            # Physical obstacle
            if next_position in obstacles:
                continue

            # Already visited
            if next_position in distances:
                continue

            distances[next_position] = (
                current_distance + 1
            )

            queue.append(next_position)

    return distances


def shortest_path_distance(
    start,
    target,
    width,
    height,
    obstacles
):

    if start == target:
        return 0

    # Immutable obstacle set for caching.
    obstacle_snapshot = frozenset(obstacles)

    distances = _distance_map(
        width,
        height,
        target,
        obstacle_snapshot
    )

    # Finite fallback for unreachable targets.
    # Avoid infinity entering the reward function.
    unreachable_distance = width * height

    return distances.get(
        start,
        unreachable_distance
    )


def clear_navigation_cache():

    _distance_map.cache_clear()


def get_navigation_cache_info():

    return _distance_map.cache_info()
