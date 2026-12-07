"""Calibrated pinhole replay of a static textured room, using recorded camera poses."""

import numpy as np


WIDTH, HEIGHT = 192, 108
FOCAL_PX = 138.0
CENTER = np.array([(WIDTH - 1) / 2, (HEIGHT - 1) / 2])
ROOM_MIN = np.array([-13.0, -13.0, 0.0])
ROOM_MAX = np.array([13.0, 13.0, 3.0])


def rays(pixels: np.ndarray) -> np.ndarray:
    offsets = (pixels - CENTER) / FOCAL_PX
    return np.column_stack((np.ones(len(pixels)), -offsets))


_grid_v, _grid_u = np.indices((HEIGHT, WIDTH))
_pixel_centers = np.column_stack((_grid_u.ravel(), _grid_v.ravel()))
_subpixel = np.array([[-0.25, -0.25], [-0.25, 0.25], [0.25, -0.25], [0.25, 0.25]])
RENDER_RAYS = rays((_pixel_centers[:, None] + _subpixel).reshape(-1, 2))


def intersect_room(position: np.ndarray, directions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    bound = np.where(directions > 0, ROOM_MAX, ROOM_MIN)
    distances = np.full(directions.shape, np.inf)
    np.divide(bound - position[..., None, :], directions, out=distances, where=np.abs(directions) > 1e-9)
    wall = distances.argmin(axis=-1)
    depth = distances.min(axis=-1)
    return depth, wall


def visible_points(position: np.ndarray, orientation: np.ndarray) -> np.ndarray:
    """Return 63 visible static points in each current camera frame, given its depth."""
    u, v = np.meshgrid(np.linspace(20, WIDTH - 21, 9), np.linspace(16, HEIGHT - 17, 7))
    directions = rays(np.column_stack((u.ravel(), v.ravel())))
    world_rays = np.einsum("sij,pj->spi", orientation, directions)
    depth, _ = intersect_room(position, world_rays)
    if np.any(depth <= 0) or not np.isfinite(depth).all():
        raise ValueError("The camera must stay inside the calibrated room")
    return directions * depth[..., None]


def _room_intensity(position: np.ndarray, world_rays: np.ndarray) -> np.ndarray:
    depth, wall = intersect_room(position, world_rays)
    hit = position[..., None, :] + world_rays * depth[..., None]
    x, y, z = np.moveaxis(hit, -1, 0)
    u = np.where(wall == 0, y, x)
    v = np.where(wall == 2, y, z)
    tile_width = np.where(wall == 2, 0.24, 0.80)
    a = np.sin(2 * np.pi * u / tile_width)
    b = np.sin(2 * np.pi * v / tile_width)
    return 0.50 + 0.32 * np.tanh(2 * a) * np.tanh(2 * b) + 0.09 * a


def render_subframes(position: np.ndarray, orientation: np.ndarray) -> np.ndarray:
    """Render linear grayscale images with one camera pose per subframe."""
    world_rays = np.einsum("sij,pj->spi", orientation, RENDER_RAYS)
    color = _room_intensity(position, world_rays)
    return color.reshape(-1, HEIGHT, WIDTH, len(_subpixel)).mean(axis=-1).astype(np.float32)


def render_rolling_subframes(position: np.ndarray, orientation: np.ndarray) -> np.ndarray:
    """Render linear grayscale images with a distinct camera pose for each row."""
    row_rays = RENDER_RAYS.reshape(HEIGHT, WIDTH * len(_subpixel), 3)
    world_rays = np.einsum("srij,rpj->srpi", orientation, row_rays)
    color = _room_intensity(position, world_rays)
    return color.reshape(-1, HEIGHT, WIDTH, len(_subpixel)).mean(axis=-1).astype(np.float32)
