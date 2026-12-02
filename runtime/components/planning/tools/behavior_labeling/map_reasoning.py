from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Optional

import numpy as np
from pyquaternion import Quaternion
from shapely.geometry import MultiPolygon, Point
from shapely.ops import unary_union

from nuscenes.map_expansion.map_api import NuScenesMap


@dataclass
class MapLocationData:
    nusc_map: NuScenesMap
    lane_tokens: set
    lane_connector_tokens: set
    connectivity: Dict
    intersection_union: object
    stopline_union: object
    ped_crossing_union: object
    road_block_to_segment: Dict[str, str]
    road_segment_intersection: Dict[str, bool]
    stop_lines: List[Dict]


class MapContextBuilder:
    def __init__(self, dataset_root: str, config: Dict):
        self.dataset_root = dataset_root
        self.config = config
        self.locations: Dict[str, MapLocationData] = {}

    def _build_location(self, location: str) -> MapLocationData:
        nusc_map = NuScenesMap(dataroot=self.dataset_root, map_name=location)
        lane_tokens = {rec["token"] for rec in nusc_map.lane}
        lane_connector_tokens = {rec["token"] for rec in nusc_map.lane_connector}
        road_segment_intersection = {
            rec["token"]: bool(rec.get("is_intersection", False))
            for rec in nusc_map.road_segment
        }
        road_block_to_segment = {
            rec["token"]: rec.get("road_segment_token", "")
            for rec in nusc_map.road_block
        }
        intersection_polygons = []
        for road_segment in nusc_map.road_segment:
            if not road_segment.get("is_intersection", False):
                continue
            polygon = nusc_map.extract_polygon(road_segment["polygon_token"])
            if polygon is not None:
                intersection_polygons.append(polygon)
        stop_lines = []
        stop_polygons = []
        for stop_line in nusc_map.stop_line:
            polygon = nusc_map.extract_polygon(stop_line["polygon_token"])
            if polygon is None:
                continue
            stop_polygons.append(polygon)
            stop_lines.append(
                {
                    "token": stop_line["token"],
                    "polygon": polygon,
                    "road_block_token": stop_line.get("road_block_token", ""),
                    "traffic_light_tokens": stop_line.get("traffic_light_tokens", []),
                    "stop_line_type": stop_line.get("stop_line_type", ""),
                }
            )
        ped_polygons = []
        for ped_crossing in nusc_map.ped_crossing:
            polygon = nusc_map.extract_polygon(ped_crossing["polygon_token"])
            if polygon is not None:
                ped_polygons.append(polygon)
        return MapLocationData(
            nusc_map=nusc_map,
            lane_tokens=lane_tokens,
            lane_connector_tokens=lane_connector_tokens,
            connectivity=nusc_map.connectivity,
            intersection_union=unary_union(intersection_polygons) if intersection_polygons else MultiPolygon(),
            stopline_union=unary_union(stop_polygons) if stop_polygons else MultiPolygon(),
            ped_crossing_union=unary_union(ped_polygons) if ped_polygons else MultiPolygon(),
            road_block_to_segment=road_block_to_segment,
            road_segment_intersection=road_segment_intersection,
            stop_lines=stop_lines,
        )

    def get_location(self, location: str) -> MapLocationData:
        if location not in self.locations:
            self.locations[location] = self._build_location(location)
        return self.locations[location]

    def lidar_to_global(self, info: Dict, points_xy: np.ndarray) -> np.ndarray:
        if points_xy.size == 0:
            return np.zeros((0, 2), dtype=np.float32)
        lidar2ego = np.eye(4)
        lidar2ego[:3, :3] = Quaternion(info["lidar2ego_rotation"]).rotation_matrix
        lidar2ego[:3, 3] = np.asarray(info["lidar2ego_translation"], dtype=np.float32)
        ego2global = np.eye(4)
        ego2global[:3, :3] = Quaternion(info["ego2global_rotation"]).rotation_matrix
        ego2global[:3, 3] = np.asarray(info["ego2global_translation"], dtype=np.float32)
        lidar2global = ego2global @ lidar2ego
        points_xyz = np.concatenate(
            [points_xy, np.zeros((len(points_xy), 1)), np.ones((len(points_xy), 1))],
            axis=1,
        )
        global_xyz = (lidar2global @ points_xyz.T).T
        return global_xyz[:, :2]

    def global_to_lidar(self, info: Dict, points_xy: np.ndarray) -> np.ndarray:
        if points_xy.size == 0:
            return np.zeros((0, 2), dtype=np.float32)
        lidar2ego = np.eye(4)
        lidar2ego[:3, :3] = Quaternion(info["lidar2ego_rotation"]).rotation_matrix
        lidar2ego[:3, 3] = np.asarray(info["lidar2ego_translation"], dtype=np.float32)
        ego2global = np.eye(4)
        ego2global[:3, :3] = Quaternion(info["ego2global_rotation"]).rotation_matrix
        ego2global[:3, 3] = np.asarray(info["ego2global_translation"], dtype=np.float32)
        global2lidar = np.linalg.inv(ego2global @ lidar2ego)
        points_xyz = np.concatenate(
            [points_xy, np.zeros((len(points_xy), 1)), np.ones((len(points_xy), 1))],
            axis=1,
        )
        local_xyz = (global2lidar @ points_xyz.T).T
        return local_xyz[:, :2]

    @lru_cache(maxsize=20000)
    def centerline_xy(self, location: str, lane_token: str) -> np.ndarray:
        loc = self.get_location(location)
        points = loc.nusc_map.discretize_lanes(
            [lane_token],
            resolution_meters=self.config["thresholds"]["path"]["centerline_resolution_m"],
        )
        centerline = np.asarray(points.get(lane_token, []), dtype=np.float32)
        if centerline.ndim == 2 and centerline.shape[1] >= 2:
            return centerline[:, :2]
        return np.zeros((0, 2), dtype=np.float32)

    def lane_distance(self, location: str, lane_token: str, point_xy: np.ndarray) -> float:
        centerline = self.centerline_xy(location, lane_token)
        if len(centerline) == 0:
            return float("inf")
        return float(np.linalg.norm(centerline - point_xy[None, :], axis=1).min())

    def nearest_lane_token(
        self, location: str, point_xy: np.ndarray, radius: Optional[float] = None
    ) -> str:
        radius = radius or self.config["thresholds"]["path"]["lane_association_radius_m"]
        loc = self.get_location(location)
        token = loc.nusc_map.get_closest_lane(
            float(point_xy[0]),
            float(point_xy[1]),
            radius=radius,
        )
        return token or ""

    def lane_sequence_features(self, location: str, global_xy: np.ndarray) -> Dict:
        loc = self.get_location(location)
        lane_tokens = []
        lane_distances = []
        for point_xy in global_xy:
            token = self.nearest_lane_token(location, point_xy)
            lane_tokens.append(token)
            lane_distances.append(self.lane_distance(location, token, point_xy) if token else float("inf"))
        deduped_tokens = []
        for token in lane_tokens:
            if token and (not deduped_tokens or deduped_tokens[-1] != token):
                deduped_tokens.append(token)
        connector_tokens = [token for token in deduped_tokens if token in loc.lane_connector_tokens]
        unique_non_empty = [token for token in deduped_tokens if token]
        transition_pairs = list(zip(unique_non_empty[:-1], unique_non_empty[1:]))
        valid_transition_pairs = []
        for current, nxt in transition_pairs:
            outgoing = set(loc.nusc_map.get_outgoing_lane_ids(current))
            incoming = set(loc.nusc_map.get_incoming_lane_ids(nxt))
            valid_transition_pairs.append(
                {
                    "from": current,
                    "to": nxt,
                    "outgoing_match": nxt in outgoing,
                    "incoming_match": current in incoming,
                }
            )
        intersection_flag = False
        if len(global_xy):
            for point_xy in global_xy:
                if (
                    not loc.intersection_union.is_empty
                    and loc.intersection_union.distance(Point(point_xy)) < 1e-6
                ):
                    intersection_flag = True
                    break
        if connector_tokens:
            intersection_flag = True
        return {
            "lane_tokens": lane_tokens,
            "deduped_lane_tokens": deduped_tokens,
            "lane_connector_tokens": connector_tokens,
            "lane_distances": lane_distances,
            "has_lane_transition": len(unique_non_empty) > 1,
            "transition_pairs": valid_transition_pairs,
            "map_available": any(bool(token) for token in lane_tokens),
            "intersection_flag": intersection_flag,
        }

    def stopline_distance(self, location: str, global_xy: np.ndarray) -> float:
        loc = self.get_location(location)
        if loc.stopline_union.is_empty or len(global_xy) == 0:
            return float("inf")
        points = [Point(xy) for xy in global_xy]
        return float(min(loc.stopline_union.distance(point) for point in points))

    def ped_crossing_distance(self, location: str, global_xy: np.ndarray) -> float:
        loc = self.get_location(location)
        if loc.ped_crossing_union.is_empty or len(global_xy) == 0:
            return float("inf")
        points = [Point(xy) for xy in global_xy]
        return float(min(loc.ped_crossing_union.distance(point) for point in points))

    def intersection_flag(self, location: str, global_xy: np.ndarray) -> bool:
        loc = self.get_location(location)
        if loc.intersection_union.is_empty:
            return False
        for point_xy in global_xy:
            if loc.intersection_union.distance(Point(point_xy)) < 1e-6:
                return True
        return False
