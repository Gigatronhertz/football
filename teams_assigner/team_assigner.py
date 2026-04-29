from sklearn.cluster import KMeans
import numpy as np
import cv2


class teamAssigner:
    def __init__(self):
        self.team_colors = {}
        self.player_team_dict = {}
        self._centers   = None
        self._team_map  = {}

    def get_player_color(self, frame, bbox):
        x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return np.array([128.0, 128.0, 128.0])

        # Mask out pitch green so we cluster kit pixels only
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        green_mask = cv2.inRange(hsv,
                                 np.array([35, 40, 40]),
                                 np.array([85, 255, 255]))
        kit_pixels = crop[green_mask == 0]

        # Fall back to full crop if almost everything was masked
        pts = kit_pixels.reshape(-1, 3) if len(kit_pixels) >= 20 else crop.reshape(-1, 3)
        if len(pts) < 4:
            return np.array([128.0, 128.0, 128.0])

        km = KMeans(n_clusters=2, random_state=42, init='k-means++', n_init=1).fit(pts)
        c0, c1 = km.cluster_centers_
        # Kit colours are more saturated than skin/crowd — pick higher channel std
        return c0 if np.std(c0) > np.std(c1) else c1

    def assign_team_color(self, frame, player_detections):
        colors = []
        for _, det in player_detections.items():
            colors.append(self.get_player_color(frame, det['bbox']))

        if len(colors) < 3:
            km = KMeans(n_clusters=2, random_state=42, n_init=10).fit(colors)
            self._centers  = km.cluster_centers_
            self._team_map = {0: 1, 1: 2}
            self.team_colors[1] = self._centers[0]
            self.team_colors[2] = self._centers[1]
            self.kmeans = km
            return

        # 3-cluster: separates team A, team B, and goalkeeper/outlier
        km3 = KMeans(n_clusters=3, random_state=42, init='k-means++', n_init=10).fit(colors)
        counts = np.bincount(km3.labels_, minlength=3)

        sorted_idx = np.argsort(counts)[::-1]
        team_idx   = sorted_idx[:2]
        outlier    = sorted_idx[2]

        t0c = km3.cluster_centers_[team_idx[0]]
        t1c = km3.cluster_centers_[team_idx[1]]
        oc  = km3.cluster_centers_[outlier]
        outlier_team = team_idx[0] if np.linalg.norm(oc - t0c) < np.linalg.norm(oc - t1c) else team_idx[1]

        self._centers  = km3.cluster_centers_
        self._team_map = {
            int(team_idx[0]): 1,
            int(team_idx[1]): 2,
            int(outlier):     1 if outlier_team == team_idx[0] else 2,
        }
        self.team_colors[1] = self._centers[team_idx[0]]
        self.team_colors[2] = self._centers[team_idx[1]]
        self.kmeans = km3

    def get_player_team(self, frame, player_bbox, player_id):
        if player_id in self.player_team_dict:
            return self.player_team_dict[player_id]

        color   = self.get_player_color(frame, player_bbox)
        d1      = np.linalg.norm(color - self.team_colors[1])
        d2      = np.linalg.norm(color - self.team_colors[2])
        team_id = 1 if d1 <= d2 else 2

        self.player_team_dict[player_id] = team_id
        return team_id
