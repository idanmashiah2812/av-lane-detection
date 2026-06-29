from __future__ import division

import cv2
import numpy as np


class LaneDetector:
    def __init__(self, road_horizon, use_probabilistic_hough=True):
        self.use_probabilistic_hough = use_probabilistic_hough
        self.hough_vote_threshold = 50
        self.min_line_angle = 0.3
        self.road_horizon = road_horizon

    @staticmethod
    def _run_standard_hough(image, vote_threshold):
        lines = cv2.HoughLines(image, 1, np.pi/180, vote_threshold)
        points = [[]]
        for hough_line in lines:
            for rho, theta in hough_line:
                cos_theta = np.cos(theta)
                sin_theta = np.sin(theta)
                x0 = cos_theta * rho
                y0 = sin_theta * rho
                x1 = int(x0 + 1000 * (-sin_theta))
                y1 = int(y0 + 1000 * cos_theta)
                x2 = int(x0 - 1000 * (-sin_theta))
                y2 = int(y0 - 1000 * cos_theta)
                points[0].append((x1, y1, x2, y2))
        return points

    @staticmethod
    def _distance_from_center(x1, y1, x2, y2, width):
        if x2 == x1:
            return (width * 0.5) - x1
        slope = (y2 - y1) / (x2 - x1)
        intercept = y1 - slope * x1
        bottom_cross = -intercept / slope
        return (width * 0.5) - bottom_cross

    def _extend_line_to_edges(self, x1, y1, x2, y2, frame_height):
        if x1 == x2:
            if y1 < y2:
                y1 = self.road_horizon
                y2 = frame_height
                return x1, y1, x2, y2
            else:
                y2 = self.road_horizon
                y1 = frame_height
                return x1, y1, x2, y2
        if y1 < y2:
            slope = (y1 - y2) / (x1 - x2)
            x1 = ((self.road_horizon - y1) / slope) + x1
            y1 = self.road_horizon
            x2 = ((frame_height - y2) / slope) + x2
            y2 = frame_height
        else:
            slope = (y2 - y1) / (x2 - x1)
            x2 = ((self.road_horizon - y2) / slope) + x2
            y2 = self.road_horizon
            x1 = ((frame_height - y1) / slope) + x1
            y1 = frame_height
        return x1, y1, x2, y2

    def detect(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        frame_height = frame.shape[0]
        frame_width = frame.shape[1]
        roi = gray[self.road_horizon:frame_height, 0:frame_width]
        blurred = cv2.medianBlur(roi, 5)
        edges = cv2.Canny(blurred, 60, 120)

        if self.use_probabilistic_hough:
            lines = cv2.HoughLinesP(edges, 1, np.pi/180,
                                    self.hough_vote_threshold,
                                    minLineLength=30, maxLineGap=100)
        else:
            lines = self._run_standard_hough(edges, self.hough_vote_threshold)

        if lines is not None:
            lines = lines + np.array([0, self.road_horizon,
                                      0, self.road_horizon]).reshape((1, 1, 4))
            left_boundary = None
            right_boundary = None
            for line_group in lines:
                for x1, y1, x2, y2 in line_group:
                    angle = np.abs(np.arctan2((y2 - y1), (x2 - x1)))
                    if angle > self.min_line_angle:
                        distance = self._distance_from_center(x1, y1, x2, y2,
                                                               frame.shape[1])
                        if left_boundary is None and distance < 0:
                            left_boundary = (x1, y1, x2, y2)
                            left_distance = distance
                        elif right_boundary is None and distance > 0:
                            right_boundary = (x1, y1, x2, y2)
                            right_distance = distance
                        elif left_boundary is not None and 0 > distance > left_distance:
                            left_boundary = (x1, y1, x2, y2)
                            left_distance = distance
                        elif right_boundary is not None and 0 < distance < right_distance:
                            right_boundary = (x1, y1, x2, y2)
                            right_distance = distance
            if left_boundary is not None:
                left_boundary = self._extend_line_to_edges(left_boundary[0],
                                                           left_boundary[1],
                                                           left_boundary[2],
                                                           left_boundary[3],
                                                           frame.shape[0])
            if right_boundary is not None:
                right_boundary = self._extend_line_to_edges(right_boundary[0],
                                                            right_boundary[1],
                                                            right_boundary[2],
                                                            right_boundary[3],
                                                            frame.shape[0])

            return [left_boundary, right_boundary]
