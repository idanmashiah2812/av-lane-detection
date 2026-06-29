import cv2
import numpy as np
from scipy.linalg import block_diag


class LaneTracker:
    def __init__(self, num_lanes, process_noise_scale, measurement_noise_scale,
                 process_cov_parallel=0, process_noise_type='white'):
        self.num_lanes = num_lanes
        self.measurement_size = 4 * self.num_lanes
        self.state_size = self.measurement_size * 2
        self.control_size = 0

        self.kalman_filter = cv2.KalmanFilter(self.state_size,
                                               self.measurement_size,
                                               self.control_size)
        self.kalman_filter.transitionMatrix = np.eye(self.state_size,
                                                     dtype=np.float32)
        self.kalman_filter.measurementMatrix = np.zeros(
            (self.measurement_size, self.state_size), np.float32)
        for i in range(self.measurement_size):
            self.kalman_filter.measurementMatrix[i, i*2] = 1

        if process_noise_type == 'white':
            block = np.matrix([[0.25, 0.5],
                               [0.5, 1.]], dtype=np.float32)
            process_noise = block_diag(*([block] * self.measurement_size))
        if process_noise_type == 'identity':
            process_noise = np.eye(self.state_size, dtype=np.float32)
        self.kalman_filter.processNoiseCov = process_noise * process_noise_scale

        for i in range(0, self.measurement_size, 2):
            for j in range(1, self.num_lanes):
                self.kalman_filter.processNoiseCov[i, i+(j*8)] = process_cov_parallel
                self.kalman_filter.processNoiseCov[i+(j*8), i] = process_cov_parallel

        self.kalman_filter.measurementNoiseCov = np.eye(
            self.measurement_size, dtype=np.float32) * measurement_noise_scale

        self.kalman_filter.errorCovPre = np.eye(self.state_size)

        self.measurement = np.zeros((self.measurement_size, 1), np.float32)
        self.state = np.zeros((self.state_size, 1), np.float32)

        self.initialised = False

    def _update_time_step(self, dt):
        for i in range(0, self.state_size, 2):
            self.kalman_filter.transitionMatrix[i, i+1] = dt

    def _initialise_state(self, lanes):
        for lane, i in zip(lanes, range(0, self.state_size, 8)):
            self.state[i:i+8:2, 0] = lane
        self.kalman_filter.statePost = self.state
        self.initialised = True

    def update(self, lanes):
        if self.initialised:
            for lane, i in zip(lanes, range(0, self.measurement_size, 4)):
                if lane is not None:
                    self.measurement[i:i+4, 0] = lane
            self.kalman_filter.correct(self.measurement)
        else:
            if lanes.count(None) == 0:
                self._initialise_state(lanes)

    def predict(self, dt):
        if self.initialised:
            self._update_time_step(dt)
            state = self.kalman_filter.predict()
            lanes = []
            for i in range(0, len(state), 8):
                lanes.append((state[i].item(), state[i+2].item(),
                              state[i+4].item(), state[i+6].item()))
            return lanes
        else:
            return None
