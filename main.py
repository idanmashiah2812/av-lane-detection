import cv2

import track
import detect
import argparse


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", required=True, type=str, help="Video path")
    return parser.parse_args()


def main(video_path):
    video_capture = cv2.VideoCapture(video_path)

    tick_count = 0

    lane_tracker = track.LaneTracker(2, 0.1, 500)
    lane_detector = detect.LaneDetector(180)
    while video_capture.isOpened():
        previous_tick_count = tick_count
        tick_count = cv2.getTickCount()
        delta_time = (tick_count - previous_tick_count) / cv2.getTickFrequency()

        _, frame = video_capture.read()
        if frame is None:
            break

        predicted = lane_tracker.predict(delta_time)

        lanes = lane_detector.detect(frame)

        if predicted is not None:
            cv2.line(frame,
                     (int(predicted[0][0]), int(predicted[0][1])),
                     (int(predicted[0][2]), int(predicted[0][3])),
                     (0, 0, 255), 5)
            cv2.line(frame,
                     (int(predicted[1][0]), int(predicted[1][1])),
                     (int(predicted[1][2]), int(predicted[1][3])),
                     (0, 0, 255), 5)

        if lanes is not None:
            lane_tracker.update(lanes)

        cv2.imshow('', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break


if __name__ == "__main__":
    args = parse_args()
    main(args.path)
