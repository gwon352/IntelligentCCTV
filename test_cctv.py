"""Run without a real webcam, network connection, model weights or gallery."""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import cctv_opencv as app


class VideoTests(unittest.TestCase):
    def test_fit(self):
        frame, rect = app.fit_frame(np.zeros((480, 640, 3), np.uint8))
        self.assertEqual(frame.shape, (540, 960, 3))
        self.assertEqual(rect, (120, 0, 720, 540))

    def test_brightness(self):
        for n, label, direction in [(38, 'BRIGHTEN', 1), (133, 'NORMAL', 0), (221, 'DIM', -1)]:
            image, gamma, actual = app.correct_brightness(np.full((64, 64, 3), n, np.uint8), 1)
            self.assertEqual(actual, label)
            self.assertEqual(np.sign(image.mean() - n), direction)
            self.assertGreater(gamma, 0)

    def test_zoom_edges(self):
        frame = np.zeros((540, 960, 3), np.uint8)
        for box in [(0, 0, 50, 80), (740, 400, 960, 540)]:
            result, _, zoom, (x, y) = app.zoom_to_person(frame, box, (480, 270), 1)
            self.assertEqual(result.shape, frame.shape)
            self.assertTrue(0 <= x <= 960 - round(960 / zoom))
            self.assertTrue(0 <= y <= 540 - round(540 / zoom))
        self.assertEqual(app.move_manual_box((0, 0, 100, 200), (-1, -1)), (0, 0, 100, 200))

    def test_source_not_printed_on_failure(self):
        with tempfile.TemporaryDirectory() as path, contextlib.ExitStack() as stack:
            stack.enter_context(patch.dict(sys.modules, {'ultralytics': MagicMock()}))
            stack.enter_context(patch.object(app, 'open_camera', return_value=None))
            stack.enter_context(patch.object(sys, 'argv', ['cctv', '--url', 'stream-example', '--output', path]))
            buf = stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            with self.assertRaises(SystemExit) as error:
                app.main()
            self.assertNotIn('stream-example', buf.getvalue() + str(error.exception))

    def test_clip_lifecycle(self):
        # Supply two detections, then one idle frame. No actual media gets written.
        boxes = MagicMock()
        boxes.__len__.return_value = 1
        boxes.xyxy.cpu.return_value.numpy.return_value = np.array([[10, 10, 120, 100]])
        detector = MagicMock()
        detector.predict.side_effect = [[SimpleNamespace(boxes=b)] for b in (boxes, boxes, None)]
        yolo = MagicMock(return_value=detector)
        camera, writer = MagicMock(), MagicMock()
        camera.read.return_value = (True, np.zeros((120, 160, 3), dtype=np.uint8))
        writer.isOpened.return_value = True
        with tempfile.TemporaryDirectory() as path, contextlib.ExitStack() as stack:
            stack.enter_context(patch.dict(sys.modules, {'ultralytics': SimpleNamespace(YOLO=yolo)}))
            stack.enter_context(patch.object(sys, 'argv', ['cctv', '--output', path, '--record-idle', '0']))
            stack.enter_context(patch.multiple(app.cv2, **{k: MagicMock() for k in (
                'namedWindow', 'createTrackbar', 'setMouseCallback', 'imshow', 'destroyAllWindows')}))
            stack.enter_context(patch.object(app.cv2, 'waitKeyEx', side_effect=[-1, -1, ord('q')]))
            stack.enter_context(patch.object(app.cv2, 'getTrackbarPos', return_value=50))
            stack.enter_context(patch.object(app.cv2, 'VideoWriter', return_value=writer))
            stack.enter_context(patch.object(app, 'open_camera', return_value=camera))
            save = stack.enter_context(patch.object(app, 'save_image', return_value='example.jpg'))
            stack.enter_context(patch.object(app, 'plot_detection_log'))
            stack.enter_context(patch.object(app, 'render_activity_plot', return_value=None))
            app.main()
            save.assert_called_once()
            writer.write.assert_called_once()
            writer.release.assert_called_once()
            camera.release.assert_called_once()
            self.assertEqual(list(Path(path).iterdir()), [])


if __name__ == '__main__':
    unittest.main()
