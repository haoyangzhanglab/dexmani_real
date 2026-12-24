import cv2
import numpy as np


class ImageViewer:
    def __init__(self, title: str):
        self.title = title
        self.closed = False
        cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)

    def show(self, image: np.ndarray) -> None:
        if not self.closed:
            cv2.imshow(self.title, image)

    def poll_key(self) -> str | None:
        if self.closed:
            return "closed"
        key = cv2.waitKey(1)
        if cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) < 1:
            self.close()
            return "closed"
        return chr(key & 0xFF).lower() if key >= 0 else None

    def close(self) -> None:
        if not self.closed:
            cv2.destroyWindow(self.title)
            self.closed = True
