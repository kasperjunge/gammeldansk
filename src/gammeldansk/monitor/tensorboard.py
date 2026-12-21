"""TensorBoard board: writes event files directly, only the agreed charts.

Charts:
- validation loss/<overall|genre>: one multi-line chart (custom_scalars);
- training/loss, training/learning rate;
- progress/percent done, progress/tokens per second;
- provider/current: a numeric code, with the name as text on each change;
- samples: one text entry per check, all six prompts.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

from .port import PROVIDER_CODES, SAMPLES  # noqa: F401  (re-exported tags)


class TensorBoard:
    def __init__(self, logdir: str | Path):
        from tensorboard.compat.proto import tensor_pb2, types_pb2
        from tensorboard.compat.proto.event_pb2 import Event, SessionLog
        from tensorboard.compat.proto.summary_pb2 import Summary
        from tensorboard.plugins.custom_scalar import layout_pb2
        from tensorboard.plugins.custom_scalar import metadata as layout_meta
        from tensorboard.plugins.text import metadata as text_meta
        from tensorboard.summary.writer.event_file_writer import EventFileWriter

        self.logdir = Path(logdir)
        self.logdir.mkdir(parents=True, exist_ok=True)
        self.Event, self.SessionLog, self.Summary = Event, SessionLog, Summary
        self.tensor_pb2, self.types_pb2 = tensor_pb2, types_pb2
        self.layout_pb2, self.layout_meta, self.text_meta = (
            layout_pb2, layout_meta, text_meta)
        self.writer = EventFileWriter(str(self.logdir), flush_secs=10)
        self.wall: float | None = None  # board sync sets the original time

    def _event(self, step: int, **kw) -> None:
        wall = self.wall if self.wall is not None else time.time()
        self.writer.add_event(self.Event(wall_time=wall, step=step, **kw))

    def layout(self, step: int) -> None:
        L = self.layout_pb2
        layout = L.Layout(category=[L.Category(title="Validation loss", chart=[
            L.Chart(title="Validation loss: overall and genres",
                    multiline=L.MultilineChartContent(tag=[r"validation loss/.*"])),
        ])])
        value = self.Summary.Value(
            tag=self.layout_meta.CONFIG_SUMMARY_TAG,
            metadata=self.layout_meta.create_summary_metadata(),
            tensor=self.tensor_pb2.TensorProto(
                dtype=self.types_pb2.DT_STRING,
                string_val=[layout.SerializeToString()]),
        )
        # Written at the current step: an earlier step would purge later points.
        self._event(step, summary=self.Summary(value=[value]))
        self.writer.flush()

    def restart(self, step: int) -> None:
        self._event(step, session_log=self.SessionLog(status=self.SessionLog.START))
        self.writer.flush()

    def scalars(self, step: int, values: dict[str, float]) -> None:
        S = self.Summary
        vals = [S.Value(tag=k, simple_value=float(v)) for k, v in values.items()
                if v is not None and math.isfinite(v)]
        if vals:
            self._event(step, summary=S(value=vals))
            self.writer.flush()

    def text(self, step: int, tag: str, text: str) -> None:
        value = self.Summary.Value(
            tag=tag, metadata=self.text_meta.create_summary_metadata(tag, ""),
            tensor=self.tensor_pb2.TensorProto(dtype=self.types_pb2.DT_STRING,
                                               string_val=[text.encode()]))
        self._event(step, summary=self.Summary(value=[value]))
        self.writer.flush()

    def close(self) -> None:
        self.writer.close()
