"""Manim Community walkthrough for the Step 4 and Step 5 result figures."""

from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Create,
    DashedLine,
    Dot,
    FadeIn,
    FadeOut,
    ImageMobject,
    Line,
    Rectangle,
    Scene,
    Text,
    ValueTracker,
    VGroup,
    always_redraw,
    config,
    linear,
)
from visual_data import HERE, POLICIES, periodic, report

BG = "#0e1420"
INK = "#edf2f9"
MUTED = "#aabbd0"
GRID = "#2b394d"
BLUE = "#78baff"
GOLD = "#ffd581"
GREEN = "#80dec3"
PINK = "#ff9c9c"
FIGURE_PNGS = HERE.parents[1] / "build" / "result-figures"


def text(label, size, color=INK, serif=False):
    return Text(
        label, font="Georgia" if serif else "Arial", font_size=size, color=color
    )


def at_left(item, x, y):
    item.move_to([x, y, 0], aligned_edge=LEFT)
    return item


class ServingResults(Scene):
    """Follow a request, then compare the held-out simulator and calibration results."""

    def heading(self, step, title, subtitle):
        return VGroup(
            at_left(text(step, 23, BLUE), -6.2, 3.39),
            at_left(text(title, 44, serif=True), -6.2, 2.65),
            at_left(text(subtitle, 22, MUTED), -6.2, 2.02),
        )

    def transition(self):
        self.play(*(FadeOut(item) for item in self.mobjects), run_time=0.38)

    def plot(self, name, highlights):
        image = ImageMobject(str(FIGURE_PNGS / f"{name}.png")).scale_to_fit_width(
            config.frame_width
        )
        self.play(FadeIn(image), run_time=0.45)
        self.wait(1.3)
        for box, hold in highlights:
            x, y, width, height, color = box
            frame = Rectangle(
                width=width * config.frame_width,
                height=height * config.frame_height,
                color=color,
                stroke_width=2.2,
            )
            frame.move_to(
                [(x - 0.5) * config.frame_width, (y - 0.5) * config.frame_height, 0]
            )
            self.play(Create(frame), run_time=0.35)
            self.wait(hold)
            self.play(FadeOut(frame), run_time=0.25)
        self.wait(0.7)
        self.transition()

    def fixture(self):
        request, outcomes = periodic()
        arrival, deadline = request.arrival_us, request.deadline_us
        title = self.heading(
            "STEP 4  /  PERIODIC FIXTURE",
            "Can the model be ready before the burst?",
            "Follow the second large-model request on one simulated GPU.",
        )
        self.play(FadeIn(title, shift=0.15 * UP), run_time=0.65)

        def point(time, y):
            return [-4.28 + (time - 15) * 0.58, y, 0]

        rows = (0.30, -1.02)
        labels = VGroup(
            *(at_left(text(p.title(), 25), -6.2, y) for p, y in zip(POLICIES, rows))
        )
        axis = VGroup(
            Line(point(15, -2.0), point(31, -2.0), color=GRID, stroke_width=1.5)
        )
        for value in range(15, 32, 2):
            axis.add(
                Line(
                    point(value, -2.06),
                    point(value, -1.93),
                    color=MUTED,
                    stroke_width=1.3,
                )
            )
            axis.add(text(str(value), 17, MUTED).move_to(point(value, -2.30)))
        axis.add(text("Simulated time (µs)", 18, MUTED).move_to(point(23, -2.72)))
        axes_labels = VGroup()
        for label, value in (("Arrival", arrival), ("Deadline", deadline)):
            axes_labels.add(
                DashedLine(
                    point(value, -1.76),
                    point(value, 0.99),
                    color=MUTED,
                    stroke_width=1.4,
                    dash_length=0.09,
                )
            )
            axes_labels.add(
                text(f"{label} · {value} µs", 19).move_to(point(value, 1.24))
            )
        self.play(Create(axis), FadeIn(labels), FadeIn(axes_labels), run_time=0.65)
        time = ValueTracker(16)
        self.play(
            FadeIn(
                VGroup(
                    at_left(text("Model loading", 19, GOLD), -6.2, -3.25),
                    at_left(text("Request executing", 19, BLUE), -3.9, -3.25),
                )
            ),
            run_time=0.35,
        )

        def span(start, end, y, color):
            def line():
                right = max(start, min(time.get_value(), end))
                return Line(
                    point(start, y),
                    point(max(start + 0.001, right), y),
                    color=color,
                    stroke_width=15,
                    stroke_opacity=float(right > start),
                )

            return always_redraw(line)

        for policy, y in zip(POLICIES, rows):
            info = outcomes[policy]
            self.add(span(info["warming"], info["ready"], y, GOLD))
            self.add(span(max(arrival, info["ready"]), info["completion"], y, BLUE))
        cursor = always_redraw(
            lambda: Line(
                point(time.get_value(), -1.78),
                point(time.get_value(), 0.96),
                color=INK,
                stroke_width=1.6,
                stroke_opacity=0.58,
            )
        )
        self.add(cursor)
        self.play(time.animate.set_value(arrival), rate_func=linear, run_time=3.25)
        self.wait(0.65)
        forecast_finish = outcomes["forecast"]["completion"]
        self.play(
            time.animate.set_value(forecast_finish), rate_func=linear, run_time=1.7
        )
        self.play(
            FadeIn(Dot(point(forecast_finish, rows[1]), radius=0.085, color=GREEN)),
            FadeIn(
                text(f"{forecast_finish} µs · on time", 19, GREEN).move_to(
                    point(forecast_finish, rows[1] - 0.44)
                )
            ),
            run_time=0.3,
        )
        self.play(
            time.animate.set_value(outcomes["reactive"]["completion"]),
            rate_func=linear,
            run_time=2,
        )
        finish = outcomes["reactive"]["completion"]
        self.play(
            FadeIn(Dot(point(finish, rows[0]), radius=0.085, color=PINK)),
            FadeIn(
                text(f"{finish} µs · late", 19, PINK).move_to(
                    point(finish, rows[0] - 0.44)
                )
            ),
            FadeOut(cursor),
            run_time=0.4,
        )
        miss_summary = (
            f"All four requests · misses fell from {outcomes['reactive']['missed']} "
            f"to {outcomes['forecast']['missed']}"
        )
        self.play(
            FadeIn(text(miss_summary, 19).move_to([6.2, -3.25, 0], aligned_edge=RIGHT)),
            run_time=0.4,
        )
        self.wait(2.0)
        self.transition()

    def decode_model(self):
        heading = self.heading(
            "STEP 5  /  TIMING CALIBRATION",
            "How much does an extra decoder cost?",
            "One decode iteration with B active sequences",
        )
        self.play(FadeIn(heading), run_time=0.5)
        terms = VGroup(
            at_left(text("Linear", 25, BLUE), -5.8, 0.61),
            at_left(text("B × serial cost", 35, BLUE, serif=True), -2.1, 0.61),
            at_left(text("Batch-aware", 25, GOLD), -5.8, -0.51),
            at_left(
                text("serial cost + (B − 1) × marginal cost", 35, GOLD, serif=True),
                -2.1,
                -0.51,
            ),
        )
        self.play(FadeIn(terms[:2], shift=0.15 * RIGHT), run_time=0.5)
        self.wait(0.7)
        self.play(FadeIn(terms[2:], shift=0.15 * RIGHT), run_time=0.5)
        self.wait(2.6)
        self.transition()

    def closing(self):
        replay = report("allocator-extended")
        runs = replay["cases"]["observed_median"]["results"]
        fifo = runs["fifo/reactive"]["overall"]["on_time"]
        deadline = runs["deadline/reactive"]["overall"]["on_time"]
        heading = self.heading(
            "STEP 5  /  CALIBRATED AZURE REPLAY",
            "The allocators tie within each scheduler",
            "Both policies returned the same deadline outcomes across the tested startup range.",
        )
        self.play(FadeIn(heading), run_time=0.52)
        summaries = VGroup()
        for x, label, count in (
            (-3.3, "FIFO", fifo),
            (3.1, "Deadline-aware", deadline),
        ):
            group = VGroup(
                text(label, 24, MUTED),
                text(str(count), 69, GREEN),
                text(f"of {replay['test_requests']:,} on time", 23),
            )
            group.arrange(DOWN, buff=0.26).move_to([x, -0.18, 0])
            summaries.add(group)
        self.play(FadeIn(summaries, shift=0.2 * UP), run_time=0.62)
        footer = text(
            "The 7B model met zero deadlines in every pairing.", 23, MUTED
        ).move_to([0, -2.85, 0])
        self.play(FadeIn(footer), run_time=0.4)
        self.wait(3.7)

    def construct(self):
        self.camera.background_color = BG
        self.fixture()
        self.plot(
            "baseline-tradeoff",
            (
                ((0.72, 0.535, 0.21, 0.107, GREEN), 1.25),
                ((0.75, 0.358, 0.28, 0.23, GOLD), 2.7),
            ),
        )
        self.decode_model()
        self.plot(
            "batch-timing",
            (
                ((0.413, 0.447, 0.085, 0.31, GOLD), 1.8),
                ((0.858, 0.44, 0.085, 0.31, GOLD), 2.1),
            ),
        )
        self.plot(
            "startup-timescale",
            (
                ((0.395, 0.46, 0.22, 0.39, MUTED), 1.6),
                ((0.796, 0.533, 0.26, 0.25, GOLD), 1.8),
            ),
        )
        self.closing()
