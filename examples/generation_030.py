"""GPT-6 Astra, generation_030, repetition 0. Model code wrapped as a callable."""

def draw(canvas, W, H):
    # Pure black background.
    canvas.polygon([(0, 0), (W, 0), (W, H), (0, H)], (0, 0, 0))

    centers = [128, 320, 512, 704, 896]
    triangle_colors = [
        (255, 103, 94),
        (255, 151, 74),
        (255, 204, 83),
        (255, 151, 74),
        (255, 103, 94),
    ]
    square_colors = [
        (58, 180, 224),
        (53, 205, 207),
        (83, 222, 185),
        (53, 205, 207),
        (58, 180, 224),
    ]

    # Five upward-pointing triangles.
    for x, color in zip(centers, triangle_colors):
        canvas.polygon(
            [(x, 150), (x - 82, 292), (x + 82, 292)],
            color
        )

    # Five squares.
    for x, color in zip(centers, square_colors):
        canvas.polygon(
            [(x - 72, 440), (x + 72, 440),
             (x + 72, 584), (x - 72, 584)],
            color
        )

    # Five downward-pointing triangles: ten triangles in total.
    for x, color in zip(centers, triangle_colors):
        canvas.polygon(
            [(x - 82, 732), (x + 82, 732), (x, 874)],
            color
        )
